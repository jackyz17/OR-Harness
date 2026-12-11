"""Durable WM numeric facts and their published, exact distributions.

This is derived statistical state, never an Agent memory bank. Maintenance
scans archives; revisions may seek a known record. Planning reads one summary.
Points and their summary revision commit in the same SQLite transaction.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from or_harness.planning_runtime import timed_function, count
from or_harness.world_model import conditional_history as ch
from or_harness.world_model.conditions import digest
from or_harness.world_model.cost_signal import number
from or_harness.world_model.execution_policy import configured_policy, policy_key
from or_harness.core.storage import StorageError

POINT_VERSION = "wm-observation-point/1"
STATE_VERSION = "wm-distribution-state/1"
STATE_KEY = "conditional_history|published"


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _meta(store):
    if getattr(store, "conn", None) is None:
        return {}
    row = store.conn.execute("SELECT value FROM meta WHERE key=?", (STATE_KEY,)).fetchone()
    return store.loads(row["value"]) if row else {}


def _write_state(store, state):
    store.conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)", (STATE_KEY, _json(state)))


def _take(value, keys):
    return {key: copy.deepcopy(value[key]) for key in keys if key in value}


def numeric_point(row):
    """Whitelist qualification and numerical facts; no method/check/log prose."""
    out = _take(row, ("evaluation_id", "prediction_id", "task_id", "episode_id", "model_identity",
        "candidate_digest", "execution_policy", "prediction_contract_version", "cost_prediction_contract",
        "risk_scoring_version", "evaluation_rule_version", "source_times", "available_at",
        "valid_prediction", "valid_cost_prediction", "valid_risk_prediction", "source_execution_ids"))
    out["point_version"] = POINT_VERSION
    declared = row.get("prediction_conditions") or {}
    out["prediction_conditions"] = {"family": declared.get("family"),
        "structure": {"problem_class": (declared.get("structure") or {}).get("problem_class")},
        "solver_conditions": {"solver": (declared.get("solver_conditions") or {}).get("solver")}}
    out["benefit"] = _take(row.get("benefit") or {},
        ("metric", "observation_rule_version", "predicted", "observed", "eligibility", "label_eligibility"))
    fact = row.get("cost_observed_fact") or {}
    out["cost_observed_fact"] = _take(fact, ("observation_rule_version", "dimension_observation_rule_versions"))
    dims = ("output_tokens", "remaining_latency_s", "tool_calls", "retries")
    for name in ("values", "values_not_scored"):
        if name in fact:
            out["cost_observed_fact"][name] = _take(fact[name] or {}, dims)
    out["cost_observed_fact"]["lower_bounds"] = {d: _take(v, ("value", "complete", "eligibility"))
        for d, v in (fact.get("lower_bounds") or {}).items() if d in dims and isinstance(v, dict)}
    out["cost_observed_fact"]["conditions"] = _take(fact.get("conditions") or {},
        ("scope", "window_coverage", "retry_observation_rule_version"))
    out["cost_observed_fact"]["window"] = _take(fact.get("window") or {},
        ("anchor", "end", "selection_action_id", "decision_action_id", "complete", "coverage"))
    out["cost_measured"] = {d: _take(v, ("predicted", "actual", "observation_rule_version"))
        for d, v in (row.get("cost_measured") or {}).items() if d in dims and isinstance(v, dict)}
    out["risk_actual"] = [_take(e, ("event", "label", "brier", "observation_rule_version", "eligibility", "comparable"))
        for e in row.get("risk_actual") or []]
    out["risk_predicted"] = [_take(e, ("event", "probability")) for e in row.get("risk_predicted") or []]
    out["implementation_observation"] = _take(row.get("implementation_observation") or {}, ("end",))
    if row.get("normalized_c"):
        out["normalized_c"] = copy.deepcopy(row["normalized_c"])
    metrics = ch._metrics(out)
    out["qualification"] = {"eligible_metrics": sorted(metrics),
        "matched_metrics": sorted(m for m, (_, p, _) in metrics.items() if p is not None)}
    # Apply the exact Phase 1 availability/end/identity gate too.
    exclusion = ch.observation_exclusion(out, out["available_at"])
    out["qualification"]["eligible"] = bool(metrics) and exclusion is None
    out["qualification"]["exclusions"] = [exclusion] if exclusion else ([] if metrics else ["no_qualified_metric"])
    return out


def _fingerprint(point, active, reason):
    semantic = {k: v for k, v in point.items() if k not in ("available_at", "source_times", "inactive_reason")}
    return hashlib.sha256(_json([semantic, bool(active), reason]).encode()).hexdigest()


@timed_function("observation_point_write")
def _upsert(harness, points, *, reason=None, only_missing=False):
    """Caller owns the publication transaction. No unchanged row is rewritten."""
    store, changed = harness.store, 0
    for point in points:
        old = store.conn.execute("SELECT fingerprint,source_refs,payload FROM wm_observation_points WHERE prediction_id=?",
                                 (point["prediction_id"],)).fetchone()
        if only_missing and old:
            continue
        active = point.get("qualification", {}).get("eligible", False) and reason is None
        fp = _fingerprint(point, active, reason)
        if old and old["fingerprint"] == fp:
            continue
        if old and reason is None:
            previous = store.loads(old["payload"])
            if ((previous.get("source_times") or {}).get("evaluation", 0) or 0) > ((point.get("source_times") or {}).get("evaluation", 0) or 0):
                continue  # expired raw evidence cannot overwrite a newer durable revision
        payload = {**point, "inactive_reason": reason if reason else
                   (None if active else "no_qualified_observation")}
        store.conn.execute("""INSERT INTO wm_observation_points
            (prediction_id,evaluation_id,task_id,episode_id,model_identity,policy_key,active,
             revision,updated_at,fingerprint,payload,source_refs) VALUES (?,?,?,?,?,?,?,1,?,?,?,?)
            ON CONFLICT(prediction_id) DO UPDATE SET evaluation_id=excluded.evaluation_id,
             task_id=excluded.task_id,episode_id=excluded.episode_id,model_identity=excluded.model_identity,
             policy_key=excluded.policy_key,active=excluded.active,revision=wm_observation_points.revision+1,
             updated_at=excluded.updated_at,fingerprint=excluded.fingerprint,payload=excluded.payload""",
            (point["prediction_id"], point["evaluation_id"], point["task_id"], str(point.get("episode_id") or ""),
             point["model_identity"], policy_key(point.get("execution_policy")), int(active), time.time(), fp,
             _json(payload), old["source_refs"] if old else "{}"))
        changed += 1
    count("observation_points_changed", changed)
    return changed


def _deactivate(harness, evaluation_ids, reason):
    changed = 0
    for eid in evaluation_ids:
        row = harness.store.conn.execute("SELECT payload FROM wm_observation_points WHERE evaluation_id=? AND active=1", (eid,)).fetchone()
        if row:
            changed += _upsert(harness, [harness.store.loads(row["payload"])], reason=reason)
    return changed


def _outcome_fallback(source):
    """Reuse identical all-model outcomes; do not aggregate them twice."""
    profiles = copy.deepcopy(source["profiles"])
    remap = {p["profile_id"]: "ch_" + digest(["*", p["condition_level"], p["conditions"]])[:16] for p in profiles}
    for p in profiles:
        p["profile_id"], p["model_identity"] = remap[p["profile_id"]], "*"
        p["prediction_distribution"], p["residual_distribution"] = {}, {}
        for support in p["support"].values():
            support.update(n_matched=0, n_matched_episodes=0, matched_support="sparse")
            support.pop("n_frozen_scale_weight_sets", None)
        if p.get("same_population_as_global"):
            p["same_population_as_global"] = remap[p["same_population_as_global"]]
    global_ = next((p for p in profiles if p["condition_level"] == "global"), None)
    for p in profiles:
        if global_ and p is not global_ and ch._same_population_and_support(p, global_):
            p["same_population_as_global"], p["outcome_distribution"] = global_["profile_id"], {}
    return {**source, "profiles": profiles}


@timed_function("distribution_publication")
def _publish(harness, state, *, changed=0, force=False):
    store = harness.store
    revision = int(state.get("point_revision", 0)) + int(changed > 0)
    active_policy = policy_key(configured_policy())
    if (not force and not changed and state.get("summary") is not None and
            state.get("summary_revision") == revision and state.get("policy_key") == active_policy):
        if state.get("coverage") != state["summary"].get("coverage"):
            # Availability metadata changed, but the numeric population did
            # not. Publish that fact without recomputing any quantiles.
            state["published_at"] = time.time()
            state["summary"].update(coverage=copy.deepcopy(state.get("coverage")),
                published_at=state["published_at"], as_of=state["published_at"])
            _write_state(store, state)
        return state
    count("distribution_rebuilds")
    points = [store.loads(r["payload"]) for r in store.conn.execute(
        "SELECT payload FROM wm_observation_points WHERE active=1 AND policy_key=? ORDER BY prediction_id", (active_policy,))]
    as_of = time.time()
    models = sorted({p["model_identity"] for p in points})
    summaries = [ch.build_conditional_history(points, as_of=as_of, source="durable_wm_observation_points",
        window={"kind": "cumulative_eligible_history", "limit": None}, publication_time=as_of, prediction_model=m)
        for m in (models or ["*"])]
    if models:
        summaries.insert(0, _outcome_fallback(summaries[0]))
    summary = {**summaries[0], "profiles": [p for s in summaries for p in s["profiles"]], "models": models,
        "point_revision": revision, "temporal_scope": "cumulative_eligible_history",
        "population": "all compatible observed outcomes; matched forecasts/residuals belong only to the named WM",
        "observation_model_scope": "all comparable predictor models; model identity never imports another WM's forecast errors",
        "compatibility": {"execution_policy": configured_policy(), "solving_agent_identity":
            "not uniformly recorded in historical facts; execution-policy compatibility does not prove identical hosts"},
        "coverage": copy.deepcopy(state.get("coverage") or {"state": "incremental_only", "backfill_required": True})}
    summary["diagnostics"] = {"n_active_points": len(points), "n_profiles_generated": len(summary["profiles"])}
    state.update(version=STATE_VERSION, point_revision=revision, summary_revision=revision,
                 policy_key=active_policy, published_at=as_of, summary=summary)
    _write_state(store, state)
    return state


def update_from_publication(harness, samples, *, window, withdrawn=(), newly_closed=()):
    """Reuse recent derivations; target only unpublished or revised episodes."""
    rows, excluded = ch.project_evaluations(harness, samples, window=window, as_of=time.time())
    represented = {r["evaluation_id"] for r in rows}
    registry_by_episode = {(r["task_id"], str(r.get("episode_id") or "")): r for r in window}
    for e, p in samples:
        if e.evaluation_id in represented:
            continue
        raw = harness.store.get_contract_prediction(p.prediction_id)
        if not raw:
            continue
        from or_harness.core.evidence_encoding import resolve_values
        raw = resolve_values(harness.store, harness.store.loads(raw))
        if number((raw.get("trace") or {}).get("created_at")) is None:
            registry = registry_by_episode.get((e.task_id, str(e.episode_id or "")))
            row = _outcome_only(e, registry, time.time(), prediction_raw=raw) if registry else None
            if row:
                rows.append(row)
    points = [numeric_point(r) for r in rows]
    changed = _upsert(harness, points)
    rejected = {e.evaluation_id for e, _ in samples} - {p["evaluation_id"] for p in points}
    changed += _deactivate(harness, rejected, "qualification_or_identity_changed")
    changed += _deactivate(harness, withdrawn, "explicit_evidence_withdrawal")
    state = _meta(harness.store)
    covered = {(r["task_id"], str(r.get("episode_id") or "")) for r in window}
    unpublished_missing = []
    for registry in newly_closed:
        identity = (registry["task_id"], str(registry.get("episode_id") or ""))
        if identity in covered:
            continue
        n, missing = _refresh_episode_points(harness, registry, kind="retention")
        changed += n
        unpublished_missing.extend(missing)
        if not missing:
            harness.store.conn.execute("UPDATE episode_closeouts SET published=1 WHERE task_id=? AND episode_id=?", identity)
            covered.add(identity)
    if unpublished_missing:
        state.setdefault("coverage", {"backfill_required": True}).update(state="partial", unpublished_sources_unavailable=len(unpublished_missing))
    remaining = []
    unresolved = []
    for pending in state.get("pending_episodes") or []:
        identity = (pending["task_id"], str(pending.get("episode_id") or ""))
        registry = harness.store.get_closeout_registry(*identity)
        if not registry:
            remaining.append(pending)
            continue
        # The ordinary recent derivation has already processed live facts.
        # Expired-fact revisions need the conservative targeted handling.
        expired = any(harness.bank.get(eid) is None
            for r in harness.store.conn.execute("SELECT payload FROM wm_observation_points WHERE task_id=? AND episode_id=?", identity)
            for eid in (harness.store.loads(r["payload"]).get("source_execution_ids") or []))
        if identity not in covered or expired:
            n, missing = _refresh_episode_points(harness, registry, kind=pending.get("kind", "fact_revision"))
            changed += n
            unresolved.extend(missing)
    had_pending = bool(state.get("pending_episodes"))
    state["pending_episodes"] = remaining
    if unresolved:
        state.setdefault("coverage", {"backfill_required": True}).update(state="partial", revision_sources_unavailable=len(unresolved))
    state["last_update"] = {"changed": changed, "projection_exclusions": excluded}
    state = _publish(harness, state, changed=changed)
    if had_pending:
        _write_state(harness.store, state)
    return state


@timed_function("distribution_read")
def published_for_context(harness, *, as_of, model_identity=None):
    """Exactly one meta lookup; no point, Evaluation or archive reads."""
    state = _meta(harness.store) if getattr(harness, "store", None) is not None else {}
    reason = ("not_initialized_run_conditional_history_backfill" if not state.get("summary") else
              "pending_statistical_revision" if state.get("pending_episodes") else
              "unpublished_point_revision" if state.get("point_revision") != state.get("summary_revision") else
              "execution_policy_changed_rebuild_required" if state.get("policy_key") != policy_key(configured_policy()) else
              "unproven_or_future_publication" if number(state.get("published_at")) is None or state["published_at"] > as_of else None)
    if reason:
        return {"version": ch.VERSION, "profiles": [], "temporal_scope": "cumulative_eligible_history",
                "diagnostics": {"unavailable": reason}}
    return ch.for_model(state["summary"], model_identity) if model_identity is not None else copy.deepcopy(state["summary"])


def status(harness):
    state = _meta(harness.store)
    exists = harness.store.conn.execute("SELECT 1 FROM sqlite_master WHERE name='wm_observation_points'").fetchone()
    row = (harness.store.conn.execute("SELECT COUNT(*) AS n,SUM(active) AS active,SUM(length(CAST(payload AS BLOB))) AS bytes FROM wm_observation_points").fetchone()
           if exists else {"n": 0, "active": 0, "bytes": 0})
    from or_harness.world_model.episode_closeout import CalibrationPolicy, DEFAULT_CALIBRATION_WINDOW, ENV_CALIBRATION_WINDOW
    import os
    recent = harness.store.conn.execute("SELECT value FROM meta WHERE key='calibration_summary|published'").fetchone()
    recent = harness.store.loads(recent["value"]) if recent else {}
    return {"version": STATE_VERSION, "state": "pending_revision" if state.get("pending_episodes") else "published" if state.get("summary") else "not_initialized",
        "point_revision": state.get("point_revision", 0), "summary_revision": state.get("summary_revision"),
        "policy_compatible": state.get("policy_key") == policy_key(configured_policy()),
        "n_points": row["n"], "n_active_points": row["active"] or 0, "point_payload_bytes": row["bytes"] or 0,
        "n_published_points": ((state.get("summary") or {}).get("diagnostics") or {}).get("n_active_points", 0),
        "coverage": state.get("coverage"), "pending_episodes": state.get("pending_episodes") or [],
        "published_at": state.get("published_at"), "last_update": state.get("last_update"),
        "calibration_window": {"framework_default": DEFAULT_CALIBRATION_WINDOW,
            "environment": os.environ.get(ENV_CALIBRATION_WINDOW), "effective": CalibrationPolicy.from_env().window,
            "published": (recent.get("window") or {}).get("window"), "n_published_episodes": recent.get("n_window_episodes"),
            "detail_coverage": recent.get("detail_coverage")},
        "backfill_report": state.get("backfill_report")}


def _archive_catalogue(harness):
    """Explicit maintenance only. Capture byte locations for later point reads."""
    from or_harness.world_model.episode_closeout import _archive_files
    catalogue = {"evaluation": {}, "contract_prediction": {}}
    counts, conflicts = Counter(), set()
    for path in _archive_files(harness):
        try:
            with path.open("rb") as handle:
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        kind = record.get("record_type")
                        if kind not in catalogue:
                            continue
                        counts[kind] += 1
                        key = record.get("evaluation_id" if kind == "evaluation" else "prediction_id")
                        raw = record["payload"]
                        raw = harness.store.loads(raw) if isinstance(raw, str) else raw
                        if not key or not isinstance(raw, dict):
                            raise ValueError("missing archive identity/payload")
                        key = str(key)
                        item = {"raw": raw, "location": {"file": path.name, "offset": offset, "length": len(line)}}
                        prior = catalogue[kind].get(key)
                        if prior and _json(prior["raw"]) != _json(raw):
                            conflicts.add((kind, key))
                        else:
                            catalogue[kind][key] = item
                    except (ValueError, TypeError, KeyError, UnicodeError):
                        counts["unreadable_archive_lines"] += 1
        except OSError:
            counts["unreadable_archive_files"] += 1
    for kind, key in conflicts:
        catalogue[kind].pop(key, None)
    counts["conflicting_archive_identities"] = len(conflicts)
    return catalogue, counts


def _read_location(harness, location, kind, identity):
    from or_harness.world_model.episode_closeout import archive_dir
    filename = location.get("file", "")
    if Path(filename).name != filename or not filename.startswith("calibration-") or not filename.endswith(".jsonl"):
        raise ValueError("invalid statistical source location")
    length, offset = location.get("length"), location.get("offset")
    if not isinstance(length, int) or not isinstance(offset, int) or length <= 0 or offset < 0:
        raise ValueError("invalid statistical source range")
    with (archive_dir(harness) / filename).open("rb") as handle:
        handle.seek(offset)
        record = json.loads(handle.read(length))
    field = "evaluation_id" if kind == "evaluation" else "prediction_id"
    if record.get("record_type") != kind or str(record.get(field)) != str(identity):
        raise ValueError("statistical source identity mismatch")
    raw = record["payload"]
    return harness.store.loads(raw) if isinstance(raw, str) else raw


def bind_archive_locations(harness, locations):
    """Attach audit locations, never change a point's numeric revision."""
    for archive_id, location in locations.items():
        kind, identity = archive_id.split("|", 1)
        if kind not in ("evaluation", "contract_prediction"):
            continue
        field = "evaluation_id" if kind == "evaluation" else "prediction_id"
        for row in harness.store.conn.execute("SELECT prediction_id,source_refs FROM wm_observation_points WHERE " + field + "=?", (identity,)).fetchall():
            refs = harness.store.loads(row["source_refs"])
            refs["evaluation" if kind == "evaluation" else "prediction"] = location
            harness.store.conn.execute("UPDATE wm_observation_points SET source_refs=? WHERE prediction_id=?", (_json(refs), row["prediction_id"]))


def _registry(harness):
    rows = {(r["task_id"], str(r.get("episode_id") or "")): r for r in harness.store.closeout_registry()}
    # One explicit backfill scan also supports stores predating the registry.
    for r in harness.store.conn.execute("SELECT value FROM meta WHERE key LIKE 'episode_closeout|%'"):
        try:
            raw = harness.store.loads(r["value"])
            identity = (str(raw["task_id"]), str(raw.get("episode_id") or ""))
            if identity not in rows and number(raw.get("created_at")) is not None:
                rows[identity] = {"task_id": identity[0], "episode_id": identity[1] or None,
                    "closed_at": raw["created_at"], "terminal_state": raw.get("terminal_state", "completed"),
                    "evaluation_ids": raw.get("evaluation_ids") or [], "published": bool(raw.get("calibration_published")),
                    "archived": False, "needs_registry": True}
        except (ValueError, KeyError, TypeError):
            continue
    return sorted(rows.values(), key=lambda r: (r["closed_at"], r["task_id"], str(r.get("episode_id") or "")), reverse=True)


def _decode_evaluation(harness, raw):
    from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation
    from or_harness.core.evidence_encoding import resolve_values
    raw = resolve_values(harness.store, raw)
    if number(raw.get("created_at")) is None or not raw.get("evaluation_id") or not raw.get("prediction_id"):
        raise ValueError("unproven_evaluation_time_or_identity")
    return StrategyPredictionEvaluation.from_dict(raw, harness.store)


def _decode_prediction(harness, raw):
    from or_harness.world_model.contracts import StrategyOutcomePrediction
    from or_harness.core.evidence_encoding import resolve_values
    raw = resolve_values(harness.store, raw)
    if number((raw.get("trace") or {}).get("created_at")) is None:
        raise ValueError("unproven_prediction_time")
    return StrategyOutcomePrediction.from_dict(raw)


def _withdrawn(harness, evaluation):
    from or_harness.strategy.evidence_access import validity
    from or_harness.world_model.episode_closeout import _evaluation_execution_ids
    ids = set(_evaluation_execution_ids(evaluation)) | set(((evaluation.cost or {}).get("observed_fact") or {}).get("execution_ids") or [])
    return any(not validity(harness, eid)["valid"] for eid in ids)


def _outcome_only(evaluation, registry, as_of, *, prediction_raw=None):
    """Retain provable observations even when a forecast cannot be recovered.

    Unknown prediction time/conditions cannot supply forecasts or condition
    matching. Policy/observation compatibility is still required for delivery.
    """
    if evaluation.state == "pending" or max(registry["closed_at"], evaluation.created_at) > as_of:
        return None
    cost = evaluation.cost or {}
    fact = cost.get("observed_fact") or {}
    info = ((prediction_raw or {}).get("trace") or {}).get("model_info") or {}
    from or_harness.world_model.episode_closeout import _evaluation_execution_ids
    bound = set(_evaluation_execution_ids(evaluation)) | set(fact.get("execution_ids") or [])
    if not bound and not (fact.get("window") or {}).get("selection_action_id"):
        return None
    return {"evaluation_id": evaluation.evaluation_id, "prediction_id": evaluation.prediction_id,
        "task_id": evaluation.task_id, "episode_id": evaluation.episode_id, "model_identity": evaluation.model_identity,
        "available_at": as_of, "source_times": {"evaluation": evaluation.created_at, "closed": registry["closed_at"], "prediction": None},
        "source_execution_ids": sorted(bound), "valid_prediction": False, "valid_cost_prediction": False,
        "valid_risk_prediction": False, "prediction_conditions": {}, "candidate_digest": None,
        "execution_policy": info.get("execution_policy") or (fact.get("conditions") or {}).get("execution_policy"),
        "evaluation_rule_version": evaluation.observation_rule_version,
        "benefit": {k: v for k, v in (evaluation.benefit or {}).items() if k != "predicted"},
        "cost_observed_fact": fact, "cost_measured": {d: {"actual": v.get("actual")} for d, v in (cost.get("per_dim") or {}).items()},
        "risk_actual": list((evaluation.risk or {}).get("scored") or []) + list((evaluation.risk or {}).get("unscored") or []),
        "risk_predicted": [], "implementation_observation": {"end": ((evaluation.risk or {}).get("implementation_observation") or {}).get("end")}}


def backfill(harness, *, dry_run=False, restore_recent=True):
    """Explicit, idempotent initialization; never called by plan-next."""
    started = time.perf_counter()
    store = harness.store
    from or_harness.world_model import episode_closeout as ec
    policy = ec.CalibrationPolicy.from_env()
    with (nullcontext() if dry_run else store.transaction()):
        as_of = time.time()
        registry = _registry(harness)
        by_episode = {(r["task_id"], str(r.get("episode_id") or "")): r for r in registry}
        catalogue, counts = _archive_catalogue(harness)
        online_e = {str(r["key"]).split("|", 1)[1]: {"raw": store.loads(r["value"])}
            for r in store.conn.execute("SELECT key,value FROM meta WHERE key LIKE 'strategy_evaluation|%'")}
        online_p = {str(r["prediction_id"]): {"raw": store.loads(r["payload"])}
            for r in store.conn.execute("SELECT prediction_id,payload FROM contract_predictions")}
        evaluations = {**catalogue["evaluation"], **online_e}
        predictions = {**catalogue["contract_prediction"], **online_p}
        counts.update(online_evaluations=len(online_e), online_predictions=len(online_p),
            unique_evaluations=len(evaluations), unique_predictions=len(predictions), historical_episodes=len(registry))
        missing, rejected, partial = Counter(), Counter(), Counter()
        samples, outcomes, withdrawn, decoded_p, decoded_e = [], [], set(), {}, {}
        for eid, item in sorted(evaluations.items()):
            try:
                e = _decode_evaluation(harness, item["raw"])
                r = by_episode.get((str(e.task_id), str(e.episode_id or "")))
                if e.evaluation_id != eid or r is None or eid not in r["evaluation_ids"]:
                    rejected["evaluation_episode_identity_mismatch_or_unclosed"] += 1
                    continue
                if max(e.created_at, r["closed_at"]) > as_of:
                    rejected["future_evaluation_or_closeout"] += 1
                    continue
                decoded_e[eid] = e
                raw_p = predictions.get(e.prediction_id)
                p = None
                if raw_p:
                    try:
                        p = _decode_prediction(harness, raw_p["raw"])
                        if p.trace.created_at > e.created_at:
                            rejected["prediction_after_evaluation"] += 1
                            continue
                        decoded_p[p.prediction_id] = p
                    except ValueError as exc:
                        if str(exc) != "unproven_prediction_time":
                            raise
                        partial["unproven_prediction_time_outcome_only"] += 1
                else:
                    partial["missing_prediction_outcome_only"] += 1
                if _withdrawn(harness, e):
                    withdrawn.add(eid)
                if p is not None:
                    live, _ = ec._live_evaluation(harness, e, prediction=p)
                    samples.append((live, p))
                else:
                    row = _outcome_only(e, r, as_of, prediction_raw=raw_p["raw"] if raw_p else None)
                    if row:
                        outcomes.append(row)
                    else:
                        rejected["no_proven_observation_binding"] += 1
            except (ValueError, TypeError, KeyError, OSError, StorageError) as exc:
                reason = str(exc)
                missing[reason if reason in ("unproven_evaluation_time_or_identity", "unproven_prediction_time")
                        else "unreadable_" + type(exc).__name__] += 1
        expected_ids = {eid for r in registry for eid in r["evaluation_ids"]}
        missing["registry_evaluation_payload_missing"] += len(expected_ids - evaluations.keys())
        as_of = time.time()  # includes legal live derivations completed during this pass
        rows, qualification = ch.project_evaluations(harness, samples, window=registry, as_of=as_of)
        rejected.update(qualification)
        points = []
        for row in [*rows, *outcomes]:
            try:
                point = numeric_point(row)
                _json(point)
                points.append(point)
            except (ValueError, TypeError):
                missing["unserializable_numeric_fact"] += 1
        # A candidate can have multiple historical evaluation revisions. Only
        # its latest provable revision is a current observation. Equal-clock
        # conflicts cannot be ordered safely and must remain diagnostic.
        latest, ambiguous = {}, set()
        for point in points:
            pid = point["prediction_id"]
            old = latest.get(pid)
            clock = point["source_times"]["evaluation"]
            old_clock = old["source_times"]["evaluation"] if old else None
            if old is None or clock > old_clock:
                latest[pid] = point
                ambiguous.discard(pid)
            elif clock == old_clock and point != old:
                ambiguous.add(pid)
        rejected["ambiguous_candidate_revision"] += len(ambiguous)
        points = [p for pid, p in latest.items() if pid not in ambiguous]
        metrics = Counter()
        coverage_axes = {axis: Counter() for axis in ("family", "problem_class", "solver")}
        eligible = [p for p in points if p["evaluation_id"] not in withdrawn and p["qualification"]["eligible"]]
        compatible = [p for p in eligible if policy_key(p.get("execution_policy")) == policy_key(configured_policy())]
        for point in compatible:
            for metric, (_, forecast, _) in ch._metrics(point).items():
                metrics[metric] += 1
                if forecast is not None:
                    metrics["matched:" + metric] += 1
            for axis, value in ch._row_conditions(point).items():
                coverage_axes[axis][value or "(unknown)"] += 1
        report = {"version": STATE_VERSION, "dry_run": bool(dry_run), "as_of": as_of,
            "source_counts": dict(counts), "n_extracted_points": len(points),
            "n_eligible_points": len(eligible), "n_current_policy_points": len(compatible),
            "n_execution_policy_incompatible": len(eligible) - len(compatible),
            "n_contract_incompatible": sum(not p["qualification"]["eligible"] for p in points),
            "n_withdrawn": len(withdrawn), "metric_counts": dict(metrics), "missing": dict(missing),
            "rejected": dict(rejected), "partially_recovered": dict(partial),
            "condition_coverage": {k: dict(v) for k, v in coverage_axes.items()},
            "proposed_point_payload_bytes": sum(len(_json(p).encode()) for p in points)}
        recent = [r for r in registry if r["closed_at"] <= as_of][:policy.window]
        restore_e = {eid for r in recent for eid in r["evaluation_ids"] if eid not in online_e and eid in decoded_e}
        restore_p = {decoded_e[eid].prediction_id for r in recent for eid in r["evaluation_ids"] if eid in decoded_e
            and decoded_e[eid].prediction_id not in online_p and decoded_e[eid].prediction_id in decoded_p}
        report["recent_recovery"] = {"configured_window": policy.window, "n_closed_episodes": len(recent),
            "evaluation_payloads_to_restore": len(restore_e), "prediction_payloads_to_restore": len(restore_p),
            "missing_evaluations": sum(eid not in decoded_e for r in recent for eid in r["evaluation_ids"]),
            "missing_or_time_unproven_predictions": sum(eid in decoded_e and decoded_e[eid].prediction_id not in decoded_p
                for r in recent for eid in r["evaluation_ids"])}
        if not dry_run:
            for r in registry:
                if r.get("needs_registry"):
                    store.put_closeout_registry(r["task_id"], r["episode_id"], closed_at=r["closed_at"],
                        terminal_state=r["terminal_state"], evaluation_ids=r["evaluation_ids"], published=r["published"], archived=r["archived"])
            changed = _upsert(harness, [p for p in points if p["evaluation_id"] not in withdrawn])
            changed += _deactivate(harness, withdrawn, "explicit_evidence_withdrawal")
            locations = {kind + "|" + identity: item["location"] for kind, items in catalogue.items()
                         for identity, item in items.items()}
            bind_archive_locations(harness, locations)
            state = _meta(store)
            coverage_state = "partial" if any(missing.values()) or any(rejected.values()) or any(partial.values()) or counts["unreadable_archive_lines"] or counts["unreadable_archive_files"] or counts["conflicting_archive_identities"] else "complete_recoverable_sources"
            state["coverage"] = {"state": coverage_state, "backfill_required": False,
                "initialization_as_of": as_of, "source_episodes": len(registry),
                "missing_records": sum(missing.values()), "qualification_rejections": sum(rejected.values()),
                "partially_recovered": sum(partial.values()), "archive_errors": counts["unreadable_archive_lines"] + counts["unreadable_archive_files"] + counts["conflicting_archive_identities"]}
            state["backfill_report"] = report
            _publish(harness, state, changed=changed, force=True)
            if restore_recent:
                for eid in restore_e:
                    store.conn.execute("INSERT OR IGNORE INTO meta(key,value) VALUES (?,?)",
                        ("strategy_evaluation|" + eid, _json(evaluations[eid]["raw"])))
                for pid in restore_p:
                    p = decoded_p[pid]
                    store.conn.execute("INSERT OR IGNORE INTO contract_predictions(prediction_id,task_id,episode_id,created_at,payload) VALUES (?,?,?,?,?)",
                        (pid, p.candidate.task_id, p.candidate.episode_id, p.trace.created_at, _json(predictions[pid]["raw"])))
                for r in recent:
                    if any(eid in restore_e for eid in r["evaluation_ids"]):
                        store.conn.execute("UPDATE episode_closeouts SET archived=0 WHERE task_id=? AND episode_id=?",
                            (r["task_id"], str(r.get("episode_id") or "")))
                recent_result = ec.republish_calibration(harness, policy=policy)
                report["recent_recovery"]["published_window_episodes"] = recent_result["n_window_episodes"]
                report["recent_recovery"]["published_evaluations"] = recent_result["n_evaluations_total"]
            report["changed_points"] = changed
        report["elapsed_s"] = time.perf_counter() - started
        if not dry_run:
            state = _meta(store)
            state["backfill_report"] = report
            _write_state(store, state)
        return report


def queue_revision(store, task_id, episode_id, kind="fact_revision"):
    """Called in the fact's write transaction, before it can become visible."""
    if not store.conn.execute("SELECT 1 FROM wm_observation_points WHERE task_id=? AND episode_id=? LIMIT 1",
            (str(task_id), str(episode_id or ""))).fetchone():
        return
    with store.transaction():
        state = _meta(store)
        pending = {(p["task_id"], str(p.get("episode_id") or "")): p for p in state.get("pending_episodes") or []}
        previous = pending.get((str(task_id), str(episode_id or "")))
        if previous and kind == "fact_revision":
            kind = previous["kind"]
        pending[(str(task_id), str(episode_id or ""))] = {"task_id": str(task_id), "episode_id": episode_id, "kind": kind}
        state["pending_episodes"] = list(pending.values())
        _write_state(store, state)


def queue_execution_revision(store, record, kind="fact_revision"):
    """Indexed task-local association, independent of raw evidence retention."""
    for r in store.conn.execute("SELECT episode_id,payload FROM wm_observation_points WHERE task_id=?", (str(record.task_id),)).fetchall():
        point = store.loads(r["payload"])
        if record.execution_id in (point.get("source_execution_ids") or []):
            queue_revision(store, record.task_id, r["episode_id"] or None, kind)


def _source_pair(harness, registry, eid, existing):
    store = harness.store
    refs = store.loads(existing["source_refs"]) if existing else {}
    raw_e = store.conn.execute("SELECT value FROM meta WHERE key=?", ("strategy_evaluation|" + eid,)).fetchone()
    raw_e = store.loads(raw_e["value"]) if raw_e else _read_location(harness, refs["evaluation"], "evaluation", eid)
    e = _decode_evaluation(harness, raw_e)
    if e.evaluation_id != eid or (str(e.task_id), str(e.episode_id or "")) != (str(registry["task_id"]), str(registry.get("episode_id") or "")):
        raise ValueError("targeted_evaluation_identity_mismatch")
    if max(e.created_at, registry["closed_at"]) > time.time():
        raise ValueError("future_evaluation_or_closeout")
    raw_p = store.get_contract_prediction(e.prediction_id)
    raw_p = store.loads(raw_p) if raw_p else _read_location(harness, refs["prediction"], "contract_prediction", e.prediction_id)
    return e, _decode_prediction(harness, raw_p)


def _refresh_episode_points(harness, registry, *, only_missing=False, kind="fact_revision"):
    """One affected episode, optional direct archive seeks; never a scan."""
    from or_harness.world_model import episode_closeout as ec
    store, changed, missing = harness.store, 0, []
    existing = {r["evaluation_id"]: r for r in store.conn.execute(
        "SELECT evaluation_id,source_refs,payload FROM wm_observation_points WHERE task_id=? AND episode_id=?",
        (registry["task_id"], str(registry.get("episode_id") or "")))}
    samples, outcomes, withdrawn = [], [], []
    for eid in registry.get("evaluation_ids") or []:
        old = existing.get(eid)
        if only_missing and old:
            continue
        try:
            e, p = _source_pair(harness, registry, eid, old)
            if _withdrawn(harness, e):
                withdrawn.append(eid)
                continue
            # A retained final value can survive expiry, but a new checker or
            # cost amendment cannot be fabricated after native facts expire.
            ids = set(ec._evaluation_execution_ids(e)) | set(((e.cost or {}).get("observed_fact") or {}).get("execution_ids") or [])
            if old and any(harness.bank.get(ex) is None for ex in ids):
                point = store.loads(old["payload"])
                if kind == "restore" and point.get("inactive_reason") == "explicit_evidence_withdrawal":
                    point.pop("inactive_reason", None)
                    changed += _upsert(harness, [point])
                    continue
                if kind not in ("retention", "exclude"):
                    missing.append(eid)
                    changed += _deactivate(harness, [eid], "native_revision_not_recoverable_after_retention")
                    continue
            live, _ = ec._live_evaluation(harness, e, prediction=p)
            samples.append((live, p))
        except (ValueError, TypeError, KeyError, OSError, StorageError):
            if kind == "retention" and old:
                continue  # loss of archive detail is not a retraction of a saved fact
            missing.append(eid)
            if old:
                changed += _deactivate(harness, [eid], "revision_source_unavailable")
    rows, _ = ch.project_evaluations(harness, samples, window=[registry], as_of=time.time())
    points = [numeric_point(r) for r in [*rows, *outcomes]]
    changed += _upsert(harness, points, only_missing=only_missing)
    changed += _deactivate(harness, withdrawn, "explicit_evidence_withdrawal")
    return changed, missing


def refresh_episode(harness, task_id, episode_id=None, *, kind="fact_revision"):
    """Correction hook for episodes inside OR outside the recent window."""
    store = harness.store
    with store.transaction():
        queue_revision(store, task_id, episode_id, kind)
        state = _meta(store)
        targets = [p for p in state.get("pending_episodes") or [] if p["task_id"] == str(task_id)
                   and (episode_id is None or str(p.get("episode_id") or "") == str(episode_id or ""))]
        if not targets:
            registry = store.get_closeout_registry(task_id, episode_id)
            targets = [{"task_id": str(task_id), "episode_id": episode_id, "kind": kind}] if registry else []
        if not targets:
            return {"changed_points": 0, "skipped": "episode_not_closed"}
        changed, unresolved = 0, []
        done = set()
        for target in targets:
            registry = store.get_closeout_registry(target["task_id"], target.get("episode_id"))
            if registry:
                n, missing = _refresh_episode_points(harness, registry, kind=target.get("kind", kind))
                changed += n
                unresolved.extend(missing)
                done.add((target["task_id"], str(target.get("episode_id") or "")))
        state["pending_episodes"] = [p for p in state.get("pending_episodes") or []
            if (p["task_id"], str(p.get("episode_id") or "")) not in done]
        if unresolved:
            state.setdefault("coverage", {"backfill_required": True}).update(state="partial", revision_sources_unavailable=len(unresolved))
        state = _publish(harness, state, changed=changed)
        if not changed:
            _write_state(store, state)
        return {"changed_points": changed, "unrecoverable_revision_sources": len(unresolved),
                "point_revision": state.get("point_revision")}


def capture_before_retention(harness, episodes):
    """Capture only still-missing points of the episodes about to lose detail."""
    with harness.store.transaction():
        changed, unresolved = 0, []
        for episode in episodes:
            r = harness.store.get_closeout_registry(episode["task_id"], episode.get("episode_id"))
            if r:
                n, missing = _refresh_episode_points(harness, r, only_missing=True, kind="retention")
                changed += n
                unresolved.extend(missing)
        state = _meta(harness.store)
        if unresolved:
            state.setdefault("coverage", {"backfill_required": True}).update(state="partial", retention_sources_unavailable=len(unresolved))
        _publish(harness, state, changed=changed)
        return {"captured_or_revised": changed, "unrecoverable": len(unresolved),
                "unrecoverable_evaluation_ids": sorted(set(unresolved))}


def rebuild(harness):
    """Repair pending targeted revisions, then regroup durable points exactly."""
    with harness.store.transaction():
        state = _meta(harness.store)
        changed, remaining, missing = 0, [], []
        for p in state.get("pending_episodes") or []:
            registry = harness.store.get_closeout_registry(p["task_id"], p.get("episode_id"))
            if not registry:
                remaining.append(p)
                continue
            n, unresolved = _refresh_episode_points(harness, registry, kind=p.get("kind", "fact_revision"))
            changed += n
            missing.extend(unresolved)
        state["pending_episodes"] = remaining
        if missing:
            state.setdefault("coverage", {"backfill_required": True}).update(state="partial", revision_sources_unavailable=len(missing))
        state = _publish(harness, state, changed=changed, force=True)
        return {"point_revision": state["point_revision"], "summary_revision": state["summary_revision"],
                "n_active_points": state["summary"]["diagnostics"]["n_active_points"]}


def readonly_admin(home, *, preview=False):
    """Read the original through SQLite's read-only backup, operate on a copy.

    Status uses a read-only SQLite connection. Preview needs native evaluation
    readers; a private backup keeps their additive Store initialization away
    from the original. Neither operation changes source facts or archives.
    """
    import sqlite3
    import tempfile
    from types import SimpleNamespace
    from or_harness.api import ORHarness
    from or_harness.core.storage import resolve_home
    original = resolve_home(home)
    db = original / "or_harness.db"
    if not db.is_file():
        raise ValueError("Harness database does not exist: " + str(db))
    if not preview:
        source = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        source.row_factory = sqlite3.Row
        try:
            return status(SimpleNamespace(store=SimpleNamespace(conn=source, loads=json.loads)))
        finally:
            source.close()
    with tempfile.TemporaryDirectory(prefix="or-wm-stats-preview-") as temporary:
        copied = Path(temporary) / "or_harness.db"
        source = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        target = sqlite3.connect(str(copied))
        try:
            source.backup(target)
        finally:
            target.close()
            source.close()
        h = ORHarness(temporary)
        # Only artifact/archive reads use this path. All SQL writes (including
        # old-store schema setup) belong to the disposable Store above.
        h.home = original
        try:
            return backfill(h, dry_run=True) if preview else status(h)
        finally:
            h.close()
