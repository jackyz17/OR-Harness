"""Descriptive distributions. No fitted correction, bank scan or model call.

The three distributions share qualification and grouping. Persistence supplies
the population; projection never selects local cases to estimate a base rate.
"""
from __future__ import annotations

import copy
import json
import math
from collections import Counter, defaultdict

from or_harness.adapters.solver import canonical_solver_interface
from or_harness.world_model.conditions import digest
from or_harness.world_model.contracts import (
    FAITHFUL_G_METRIC, FAITHFUL_G_OBSERVATION_VERSION, COST_SYSTEM_WINDOW_VERSION,
    RETRIES_FUTURE_VERSION, R_OBSERVATION_VERSION, R_FORMAL_OBSERVATION_VERSION,
    R_CONVENTION,
)
from or_harness.world_model.cost_signal import _quantile, number
from or_harness.planning_runtime import timed_function, count, check

VERSION = "wm-cond-hist/1"
STATE_MIN_EPISODES = 10
SOLVER_MIN_EPISODES = 5
_RARE = {"R." + event for event in R_CONVENTION["events"] if event != "implementation_failure"}


def _finite(value):
    return (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) else None)


def _probability(value):
    value = _finite(value)
    return value if value is not None and 0 <= value <= 1 else None


def _label(value):
    if value == "occurred":
        return 1
    if value == "not_occurred":
        return 0
    return int(value) if _probability(value) in (0, 1) else None


def _known(value):
    return value.strip() if isinstance(value, str) and value.strip() and value.strip().lower() not in ("unknown", "(unknown)") else None


def _row_conditions(row):
    declared = row.get("prediction_conditions")
    if declared is None:
        # This is the frozen prediction condition, NOT actual_solving_conditions
        # or execution_conditions.comparison_key.
        declared = (row.get("cost_observed_fact") or {}).get("conditions") or {}
    structure = declared.get("structure") or {}
    return {"family": _known(declared.get("family")),
            "problem_class": _known(structure.get("problem_class")),
            "solver": canonical_solver_interface(_known((declared.get("solver_conditions") or {}).get("solver")))}


def _metrics(row):
    """Qualification uses the same versioned facts as existing G/C/R views."""
    from or_harness.world_model.g_signal import pair_g_fact, _pair_g_observation
    from or_harness.world_model.history_retrieval import _cost_values_from_pair
    values = {}
    valid_prediction = row.get("valid_prediction", True)
    benefit = pair_g_fact(row)
    if (benefit.get("metric") == FAITHFUL_G_METRIC and
            benefit.get("observation_rule_version") == FAITHFUL_G_OBSERVATION_VERSION):
        observed, _ = _pair_g_observation(row)
        if observed is not None:
            # Separate faithful facts never inherit another benefit currency.
            predicted = _probability(benefit.get("predicted")) if valid_prediction else None
            values["G"] = (float(observed), predicted, None)
    fact = row.get("cost_observed_fact") or {}
    for dimension, actual in _cost_values_from_pair(row).items():
        if (dimension in (fact.get("lower_bounds") or {}) and
                dimension not in (fact.get("values") or {})):
            continue  # a censored lower bound is not a complete observation
        measured = (row.get("cost_measured") or {}).get(dimension) or {}
        predicted = number(measured.get("predicted")) if valid_prediction and row.get("valid_cost_prediction", True) else None
        if measured.get("actual") is not None and measured["actual"] != actual:
            predicted = None  # conflicting currencies cannot form a residual
        values["C." + dimension] = (actual, predicted, None)
    probabilities = {e.get("event"): _probability(e.get("probability"))
                     for e in row.get("risk_predicted") or []}
    for event in row.get("risk_actual") or []:
        name = event.get("event")
        if name not in R_CONVENTION["events"]:
            continue
        expected = R_FORMAL_OBSERVATION_VERSION if name == "environment_failure" else R_OBSERVATION_VERSION
        version = (event.get("observation_rule_version") or row.get("risk_observation_rule_version") or
                   next((v for v, code in (row.get("risk_observation_rule_versions") or {}).items()
                         if code == event.get("rule")), None))
        actual = _label(event.get("label"))
        if version == expected and actual is not None and event.get("eligibility") not in (
                "unobserved", "inapplicable", "incomparable", "pending", "identity_mismatch"):
            scored = _probability(event.get("brier")) is not None
            values["R." + name] = (float(actual), probabilities.get(name) if valid_prediction and scored and row.get("valid_risk_prediction", True) else None, None)
    normalized = row.get("normalized_c") or {}
    if valid_prediction and _probability(normalized.get("actual")) is not None and _probability(normalized.get("predicted")) is not None:
        values["C.normalized"] = (normalized["actual"], normalized["predicted"], normalized["basis_digest"])
    return values


def _distribution(values, *, probability=False, retries=False):
    if not values:
        return {}
    result = {"mean": round(sum(values) / len(values), 6)}
    if probability:
        positive = sum(x == 1 for x in values)
        return {"positive": positive, "negative": len(values) - positive, "rate": result["mean"]}
    result.update(p50=_quantile(values, .5), p90=_quantile(values, .9))
    if retries:
        nonzero = [x for x in values if x > 0]
        result.update(zero_rate=round((len(values) - len(nonzero)) / len(values), 6),
                      with_retry_rate=round(len(nonzero) / len(values), 6),
                      nonzero={"n": len(nonzero), **(_distribution(nonzero) if nonzero else {})})
    return result


def _summarize(bucket, *, level, conditions, model, min_episodes, observation_keys):
    outcome, predicted, residual, support = {}, {}, {}, {}
    for metric, data in sorted(bucket.items()):
        if level != "global" and metric in _RARE:
            continue
        actuals = [a for a, _, _, _ in data]
        episodes = {episode for _, _, episode, _ in data}
        matched = [(a, p, ep, scale) for a, p, ep, scale in data if p is not None]
        matched_episodes = {ep for _, _, ep, _ in matched}
        enough = len(episodes) >= min_episodes
        enough_matched = len(matched_episodes) >= min_episodes
        support[metric] = {"n_observations": len(data), "n_distinct_episodes": len(episodes),
            "n_matched": len(matched), "n_matched_episodes": len(matched_episodes),
            "support": "supported" if enough else "sparse",
            "matched_support": "supported" if enough_matched else "sparse"}
        if not enough and level != "global":
            continue
        is_probability = metric == "G" or metric.startswith("R.")
        outcome[metric] = _distribution(actuals, probability=is_probability, retries=metric == "C.retries")
        if is_probability:
            support[metric]["positive_episode_support"] = len({ep for a, _, ep, _ in data if a == 1})
        if not matched or not enough_matched and level != "global":
            continue
        ps = [p for _, p, _, _ in matched]
        actual_matched = [a for a, _, _, _ in matched]
        predicted[metric] = _distribution(ps)
        if is_probability and len(matched_episodes) >= STATE_MIN_EPISODES:
            predicted[metric]["p10"] = _quantile(ps, .1)
        if len(matched) != len(data):
            # Direct comparisons use this aligned actual mean, not a broader prior.
            predicted[metric]["matched_outcome_mean"] = round(sum(actual_matched) / len(matched), 6)
        errors = [a - p for a, p, _, _ in matched]
        residual[metric] = {"mean_signed_error": round(sum(errors) / len(errors), 6)}
        if is_probability:
            residual[metric]["brier"] = round(sum(e * e for e in errors) / len(errors), 6)
        else:
            residual[metric]["mae"] = round(sum(abs(e) for e in errors) / len(errors), 6)
            if metric not in ("C.retries", "C.normalized"):
                logs = [math.log(a) - math.log(p) for a, p, _, _ in matched if a > 0 and p > 0]
                residual[metric]["log_actual_over_predicted"] = {
                    "n": len(logs), "excluded_zero_pairs": len(matched) - len(logs),
                    "coverage": round(len(logs) / len(matched), 6),
                    **({"p50": _quantile(logs, .5), "p10": _quantile(logs, .1), "p90": _quantile(logs, .9)} if logs else {})}
        if metric == "C.normalized":
            support[metric]["n_frozen_scale_weight_sets"] = len({s for _, _, _, s in matched})
    episodes = {ep for data in bucket.values() for _, _, ep, _ in data}
    return {"profile_id": "ch_" + digest([model, level, conditions])[:16],
        "_population_key": digest(sorted(observation_keys)), "n_observations": len(observation_keys),
        "model_identity": model, "condition_level": level, "conditions": conditions,
        "n_distinct_episodes": len(episodes), "min_episodes": min_episodes,
        "support": support, "outcome_distribution": outcome,
        "prediction_distribution": predicted, "residual_distribution": residual}


def _same_population_and_support(profile, global_):
    return (bool(profile.get("_population_key")) and profile.get("_population_key") == global_.get("_population_key")
            and all(s == global_["support"].get(m) for m, s in profile["support"].items()))


def observation_exclusion(row, as_of):
    """Common identity/availability gate for publication and durable points."""
    available = number(row.get("available_at"))
    ends = [(row.get("cost_observed_fact") or {}).get("window", {}).get("end"),
            (row.get("implementation_observation") or {}).get("end")]
    return ("identity_mismatch" if row.get("identity_matches") is False else
        "pending_or_unexecuted" if row.get("state") == "pending" or row.get("executed") is False else
        "unproven_or_future_availability" if available is None or available > as_of else
        "unproven_or_future_outcome_end" if any(end is not None and (number(end) is None or end > as_of) for end in ends) else
        "missing_identity" if not row.get("evaluation_id") or not row.get("prediction_id") or not row.get("task_id") or "episode_id" not in row else None)


@timed_function("conditional_history_aggregation")
def build_conditional_history(rows, *, as_of, source, window=None, publication_time=None,
                              prediction_model=None):
    """One exact grouping pass over eligible numeric facts supplied by a caller.

    With prediction_model, comparable outcomes from other predictors remain
    observations; only this model's forecasts can enter matched distributions.
    The reserved outcome-only identity '*' has no matched forecasts.
    """
    as_of = number(as_of)
    if as_of is None:
        raise ValueError("conditional history as_of must be a finite nonnegative timestamp")
    count("conditional_history_aggregations")
    groups, excluded, seen = {}, Counter(), set()
    models = set()
    for row in rows:
        check("conditional_history_aggregation")
        count("conditional_history_input_rows")
        episode = (str(row.get("task_id") or ""), str(row.get("episode_id") or ""))
        reason = observation_exclusion(row, as_of)
        if reason:
            excluded[reason] += 1
            continue
        # A candidate's one frozen prediction owns its possibly many Executes.
        # Repeated online/archive evaluation rows cannot add another observation.
        key = (episode, row["prediction_id"])
        if key in seen:
            excluded["duplicate_candidate_observation"] += 1
            continue
        seen.add(key)
        original_model = str(row.get("model_identity") or "(unknown)")
        model = str(prediction_model) if prediction_model is not None else original_model
        models.add(model)
        metrics = _metrics(row)
        if prediction_model is not None and (prediction_model == "*" or original_model != prediction_model):
            metrics = {m: (a, None, s) for m, (a, _, s) in metrics.items()}
        if not metrics:
            excluded["no_qualified_metric"] += 1
            continue
        c = _row_conditions(row)
        axes = [("global", {})]
        if c["problem_class"]:
            axes.append(("problem_class", {"problem_class": c["problem_class"]}))
            if c["family"]:
                axes.append(("family+problem_class", {k: c[k] for k in ("family", "problem_class")}))
        if c["solver"]:
            axes.append(("solver", {"solver": c["solver"]}))
        for level, conditions in axes:
            group = groups.setdefault((model, level, json.dumps(conditions, sort_keys=True)),
                                      {"metrics": defaultdict(list), "keys": set()})
            group["keys"].add(key)
            for metric, (a, p, scales) in metrics.items():
                group["metrics"][metric].append((a, p, episode, scales))
    profiles = []
    for (model, level, raw), group in sorted(groups.items()):
        minimum = SOLVER_MIN_EPISODES if level == "solver" else STATE_MIN_EPISODES
        profiles.append(_summarize(group["metrics"], level=level, conditions=json.loads(raw), model=model,
                                  min_episodes=minimum, observation_keys=group["keys"]))
    globals_ = {p["model_identity"]: p for p in profiles if p["condition_level"] == "global"}
    for p in profiles:
        global_ = globals_[p["model_identity"]]
        if p is not global_ and _same_population_and_support(p, global_):
            p["same_population_as_global"] = global_["profile_id"]
            for name in ("outcome_distribution", "prediction_distribution", "residual_distribution"):
                p[name] = {}  # exact publication-level alias, not another numeric copy
    return {"version": VERSION, "source": source, "as_of": as_of,
        "published_at": publication_time, "window": copy.deepcopy(window or {"kind": "published_closed_episode_window", "size": 50}),
        "population": "closed_window_observations; predictions/residuals = matched_observed_predictions",
        "models": sorted(models), "profiles": profiles,
        "diagnostics": {"n_candidates": len(seen), "excluded": dict(excluded), "n_profiles_generated": len(profiles)}}


def _frozen_scores(harness, samples, as_of):
    """One indexed publication-time read, no per-candidate lookup or plan I/O."""
    ids = {p.trace.model_info.get("decision_action_id") for _, p in samples}
    ids.discard(None)
    if not ids:
        return {}
    scores = {}
    ids = sorted(ids)
    for start in range(0, len(ids), 400):
        chunk = ids[start:start + 400]
        count("conditional_history_decision_reads")
        rows = harness.store.conn.execute("SELECT payload FROM action_records WHERE action_id IN (" +
            ",".join("?" for _ in chunk) + ")", chunk).fetchall()
        for stored in rows:
            action = harness.store.loads(stored["payload"])
            if (action.get("status") == "running" or number(action.get("ended_at")) is None or action["ended_at"] > as_of
                    or action.get("source") == "hypothetical" or action.get("action_type") != "select_strategy"):
                continue
            for candidate in (action.get("outcome") or {}).get("candidates") or []:
                if candidate.get("prediction_id"):
                    scores[candidate["prediction_id"]] = {"score": candidate.get("score") or {},
                        "candidate": candidate.get("candidate_ref"), "task_id": action.get("task_id"),
                        "episode_id": action.get("episode_id")}
    return scores


def _normalized(row, prediction, scored):
    score = scored.get("score") or {}
    basis = score.get("scoring_basis") or {}
    dims, scales, weights = (basis.get("cost_dimensions") or [], basis.get("cost_scales") or {}, basis.get("cost_weights") or {})
    if (not dims or basis.get("cost_normalization") != "predicted / (predicted + scale)" or
            scored.get("task_id") != row["task_id"] or scored.get("episode_id") != row["episode_id"] or
            digest(scored.get("candidate")) != digest(prediction.candidate.to_dict())):
        return None
    qualified = _metrics(row)
    actual = {d: qualified["C." + d][0] for d in dims if "C." + d in qualified}
    expected = {d: qualified.get("C." + d, (None, None, None))[1] for d in dims}
    if any(d not in actual or expected[d] is None or number(scales.get(d)) in (None, 0) or number(weights.get(d)) is None for d in dims):
        return None
    if abs(sum(weights[d] for d in dims) - 1) > 1e-6:
        return None
    def mapped(values):
        return sum(weights[d] * ((values[d] / scales[d]) / (1 + values[d] / scales[d])
            if values[d] <= scales[d] else 1 / (1 + scales[d] / values[d])) for d in dims)
    predicted = mapped(expected)
    if _probability(score.get("cost_normalized")) is None or abs(predicted - score["cost_normalized"]) > 1.1e-6:
        return None
    return {"predicted": predicted, "actual": mapped(actual), "basis_digest": digest([dims, scales, weights]),
            "frozen_basis": {"dimensions": list(dims), "scales": dict(scales), "weights": dict(weights),
                             "normalization": basis["cost_normalization"]}}


def project_evaluations(harness, samples, *, window, as_of):
    """Project only numeric facts from the publisher's already derived rows.

    Full method/attribution prose is not built or serialized a second time.
    The raw evaluations and existing paired-feedback publication stay intact.
    """
    closed = {(str(w["task_id"]), str(w.get("episode_id") or "")): number(w.get("closed_at")) for w in window}
    scores = _frozen_scores(harness, samples, as_of)
    rows, withheld = [], Counter()
    from or_harness.world_model.strategy_prediction import model_identity_label
    from or_harness.world_model.cost_signal import uses_candidate_cost_window
    from or_harness.world_model.r_signal import r_scoring_version
    from or_harness.world_model.contracts import R_SCORING_VERSION
    for evaluation, prediction in samples:
        identity_ok = (evaluation.prediction_id == prediction.prediction_id and
            str(evaluation.task_id) == str(prediction.candidate.task_id) and
            str(evaluation.episode_id or "") == str(prediction.candidate.episode_id or ""))
        if not identity_ok:
            withheld["prediction_candidate_evaluation_identity_mismatch"] += 1
            continue
        if str(evaluation.model_identity or "(unknown)") != model_identity_label(prediction.trace.model_info):
            withheld["predictor_model_identity_mismatch"] += 1
            continue
        close = closed.get((str(evaluation.task_id), str(evaluation.episode_id or "")))
        evaluated, predicted_at = number(evaluation.created_at), number(prediction.trace.created_at)
        if (close is None or evaluated is None or predicted_at is None or predicted_at > evaluated
                or max(close, evaluated) > as_of or evaluation.state == "pending"):
            withheld["pending_or_unproven_settlement_chronology"] += 1
            continue
        info = prediction.trace.model_info or {}
        cost = evaluation.cost or {}
        if not info.get("bound_action_id") and not (
                (cost.get("observed_fact") or {}).get("window", {}).get("selection_action_id")
                and (cost.get("observed_fact") or {}).get("values")):
            withheld["no_real_candidate_binding"] += 1
            continue
        row = {"evaluation_id": evaluation.evaluation_id, "prediction_id": evaluation.prediction_id,
            "task_id": evaluation.task_id, "episode_id": evaluation.episode_id,
            "model_identity": evaluation.model_identity, "benefit": evaluation.benefit or {},
            "cost_observed_fact": cost.get("observed_fact") or {}, "cost_measured": cost.get("per_dim") or {},
            "risk_actual": list((evaluation.risk or {}).get("scored") or []) + list((evaluation.risk or {}).get("unscored") or []),
            "risk_predicted": [{"event": e.event, "probability": e.probability} for e in getattr(prediction.risk, "events", [])],
            "implementation_observation": {"end": ((evaluation.risk or {}).get("implementation_observation") or {}).get("end")},
            "available_at": as_of, "valid_prediction": prediction.status == "valid",
            "valid_cost_prediction": uses_candidate_cost_window(prediction),
            "valid_risk_prediction": r_scoring_version(prediction) == R_SCORING_VERSION,
            "candidate_digest": digest(prediction.candidate.to_dict()),
            "execution_policy": copy.deepcopy(info.get("execution_policy")),
            "prediction_contract_version": prediction.contract_version,
            "cost_prediction_contract": getattr(prediction.cost, "prediction_contract", None),
            "risk_scoring_version": r_scoring_version(prediction),
            "evaluation_rule_version": evaluation.observation_rule_version,
            "source_times": {"prediction": predicted_at, "evaluation": evaluated, "closed": close}}
        from or_harness.world_model.episode_closeout import _evaluation_execution_ids
        row["source_execution_ids"] = sorted(set(_evaluation_execution_ids(evaluation)) |
            set((cost.get("observed_fact") or {}).get("execution_ids") or []))
        declared = copy.deepcopy(prediction.trace.model_info.get("cost_conditions") or {})
        declared["solver_conditions"] = {"solver": prediction.candidate.solver}
        row["prediction_conditions"] = declared
        normalized = _normalized(row, prediction, scores.get(prediction.prediction_id) or {})
        if normalized:
            row["normalized_c"] = normalized
        rows.append(row)
    return rows, dict(withheld)


def from_evaluations(harness, samples, *, window, as_of, window_limit=None):
    """Compatibility helper for an explicitly supplied recent-window population."""
    if window_limit is None:
        from or_harness.world_model.episode_closeout import CalibrationPolicy
        window_limit = CalibrationPolicy.from_env().window
    rows, withheld = project_evaluations(harness, samples, window=window, as_of=as_of)
    result = build_conditional_history(rows, as_of=as_of, source="published_calibration_window",
        window={"kind": "last_closed_episodes", "limit": window_limit, "n_episodes": len(window)})
    result["diagnostics"]["normalized_C"] = {"n_with_frozen_basis": sum("normalized_c" in r for r in rows),
        "n_without_frozen_basis": sum("normalized_c" not in r for r in rows)}
    result["diagnostics"]["source_exclusions"] = dict(withheld)
    return result


def for_model(block, model_identity):
    out = {k: copy.deepcopy(v) for k, v in (block or {}).items() if k != "profiles"}
    out["profiles"] = [copy.deepcopy(p) for p in (block or {}).get("profiles") or [] if p.get("model_identity") == str(model_identity)]
    if not out["profiles"] and block and block.get("temporal_scope") == "cumulative_eligible_history":
        out["profiles"] = [copy.deepcopy(p) for p in block.get("profiles") or [] if p.get("model_identity") == "*"]
        out["prediction_history_status"] = "no_matched_history_for_this_model"
    out["matched_prediction_model_identity"] = str(model_identity)
    return out


def compact_profile_support(block):
    """Group identical support records in the provider projection only.

    Each entry names every metric it covers; no implicit sample counts or new
    reference protocol. Published/frozen profiles retain their per-metric map.
    """
    for profile in block.get("profiles") or []:
        support = profile.get("support") or {}
        if not isinstance(support, dict):
            continue
        groups = {}
        for metric, values in support.items():
            key = json.dumps(values, sort_keys=True)
            groups.setdefault(key, {"metrics": [], **values})["metrics"].append(metric)
        profile["support"] = list(groups.values())


@timed_function("conditional_history_match")
def select_profiles(block, *, profile, solver, convention=None, as_of=None):
    """Only match and project: no aggregation, bank read or fitted adjustment."""
    if not block or block.get("version") != VERSION:
        return {}
    if as_of is not None and number(as_of) is None:
        raise ValueError("conditional history cutoff must be a finite nonnegative timestamp")
    if as_of is not None and (number(block.get("as_of")) is None or block["as_of"] > as_of or
                             number(block.get("published_at")) is None or block["published_at"] > as_of):
        return {"version": VERSION, "profiles": [], "unavailable": "unproven_or_future_publication",
                "temporal_scope": block.get("temporal_scope"), "coverage": copy.deepcopy(block.get("coverage"))}
    count("conditional_history_matches")
    pool = block.get("profiles") or []
    globals_ = [p for p in pool if p["condition_level"] == "global"]
    # An unfiltered mixed-model publication cannot be called this model's history.
    if len(globals_) != 1:
        return {"version": VERSION, "profiles": [], "source": block.get("source"),
            "temporal_scope": block.get("temporal_scope"), "coverage": copy.deepcopy(block.get("coverage")), "unavailable":
            "model_identity_not_uniquely_filtered" if globals_ else
            (block.get("diagnostics") or {}).get("unavailable", "no_qualified_published_observations")}
    global_ = globals_[0]
    state = global_
    for level, fields in (("family+problem_class", ("family", "problem_class")), ("problem_class", ("problem_class",))):
        wanted = {k: _known(profile.get(k)) for k in fields}
        found = next((p for p in pool if p["condition_level"] == level and all(wanted.values()) and
                      p["conditions"] == wanted and any(s["support"] == "supported" for s in p["support"].values())), None)
        if found:
            state = found
            break
    interface = canonical_solver_interface(_known(solver))
    action = next((p for p in pool if interface and p["condition_level"] == "solver" and
                   p["conditions"] == {"solver": interface} and any(s["support"] == "supported" for s in p["support"].values())), global_)
    selected = []
    equivalents = []
    for item in (global_, state, action):
        if item is not global_ and _same_population_and_support(item, global_):
            equivalents.append("task_state" if item is state else "candidate_action")
            continue  # exactly the same underlying observations, not just equal means
        if not any(p["profile_id"] == item["profile_id"] for p in selected):
            p = copy.deepcopy(item)
            p.pop("_population_key", None)
            # Action conditions complement task state, primarily C and implementation risk.
            if p["condition_level"] == "solver":
                allowed = {m for m in p["support"] if m.startswith("C.") or m == "R.implementation_failure"}
                for field in ("support", "outcome_distribution", "prediction_distribution", "residual_distribution"):
                    p[field] = {m: v for m, v in p[field].items() if m in allowed}
            if convention is not None and (convention.get("metric"), convention.get("observation_rule_version")) != (FAITHFUL_G_METRIC, FAITHFUL_G_OBSERVATION_VERSION):
                for field in ("support", "outcome_distribution", "prediction_distribution", "residual_distribution"):
                    p[field].pop("G", None)
            p["fallback_to_global"] = {m: "sparse_outcomes" if s["support"] != "supported" else "sparse_matched_predictions"
                for m, s in p["support"].items() if s["support"] != "supported" or s["matched_support"] != "supported"} if p["condition_level"] != "global" else {}
            selected.append(p)
    return {"version": VERSION, "source": block.get("source"), "as_of": block.get("as_of"),
        "temporal_scope": block.get("temporal_scope", "recent_closed_episode_window"),
        **{k: copy.deepcopy(block[k]) for k in ("coverage", "point_revision", "matched_prediction_model_identity",
            "observation_model_scope", "compatibility", "prediction_history_status") if k in block},
        "published_at": block.get("published_at"), "window": copy.deepcopy(block.get("window")),
        "population": block.get("population"), "residual": "observed - predicted; positive means underprediction",
        "normalized_C_basis": "each historical decision's own frozen scales/weights; heterogeneous, not today's C scale",
        "normalized_C_available": "C.normalized" in global_["support"],
        "support_thresholds": {"task_state": STATE_MIN_EPISODES, "solver": SOLVER_MIN_EPISODES},
        "action_axis": "declared solver interface; selected historical actions, not causal solver performance",
        "task_state_level": state["condition_level"], "action_level": action["condition_level"],
        "profile_axes": {"task_state": global_["profile_id"] if "task_state" in equivalents else state["profile_id"],
                         "candidate_action": global_["profile_id"] if "candidate_action" in equivalents else action["profile_id"]},
        "same_population_as_global": equivalents,
        "matched_conditions": {"task_state": copy.deepcopy(state["conditions"]), "candidate_action": copy.deepcopy(action["conditions"])},
        "fallback_reason": {"task_state": "insufficient_independent_episode_support_or_unknown_conditions" if state is global_ else None,
            "action": "insufficient_independent_episode_support_or_unknown_solver" if action is global_ else None},
        "n_profiles_available": len(pool), "n_profiles_selected": len(selected),
        "n_profiles_included": len(selected), "profiles": selected}
