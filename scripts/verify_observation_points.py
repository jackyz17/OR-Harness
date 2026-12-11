#!/usr/bin/env python3
"""Offline Phase 1.1 acceptance; never contacts a model/embedding/solver.

Use one frozen 50-record input for all sizes and source versions. Runtime
closeout uses the actual C-only implementation path and an in-process scripted
HTTP-provider subclass. Material replay preserves the Phase 0.5 selected cases.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


class Meter:
    """Python SELECT calls/time/UTF-8 text cells; not physical disk/page I/O."""
    def __init__(self, connection):
        self.raw, self.n, self.seconds, self.rows, self.text_bytes = connection, 0, 0., 0, 0

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def snapshot(self):
        return {"select_calls": self.n, "read_s": self.seconds, "rows": self.rows, "text_bytes": self.text_bytes}

    def delta(self, before):
        return {k: v - before[k] for k, v in self.snapshot().items()}

    def execute(self, sql, *args):
        start = time.perf_counter()
        cursor = self.raw.execute(sql, *args)
        read = sql.lstrip().upper().startswith("SELECT")
        if read:
            self.n += 1
            self.seconds += time.perf_counter() - start
        meter = self
        class Cursor:
            def __getattr__(self, name): return getattr(cursor, name)
            def record(self, row):
                if read and row is not None:
                    meter.rows += 1
                    meter.text_bytes += sum(len(v.encode()) for v in row if isinstance(v, str))
                return row
            def fetchone(self):
                start = time.perf_counter(); row = cursor.fetchone()
                if read: meter.seconds += time.perf_counter() - start
                return self.record(row)
            def fetchall(self):
                start = time.perf_counter(); rows = cursor.fetchall()
                if read: meter.seconds += time.perf_counter() - start
                return [self.record(row) for row in rows]
            def __iter__(self):
                while True:
                    start = time.perf_counter(); row = cursor.fetchone()
                    if read: meter.seconds += time.perf_counter() - start
                    if row is None: break
                    yield self.record(row)
        return Cursor()


def sources(root):
    result = {}
    for name in ("api", "core.storage", "world_model.episode_closeout", "world_model.conditional_history",
                 "world_model.observation_points", "world_model.context", "world_model.request_budget"):
        expected = root / "src/or_harness" / (name.replace(".", "/") + ".py")
        if not expected.exists(): continue
        module = __import__("or_harness." + name, fromlist=["_"])
        actual = Path(module.__file__).resolve()
        assert actual == expected.resolve(), (actual, expected)
        result[name] = hashlib.sha256(actual.read_bytes()).hexdigest()
    return result


def expanded(data, n):
    profiles = [("allocation", "milp"), ("routing", "network"), ("scheduling", "scheduling"), ("inventory", "lp")]
    result = []
    for i in range(n):
        p, e = copy.deepcopy(data["predictions"][i % len(data["predictions"])]), copy.deepcopy(data["evaluations"][i % len(data["evaluations"])])
        p["prediction_id"], e["prediction_id"], e["evaluation_id"] = "seed-p-" + str(i), "seed-p-" + str(i), "seed-e-" + str(i)
        p["candidate"].update(task_id="seed-t-" + str(i), episode_id="E", solver="highs" if i % 2 else "python")
        e.update(task_id=p["candidate"]["task_id"], episode_id="E", model_identity="fixture@1", created_at=80.)
        p["trace"]["created_at"] = 50.
        info = p["trace"]["model_info"]
        info.update(provider_model="fixture", provider_version="1", bound_action_id="seed-a-" + str(i))
        info.pop("decision_action_id", None)
        family, pc = profiles[i % len(profiles)]
        for conditions in (info["cost_conditions"], e["cost"]["observed_fact"]["conditions"]):
            conditions["family"] = family
            conditions.setdefault("structure", {})["problem_class"] = pc
            conditions.setdefault("solver_conditions", {})["solver"] = p["candidate"]["solver"]
        e["cost"]["observed_fact"].update(method_actual=None, execution_ids=["seed-ex-" + str(i)])
        e["risk"]["observed_units"] = {"environment_failure": {"unit": "execution", "unit_ids": ["seed-ex-" + str(i)]}}
        result.append((p, e, {"task_id": e["task_id"], "episode_id": "E", "closed_at": 90. + i,
            "terminal_state": "completed", "evaluation_ids": [e["evaluation_id"]], "published": True}))
    return result


def load(h, rows):
    from or_harness.world_model.contracts import StrategyOutcomePrediction
    from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation, _put_evaluation
    with h.store.transaction():
        for p, e, registry in rows:
            h.strategy_predictions._save(StrategyOutcomePrediction.from_dict(p))
            _put_evaluation(h.store, StrategyPredictionEvaluation.from_dict(e))
            h.store.put_closeout_registry(**registry)


def initialize(h, root):
    from or_harness.world_model import episode_closeout as ec
    if (root / "src/or_harness/world_model/observation_points.py").exists():
        from or_harness.world_model.observation_points import backfill
        return backfill(h)
    return ec.republish_calibration(h)


def old_50_retention(h, rows):
    """Same pre-1.1 archive state for A/B/C; setup, not a runtime branch."""
    from or_harness.world_model import episode_closeout as ec
    old = {p["prediction_id"]: (p, e, r) for p, e, r in rows[:-50]}
    if not old: return
    evaluations = {e["evaluation_id"]: (p, e, r) for p, e, r in old.values()}
    records = []
    for row in h.store.conn.execute("SELECT prediction_id,payload FROM contract_predictions"):
        if row["prediction_id"] in old:
            p, e, r = old[row["prediction_id"]]
            records.append({"archive_id": "contract_prediction|" + p["prediction_id"], "record_type": "contract_prediction",
                "prediction_id": p["prediction_id"], "task_id": r["task_id"], "episode_id": "E", "payload": row["payload"], "archived_at": 1700000000.})
    for row in h.store.conn.execute("SELECT key,value FROM meta WHERE key LIKE 'strategy_evaluation|%'"):
        identity = row["key"].split("|", 1)[1]
        if identity in evaluations:
            p, e, r = evaluations[identity]
            records.append({"archive_id": "evaluation|" + identity, "record_type": "evaluation", "evaluation_id": identity,
                "task_id": r["task_id"], "episode_id": "E", "payload": row["value"], "archived_at": 1700000000.})
    ec._append_archive_records(h, records, ec.CalibrationPolicy())
    with h.store.transaction() as c:
        h.store.delete_contract_predictions(list(old))
        h.store.delete_evaluation_many(list(evaluations))
        c.executemany("UPDATE episode_closeouts SET archived=1 WHERE task_id=? AND episode_id=?",
            [(r["task_id"], "E") for _, _, r in old.values()])


def restore_baseline_window(h, rows, window):
    """Give the old B implementation the same recoverable recent records.

    Old code has no archive recovery command. This fixture-only restoration
    uses the original frozen values, without changing its runtime algorithm.
    """
    from or_harness.world_model.contracts import StrategyOutcomePrediction
    from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation, _put_evaluation
    with h.store.transaction() as c:
        for p, e, r in rows[-window:]:
            if not h.store.get_contract_prediction(p["prediction_id"]):
                h.strategy_predictions._save(StrategyOutcomePrediction.from_dict(p))
                _put_evaluation(h.store, StrategyPredictionEvaluation.from_dict(e))
                c.execute("UPDATE episode_closeouts SET archived=0 WHERE task_id=? AND episode_id=?", (r["task_id"], "E"))


def offline_provider():
    from or_harness.world_model.provider import HttpChatProvider
    from or_harness.experiments import scripted_prediction_payload
    from or_harness.planning_runtime import current_run
    class Offline(HttpChatProvider):
        def describe(self): return {"provider": "offline-scripted", "model": "fixture", "version": "1"}
        def predict(self, request, timeout_s=None):
            self.started = time.perf_counter()
            self.performance = current_run().snapshot() if current_run() else {}
            from or_harness.world_model import request_budget as b
            from or_harness.world_model.strategy_prediction import system_prompt_for_request
            self.body = self.budget_payload(b.strip_request_diagnostics(request), system_prompt_for_request(request))
            self.request_size = copy.deepcopy(request.get("request_size"))
            return {"payload": scripted_prediction_payload(request, lambda item: {
                "benefit": {**{k: item["benefit_convention"][k] for k in ("kind", "metric", "unit")},
                    "value": .8, "baseline": {"kind": "unknown", "note": "offline fixture"}},
                "cost": {"output_tokens": 2048, "remaining_latency_s": 180, "tool_calls": 3, "retries": .2},
                "risk": {"events": [{"event": name, "probability": .1} for name in ("implementation_failure", "timeout", "environment_failure")]},
                "capability_gain": {"decision": 0}}), "usage": {}, "latency_s": 0}
    return Offline("http://offline.invalid", "fixture", "", max_output_tokens=12288)


def storage(h):
    import sqlite3
    conn = h.store.conn
    total = conn.execute("PRAGMA page_count").fetchone()[0] * conn.execute("PRAGMA page_size").fetchone()[0]
    point = conn.execute("SELECT 1 FROM sqlite_master WHERE name='wm_observation_points'").fetchone()
    try:
        point_pages = conn.execute("SELECT COALESCE(SUM(pgsize),0) FROM dbstat WHERE name='wm_observation_points' OR name LIKE '%wm_points%' OR name='sqlite_autoindex_wm_observation_points_1'").fetchone()[0]
    except sqlite3.OperationalError:
        point_pages = None
    return {"database_page_bytes": total,
        "free_page_bytes": conn.execute("PRAGMA freelist_count").fetchone()[0] * conn.execute("PRAGMA page_size").fetchone()[0],
        "point_table_and_index_page_bytes": point_pages,
        "point_bytes": conn.execute("SELECT COALESCE(SUM(length(CAST(payload AS BLOB))),0) FROM wm_observation_points").fetchone()[0] if point else 0,
        "points": conn.execute("SELECT COUNT(*) FROM wm_observation_points").fetchone()[0] if point else 0,
        "summary_bytes": conn.execute("SELECT COALESCE(SUM(length(CAST(value AS BLOB))),0) FROM meta WHERE key='conditional_history|published'").fetchone()[0],
        "online_predictions": conn.execute("SELECT COUNT(*) FROM contract_predictions").fetchone()[0],
        "paired_bytes": conn.execute("SELECT length(CAST(value AS BLOB)) FROM meta WHERE key='paired_feedback|published'").fetchone()[0]}


def conditional_size(request, provider):
    """Marginal full-body estimate after shared-table pruning, not server usage."""
    from or_harness.world_model import request_budget as b
    from or_harness.world_model.strategy_prediction import system_prompt_for_request
    without = copy.deepcopy(b.strip_request_diagnostics(request))
    n = 0
    for _, view in b._material_contexts(without):
        n += len((view.pop("conditional_history", {}) or {}).get("profiles") or [])
    if "shared_history" in without:
        b._prune_joint_material(without)
    prompt = system_prompt_for_request(request)
    full = b.measure_request(request, prompt, provider=provider)
    removed = b.measure_request(without, prompt, provider=provider)
    body = provider.budget_payload(b.strip_request_diagnostics(request), prompt)
    return {"physical_profile_references": n, "marginal_request_tokens": full["tokens"] - removed["tokens"],
        "full_body_bytes": len(encoded(body).encode()), "token_basis": full["basis"], "server_usage_verified": False}


def runtime(args, h, provider):
    from or_harness.world_model import episode_closeout as ec
    from or_harness.planning_runtime import PlanningRun, planning_run
    meter = Meter(h.store.conn)
    raw = h.store._local.conn
    h.store._local.conn = meter
    publications, plans, closes = [], [], []
    try:
        for _ in range(args.repetitions):
            reads = meter.snapshot(); tick = time.monotonic(); run = PlanningRun(tick, tick + 240, tick + 480)
            started = time.perf_counter()
            with planning_run(run): summary = ec.republish_calibration(h)
            publications.append({"s": time.perf_counter() - started, "reads": meter.delta(reads), "performance": run.snapshot()})
        for i in range(args.repetitions):
            task = {"task_id": "native-close-" + str(i), "family": "allocation", "text": "Linear allocation with unchanged original constraints."}
            reads = meter.snapshot(); started = time.perf_counter(); provider.started = None
            plan = h.plan_next(task, "E", candidates=[{"action_type": "execute_strategy", "solver": "highs",
                "method": {"name": "offline modelling", "steps": ["formulate", "verify"]}}])
            if not plan.get("selected_prediction_id"):
                raise RuntimeError("offline fixture did not get a valid prediction/selection: " + str(plan.get("reason")))
            plans.append({"preprocessing_s": provider.started - started, "total_s": time.perf_counter() - started,
                "reads": meter.delta(reads), "performance": provider.performance,
                "model_calls": plan.get("model_calls_made"), "request_size": provider.request_size})
            p = h.strategy_predictions.get(plan["selected_prediction_id"])
            decision = h.actions.get(p.trace.model_info["decision_action_id"])
            choice = h.actions.get(decision.outcome["implementation_selection_action_id"])
            end = time.time()
            h.report_action("model", task, "E", started_at=end, ended_at=end, params={"phase": "implementation"},
                outcome={"implementation_coverage": {"prediction_id": p.prediction_id, "from": choice.started_at,
                    "through": end, "implemented": True, "complete": True, "candidate_complete": True,
                    "observer": "offline deterministic fixture", "evidence_refs": ["fixture://implementation"]}})
            h.report_action("finish_task", task, "E")
            reads = meter.snapshot(); tick = time.monotonic(); run = PlanningRun(tick, tick + 240, tick + 480)
            started = time.perf_counter()
            with planning_run(run): closed = h.close_episode(task["task_id"], "E")
            if not closed.get("evaluations"):
                raise AssertionError("native closeout did not evaluate the C-only implementation")
            closes.append({"s": time.perf_counter() - started, "reads": meter.delta(reads), "performance": run.snapshot(),
                "n_evaluations": len(closed["evaluations"]), "recent_episodes": closed["calibration_summary"]["n_window_episodes"]})
        return {"publication": publications, "plan_next": plans, "closeout": closes,
            "window": summary["window"], "long_term_executions": h.bank.count()}
    finally:
        h.store._local.conn = raw


def material(args, h, provider):
    from or_harness.world_model import request_budget as b
    from or_harness.world_model.contracts import CandidateRef
    from or_harness.world_model.strategy_prediction import system_prompt_for_request
    helper_path = Path(__file__).with_name("verify_wm_material_delivery.py")
    spec = importlib.util.spec_from_file_location("material_replay", helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    samples = json.loads(args.samples.read_text())["samples"]
    results = []
    for sample in samples:
        start = time.perf_counter()
        request = copy.deepcopy(sample["request"])
        problem = request["prediction_context"]["joint_problem"]
        ctx = h.build_prediction_context({"task_id": sample["sample_id"], "family": problem["profile"].get("family"), "text": problem.get("text", "")}, "offline")
        ctx.joint.profile.update(problem["profile"])
        for candidate in request.get("candidates") or [{"candidate": request.get("candidate"), "prediction_context": request["prediction_context"]}]:
            projected = ctx.provider_view(g_candidate=CandidateRef.from_dict({"action_type": "execute_strategy", **candidate["candidate"]}))
            target = candidate["prediction_context"]
            for block, fields in (("g_candidate_evidence", ("global_history",)), ("cost_evidence", ("global_cost",)),
                    ("implementation_r_evidence", ("global_event_base_rates", "solver_interface_base_rate", "global_prediction_performance"))):
                location = target.get(block) or request["prediction_context"].get(block)
                if location is not None:
                    for key in fields: location[key] = copy.deepcopy((projected.get(block) or {}).get(key))
            if projected.get("conditional_history"): target["conditional_history"] = projected["conditional_history"]
        if request.get("candidates"):
            blocks = [c["prediction_context"].get("conditional_history") for c in request["candidates"]]
            if blocks[0] and all(v == blocks[0] for v in blocks[1:]):
                request["prediction_context"]["conditional_history"] = blocks[0]
                for c in request["candidates"]: c["prediction_context"].pop("conditional_history", None)
        request, _ = helper.assemble({"request": request}, provider)
        assembly_s = time.perf_counter() - start
        before_profiles = conditional_size(request, provider)
        start = time.perf_counter()
        result = b.enforce_full_request_budget(request, system_prompt_for_request(request), provider=provider)
        trim_s = time.perf_counter() - start
        wire = b.strip_request_diagnostics(request)
        b.resolve_joint_material(wire, wire.get("shared_history") or {})
        results.append({"sample_id": sample["sample_id"], "pressure": sample["pressure"], "sendable": result["sendable"],
            "tokens": result["tokens"], "token_basis": result["token_basis"], "trims": result["n_trim_stages"],
            "assembly_s": assembly_s, "trim_s": trim_s, "materials": result["material_delivery"],
            "profiles_before": before_profiles, "profiles_after": conditional_size(request, provider)})
    return {"samples_sha256": fingerprint(samples), "results": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("runtime", "material"))
    p.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--points", type=int, default=250)
    p.add_argument("--window", type=int, default=250)
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--samples", type=Path)
    p.add_argument("--group", default="C")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.points, args.window, args.repetitions) < 1: p.error("points/window/repetitions must be positive")
    if args.command == "material" and not args.samples: p.error("material requires the frozen --samples file")
    import sys
    sys.path.insert(0, str(args.source_root / "src"))
    os.environ.update(OR_CALIBRATION_WINDOW=str(args.window), OR_EMBEDDING_BACKEND="none",
        OR_HARNESS_INPUT_BUDGET_TOKENS="105000", OR_HARNESS_WM_PREDICTION_MODE="joint", OR_WM_RESPONSE_FORMAT="json_schema")
    from or_harness.api import ORHarness
    data = json.loads(args.fixture.read_text())
    rows = expanded(data, args.points)
    result = {"scope": "isolated synthetic history; scripted in-process responses, no model/solver/remote embedding calls",
        "group": args.group, "points": args.points, "window": args.window, "fixture_sha256": fingerprint(data),
        "expanded_history_sha256": fingerprint(rows), "sources": sources(args.source_root)}
    with tempfile.TemporaryDirectory(prefix="or-stats-acceptance-") as home:
        provider = offline_provider()
        h = ORHarness(home, world_model=provider, induction_mode="frozen")
        try:
            start = time.perf_counter(); load(h, rows); result["fixture_load_s"] = time.perf_counter() - start
            start = time.perf_counter(); old_50_retention(h, rows); result["legacy_archive_setup_s"] = time.perf_counter() - start
            if not (args.source_root / "src/or_harness/world_model/observation_points.py").exists():
                restore_baseline_window(h, rows, args.window)
            start = time.perf_counter(); initialized = initialize(h, args.source_root); result["initialize_s"] = time.perf_counter() - start
            result["initialization_report"] = initialized if "source_counts" in initialized else {"recent_episodes": initialized["n_window_episodes"]}
            result["storage_before"] = storage(h)
            result[args.command] = runtime(args, h, provider) if args.command == "runtime" else material(args, h, provider)
            result["storage_after"] = storage(h)
            if args.command == "runtime" and (args.source_root / "src/or_harness/world_model/observation_points.py").exists():
                assert result["storage_after"]["points"] == args.points + args.repetitions, "native closeouts did not persist their own numeric points"
        finally:
            h.close()
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.group, args.command, args.points, "completed", flush=True)


if __name__ == "__main__": main()
