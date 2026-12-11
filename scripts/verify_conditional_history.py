#!/usr/bin/env python3
"""Offline Phase 0.5/1 paired acceptance. No model/solver/network services.

material reuses frozen pre-trim requests and one independent published window.
runtime uses an isolated synthetic store and an in-process scripted provider.
Neither is a recovered Build81 request or a WM quality experiment.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def source_modules(root):
    out = {}
    for name in ("context", "history_retrieval", "request_budget", "request_meter", "strategy_prediction", "episode_closeout", "conditions", "conditional_history"):
        if not (root / "src/or_harness/world_model" / (name + ".py")).exists():
            continue
        module = __import__("or_harness.world_model." + name, fromlist=["_"])
        path = Path(module.__file__).resolve()
        assert path == (root / "src/or_harness/world_model" / (name + ".py")).resolve(), path
        out[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return out


def conditional_size(request, provider):
    from or_harness.world_model import request_budget as b
    from or_harness.world_model.strategy_prediction import system_prompt_for_request
    without = copy.deepcopy(b.strip_request_diagnostics(request))
    n = 0
    for _, view in b._material_contexts(without):
        n += len((view.pop("conditional_history", {}) or {}).get("profiles") or [])
    if "shared_history" in without:
        b._prune_joint_material(without)
    prompt = system_prompt_for_request(request)
    a = b.measure_request(request, prompt, provider=provider)
    excluded = b.measure_request(without, prompt, provider=provider)
    return {"physical_profile_references": n, "marginal_request_tokens": a["tokens"] - excluded["tokens"],
            "token_basis": a["basis"], "server_usage_verified": False}


def material(args):
    from or_harness.world_model.history_retrieval import build_history_retrieval
    from or_harness.world_model.context import PredictionContext
    from or_harness.world_model.contracts import CandidateRef
    from or_harness.world_model.provider import HttpChatProvider
    from or_harness.world_model import request_budget as b
    from or_harness.world_model.strategy_prediction import system_prompt_for_request
    from or_harness.planning_runtime import PlanningRun, planning_run
    spec = importlib.util.spec_from_file_location("phase05_acceptance", Path(__file__).with_name("verify_wm_material_delivery.py"))
    phase05 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase05)
    read_start = time.perf_counter()
    samples = json.loads(args.samples.read_text())["samples"]
    feedback = json.loads(args.feedback.read_text())
    read_s = time.perf_counter() - read_start
    original_feedback = sha(feedback)
    provider = HttpChatProvider("http://offline.invalid", "offline-verification", "", max_output_tokens=args.max_output_tokens)
    os.environ["OR_HARNESS_INPUT_BUDGET_TOKENS"] = "105000"
    if args.server_context_tokens is not None and b.input_token_budget(provider=provider)["total_context_tokens"] > args.server_context_tokens:
        raise ValueError("input plus output exceeds the verified server context capacity")
    results = []
    for sample in samples:
        clock = time.monotonic()
        run = PlanningRun(clock, clock + 120, clock + 480)
        with planning_run(run):
            start = time.perf_counter()
            raw = copy.deepcopy(sample["request"])
            problem = raw["prediction_context"]["joint_problem"]
            fake = SimpleNamespace(embedding_index=None,
                strategy_predictions=SimpleNamespace(model_identity_label=args.model_identity))
            history = build_history_retrieval(fake, task={"task_id": sample["sample_id"]}, profile=problem["profile"],
                paired_feedback=feedback, cutoff=args.as_of)
            ctx = PredictionContext.from_dict({"context_version": "wm-context/4", "context_id": "offline-context",
                "task_id": sample["sample_id"], "created_at": args.as_of,
                "joint": {**problem, "task_id": sample["sample_id"]}, "history_retrieval": history})
            # Preserve the EXACT frozen local cases/selected feedback. Only
            # global/statistical material comes through the production Context
            # view; both versions receive the same independent window source.
            views = raw.get("candidates") or [{"candidate": raw.get("candidate"), "prediction_context": raw["prediction_context"]}]
            for candidate in views:
                ref = CandidateRef.from_dict({"action_type": "execute_strategy", **candidate["candidate"]})
                projected = ctx.provider_view(g_candidate=ref)
                view = candidate["prediction_context"]
                for block, fields in (("g_candidate_evidence", ("global_history",)),
                        ("cost_evidence", ("global_cost",)),
                        ("implementation_r_evidence", ("global_event_base_rates", "solver_interface_base_rate", "global_prediction_performance"))):
                    target = view.get(block) or raw["prediction_context"].get(block)
                    if target is None and not raw.get("candidates"):
                        # With a published window, the production selectors
                        # also supply global facts when local cases are empty.
                        target = view.setdefault(block, {"cases": []})
                    if isinstance(target, dict):
                        for field in fields:
                            target[field] = copy.deepcopy((projected.get(block) or {}).get(field))
                if projected.get("conditional_history"):
                    view["conditional_history"] = projected["conditional_history"]
            if raw.get("candidates"):
                blocks = [v["prediction_context"].get("conditional_history") for v in views]
                if blocks[0] and all(block == blocks[0] for block in blocks[1:]):
                    # The normal joint builder hoists identical Context fields.
                    raw["prediction_context"]["conditional_history"] = blocks[0]
                    for candidate in views:
                        candidate["prediction_context"].pop("conditional_history", None)
            request, pre_share = phase05.assemble({"request": raw}, provider)
            assembly_s = time.perf_counter() - start
            before_size = conditional_size(request, provider)
            start = time.perf_counter()
            size = b.enforce_full_request_budget(request, system_prompt_for_request(request), provider=provider)
            trimming_s = time.perf_counter() - start
        wire = b.strip_request_diagnostics(request)
        b.resolve_joint_material(wire, wire.get("shared_history") or {})
        candidate_delivery = {}
        for cid in [c["candidate_id"] for c in request.get("candidates") or []] or ["shared"]:
            candidate_delivery[cid] = {}
            for kind in (*b.SIGNAL_BLOCKS, "prediction_execution_pairs", "strategic_knowledge", "conditional_history"):
                d = size["material_delivery"].get(cid + ":" + kind, size["material_delivery"].get("shared:" + kind, {}))
                candidate_delivery[cid][kind] = {key: d.get(key, 0) for key in ("selected_count", "delivered_count")}
                if not size["sendable"]:
                    candidate_delivery[cid][kind]["delivered_count"] = 0
        results.append({"sample_id": sample["sample_id"], "sample_sha256": sha(sample), "pressure": sample.get("pressure"),
            "sendable": size["sendable"], "tokens": size["tokens"], "token_basis": size["token_basis"],
            "response_format": provider.budget_payload(wire, system_prompt_for_request(request)).get("response_format", {}).get("type"),
            "candidate_delivery": candidate_delivery, "profiles_before": before_size,
            "profiles_after": conditional_size(request, provider), "trims": size["n_trim_stages"],
            "pre_sharing_chars": pre_share, "final_chars": len(encoded(wire)),
            "assembly_s": assembly_s, "trimming_s": trimming_s, "performance": run.snapshot()})
        print(sample["sample_id"], size["tokens"], size["n_trim_stages"], flush=True)
    assert sha(feedback) == original_feedback
    args.output.write_text(json.dumps({"scope": "offline fixed pre-trim material replay; no WM generation", "group": args.group,
        "sources": source_modules(args.source_root), "samples_sha256": sha(samples), "feedback_sha256": original_feedback,
        "read_calls": 2, "file_read_s": read_s, "results": results}, ensure_ascii=False, indent=2))


class Meter:
    """Time Python execute/fetch SELECT calls; no claim about engine internals."""
    def __init__(self, connection):
        self.raw, self.n, self.seconds = connection, 0, 0.
    def __getattr__(self, name):
        return getattr(self.raw, name)
    def execute(self, sql, *args):
        start = time.perf_counter()
        cursor = self.raw.execute(sql, *args)
        read = sql.lstrip().upper().startswith("SELECT")
        if read:
            self.n += 1
            self.seconds += time.perf_counter() - start
        owner = self
        class Cursor:
            def __getattr__(self, name):
                return getattr(cursor, name)
            def _fetch(self, name, *a):
                start = time.perf_counter()
                result = getattr(cursor, name)(*a)
                if read:
                    owner.seconds += time.perf_counter() - start
                return result
            def fetchone(self): return self._fetch("fetchone")
            def fetchall(self): return self._fetch("fetchall")
            def fetchmany(self, *a): return self._fetch("fetchmany", *a)
            def __iter__(self): return iter(cursor)
        return Cursor()


def runtime(args):
    from or_harness.api import ORHarness
    from or_harness.world_model.provider import WorldModelProvider
    from or_harness.world_model.contracts import StrategyOutcomePrediction, FAITHFUL_G_CONVENTION
    from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation, _put_evaluation, republish_calibration
    from or_harness.planning_runtime import current_run, PlanningRun, planning_run
    class OfflineProvider(WorldModelProvider):
        def describe(self): return {"name": "offline-scripted", "model": "fixture", "version": "1"}
        def predict(self, request, timeout_s=None):
            self.started = time.perf_counter()
            self.run = current_run().snapshot() if current_run() else {}
            from or_harness.world_model.request_budget import _material_contexts
            self.n_profiles = sum(len((v.get("conditional_history") or {}).get("profiles") or []) for _, v in _material_contexts(request))
            payload = {"benefit": {**FAITHFUL_G_CONVENTION, "value": .7, "baseline": {"kind": "unknown", "note": "offline fixture"}},
                "cost": {"output_tokens": 1000, "remaining_latency_s": 10, "tool_calls": 3, "retries": .2},
                "risk": {"events": [{"event": "implementation_failure", "probability": .1}]}, "capability_gain": {"decision": 0}}
            if request.get("candidates"):
                payload = {"predictions": [{"candidate_id": c["candidate_id"], "candidate_digest": c["candidate_digest"], **copy.deepcopy(payload)} for c in request["candidates"]]}
            return {"payload": payload, "latency_s": 0, "usage": {}}
    data = json.loads(args.samples.read_text())
    source_hash = sha(data)
    with tempfile.TemporaryDirectory(prefix="or-cond-runtime-") as home:
        provider = OfflineProvider()
        h = ORHarness(home=home, world_model=provider, induction_mode="frozen")
        try:
            with h.store.transaction():
                for raw_p, raw_e in zip(data["predictions"], data["evaluations"]):
                    p, e = StrategyOutcomePrediction.from_dict(raw_p), StrategyPredictionEvaluation.from_dict(raw_e)
                    h.strategy_predictions._save(p)
                    _put_evaluation(h.store, e)
                for w in data["window"]:
                    h.store.put_closeout_registry(w["task_id"], w["episode_id"], closed_at=w["closed_at"],
                        terminal_state="completed", evaluation_ids=w["evaluation_ids"], published=True)
            raw_connection = h.store.conn
            meter = Meter(raw_connection)
            h.store._local.conn = meter
            publications = []
            for _ in range(args.repetitions):
                reads, seconds = meter.n, meter.seconds
                start = time.perf_counter()
                clock = time.monotonic()
                run = PlanningRun(clock, clock + 120, clock + 480)
                with planning_run(run):
                    summary = republish_calibration(h)
                publications.append({"s": time.perf_counter() - start, "read_calls": meter.n - reads, "read_s": meter.seconds - seconds,
                    "profiles": len((summary.get("conditional_history") or {}).get("profiles") or []), "performance": run.snapshot()})
            plans = []
            for i in range(args.repetitions):
                reads, seconds = meter.n, meter.seconds
                start = time.perf_counter()
                provider.started = None
                result = h.plan_next({"task_id": "offline-" + str(i), "family": "allocation", "text": "Linear allocation with original constraints."}, "E",
                    candidates=[{"action_type": "execute_strategy", "solver": "highs", "method": {"name": "method" + str(k), "steps": ["model", "verify"]}} for k in range(3)])
                if provider.started is None:
                    raise RuntimeError("offline plan never reached the scripted prediction boundary")
                plans.append({"preprocessing_s": provider.started - start, "total_s": time.perf_counter() - start,
                    "read_calls": meter.n - reads, "read_s": meter.seconds - seconds, "performance": provider.run,
                    "model_calls": result.get("model_calls_made"), "profiles": provider.n_profiles})
            if "conditional_history" in summary and (not publications[-1]["profiles"] or any(not row["profiles"] for row in plans)):
                raise AssertionError("statistics were not generated/delivered in the normal runtime path")
            args.output.write_text(json.dumps({"scope": "isolated synthetic runtime; scripted in-process predictions, no external WM/solver/embedding",
                "group": args.group, "sources": source_modules(args.source_root), "source_sha256": source_hash,
                "publication": publications, "plan_next": plans,
                "n_long_term_executions": h.bank.count(), "n_window_episodes": summary["n_window_episodes"]}, indent=2))
            h.store._local.conn = raw_connection
        finally:
            h.close()
    assert sha(data) == source_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("material", "runtime"))
    p.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--feedback", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--group", default="phase1")
    p.add_argument("--as-of", type=float, default=time.time())
    p.add_argument("--model-identity", default="fixture@1")
    p.add_argument("--server-context-tokens", type=int)
    p.add_argument("--max-output-tokens", type=int, default=12288)
    p.add_argument("--repetitions", type=int, default=20)
    p.add_argument("--response-format", choices=("json_object", "json_schema"), default="json_schema")
    args = p.parse_args()
    sys.path.insert(0, str(args.source_root / "src"))
    os.environ["OR_HARNESS_INPUT_BUDGET_TOKENS"] = "105000"
    os.environ["OR_HARNESS_WM_PREDICTION_MODE"] = "joint"
    os.environ["OR_WM_RESPONSE_FORMAT"] = args.response_format
    if args.command == "material":
        if not args.feedback: p.error("material requires --feedback independent published window")
        material(args)
    else:
        runtime(args)


if __name__ == "__main__":
    main()
