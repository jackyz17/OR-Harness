#!/usr/bin/env python3
"""Offline subprocess microbenchmarks; no model, embedding service or solve.

prepare writes synthetic fixtures to a NEW directory. run only reads fixtures
(snapshot/plan copy the bank). Run this same script against each source root.
"""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import shutil
import sys
import tempfile
import time
from unittest.mock import patch


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), default=str).encode()).hexdigest()


def fixture_request():
    cases = [{"execution_id": "ex" + str(i), "evaluation_id": "ev" + str(i),
        "relevance": "similar_execution", "work": {"steps": ["work " + "x" * 5700]},
        "events": {"implementation_failure": {"label": i % 2}}} for i in range(10)]
    context = {
        "implementation_r_evidence": {"cases": cases, "selection": {"n_pool": 60, "n_condition_relevant": 10}},
        "cost_evidence": {"cases": [{**c, "grade": "strict"} for c in cases], "reference_coverage": {"strict": {"n_cases_available": 10}}},
        "g_candidate_evidence": {"cases": cases, "selection": {"n_pool": 60, "n_condition_relevant": 10}},
        "prediction_execution_pairs": {"n_pairs_available": 12, "pairs": [
            {"evaluation_id": "p" + str(i), "note": "pair " * 1400} for i in range(12)]},
        "retrieval_evidence": {"n_hits": 12, "channels_run": ["semantic"], "hits": [
            {"identity": "strategic_knowledge:k" + str(i), "evidence_id": "k" + str(i),
             "content": {"body": "rule " * 1200}} for i in range(12)]},
        "hplus_feedback": {"settled_examples": [{"evaluation_id": "h" + str(i), "note": "feedback " * 700} for i in range(4)]},
        "harness_capability": {"notes": [{"id": "note" + str(i), "body": "background " * 500} for i in range(40)]}}
    return {"prediction_protocol": "wm-so-joint/1", "prediction_context": {"joint_problem": {"text": "Allocate capacity and verify."}},
        "candidates": [{"candidate_id": "candidate_" + str(i), "candidate_digest": "digest" + str(i),
                        "candidate": {"solver": str(i), "method": {"steps": ["real work"]}},
                        "prediction_context": context} for i in range(3)]}


def prepare(directory):
    from or_harness.api import ORHarness
    from or_harness.core.schema import ExecutionRecord, ProblemProfile
    from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend, LAYER_EXECUTION, document_digest
    from or_harness.world_model.request_budget import deduplicate_joint_material
    directory.mkdir(parents=True, exist_ok=False)
    randomizer = random.Random(7331)
    index = directory / "index"
    index.mkdir()
    with (index / (LAYER_EXECUTION + ".embedding.json")).open("w") as output:
        output.write('{"schema_version":"1.0","model_id":"benchmark-vectors","dimension":768,"items":[')
        for i in range(1250):
            if i:
                output.write(",")
            row = {"id": "ex" + str(i), "doc_digest": "digest" + str(i),
                "vector": [randomizer.uniform(-1, 1) for _ in range(768)],
                "task_vector": [randomizer.uniform(-1, 1) for _ in range(768)]}
            json.dump(row, output, separators=(",", ":"))
        output.write("]}")
    raw = fixture_request()
    deduplicate_joint_material(raw)
    (directory / "request.json").write_text(json.dumps(raw))
    harness = ORHarness(directory / "bank", embedding=LocalHashEmbeddingBackend(dimension=32))
    documents = []
    try:
        for i in range(600):
            task_id = "history" + str(i)
            text = "Allocate limited factory capacity among demand sites, task " + str(i)
            profile = ProblemProfile(problem_id=task_id, family="allocation")
            record = ExecutionRecord(execution_id="ex" + str(i), task_id=task_id,
                strategy_id="method" + str(i % 3), profile_snapshot=profile,
                quality={"status": "optimal", "feasible": True}, solver={"name": "python"},
                execution_features={"method_planned": {"name": "allocate", "steps": ["model capacity", "check constraints"]},
                    "fixture_diagnostics": [{"stage": j, "note": "observed detail " * 16, "values": list(range(8))} for j in range(32)]})
            harness.store.put_task_text(task_id, text, document_digest(text))
            harness.bank.append(record)
            documents.append((record.execution_id, text))
        harness.embedding_index.rebuild(LAYER_EXECUTION, documents)
    finally:
        harness.close()
    (directory / "manifest.json").write_text(json.dumps({"synthetic": True, "records": 600,
        "index_bytes": (index / (LAYER_EXECUTION + ".embedding.json")).stat().st_size}, indent=2))


def benchmark(kind, directory):
    counts = {"index_full_parses": 0, "full_request_measurements": 0,
              "full_request_serializations": 0, "token_estimates": 0,
              "execution_full_decodes": 0}
    from or_harness.world_model import request_budget as budget
    from or_harness.core.storage import Store
    original_locked = Store.locked
    @contextmanager
    def locked(store, *args, **kwargs):
        outer = not getattr(store._local, "lock_depth", 0)
        waiting = time.perf_counter()
        with original_locked(store, *args, **kwargs):
            acquired = time.perf_counter()
            try:
                yield
            finally:
                if outer:
                    result["store_lock_wait_s"] = result.get("store_lock_wait_s", 0) + acquired - waiting
                    result["store_lock_hold_s"] = result.get("store_lock_hold_s", 0) + time.perf_counter() - acquired
    original_loads, original_dumps = json.loads, json.dumps
    original_measure, original_estimate = budget.measure_request, budget.estimate_tokens
    def loads(*args, **kwargs):
        value = original_loads(*args, **kwargs)
        if isinstance(value, dict) and "items" in value and "model_id" in value:
            counts["index_full_parses"] += 1
        return value
    def dumps(value, *args, **kwargs):
        if isinstance(value, dict) and ("prediction_protocol" in value or "messages" in value):
            counts["full_request_serializations"] += 1
        return original_dumps(value, *args, **kwargs)
    def measure(*args, **kwargs):
        counts["full_request_measurements"] += 1
        return original_measure(*args, **kwargs)
    def estimate(*args, **kwargs):
        counts["token_estimates"] += 1
        return original_estimate(*args, **kwargs)
    try:
        from or_harness.planning_runtime import PlanningRun, planning_run
        now = time.monotonic()
        runtime = PlanningRun(now, now + 120, now + 480)
        scope = planning_run(runtime)
    except ImportError:
        runtime, scope = None, nullcontext()
    result, harness, temporary = {}, None, None
    if kind == "budget":
        raw = original_loads((directory / "request.json").read_text())
    elif kind in ("snapshot", "plan"):
        from or_harness.api import ORHarness
        from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
        from or_harness.strategy.experience_bank import ExperienceBank
        from or_harness.world_model.provider import WorldModelProvider
        temporary = tempfile.TemporaryDirectory()
        copied = Path(temporary.name) / "bank"
        shutil.copytree(directory / "bank", copied)
        class OfflineProvider(WorldModelProvider):
            def predict(self, request, **kwargs):
                result["preprocessing_s"] = time.perf_counter() - started
                self.request = request
                return {"payload": {"predictions": [{"candidate_id": row["candidate_id"],
                    "candidate_digest": row["candidate_digest"], "benefit": {
                        **{k: row["benefit_convention"][k] for k in ("kind", "metric", "unit")},
                        "value": .8, "baseline": {"kind": "unknown"}},
                    "cost": {"output_tokens": 100, "remaining_latency_s": 5, "tool_calls": 3, "retries": .4},
                    "risk": {"events": [{"event": "implementation_failure", "probability": .2}]},
                    "capability_gain": {"decision": 0}} for row in request["candidates"]]},
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50}, "latency_s": .001}
        provider = OfflineProvider()
        harness = ORHarness(copied, embedding=LocalHashEmbeddingBackend(dimension=32), world_model=provider)
        original_decode = ExperienceBank._decode
        def decode(bank, row):
            cache = getattr(bank, "_read_cache", None)
            if cache is None or cache.get() is None or row["payload"] not in cache.get():
                counts["execution_full_decodes"] += 1
            return original_decode(bank, row)
    if kind == "index":
        from or_harness.strategy.embedding_index import EmbeddingIndex, LAYER_EXECUTION
        from types import SimpleNamespace
        index = EmbeddingIndex(directory / "index", SimpleNamespace(model_id="benchmark-vectors", dimension=768))
    else:
        index = None
    started = time.perf_counter()
    try:
        with scope, patch.object(json, "loads", loads), patch.object(json, "dumps", dumps), patch.object(
                budget, "measure_request", measure), patch.object(budget, "estimate_tokens", estimate), patch.object(Store, "locked", locked):
            if kind == "index":
                with index.read_scope() if hasattr(index, "read_scope") else nullcontext():
                    result["status"] = index.status(LAYER_EXECUTION)
                    hashes = []
                    for _ in range(4):
                        rows = index.items(LAYER_EXECUTION)
                        hashes.append(digest([(r["id"], sum(r["vector"]), sum(r["task_vector"])) for r in rows]))
                        del rows
                    result["result_hashes"] = hashes
            elif kind == "budget":
                os.environ["OR_HARNESS_INPUT_BUDGET_TOKENS"] = "100000"
                size = budget.enforce_full_request_budget(raw, "same system prompt")
                result.update(tokens=size["tokens"], trim_iterations=size["n_trim_stages"],
                    sendable=size["sendable"], wire_sha256=digest(budget.strip_request_diagnostics(raw)),
                    delivery_sha256=digest(size["material_delivery"]), trim_sha256=digest(size["trimming"]))
            else:
                with patch.object(ExperienceBank, "_decode", decode):
                    task = {"task_id": "query", "family": "allocation", "text": "Allocate limited factory capacity among demand sites."}
                    if kind == "snapshot":
                        snap = harness.snapshot(task, persist=False).to_dict()
                        for key in ("snapshot_id", "created_at"):
                            snap.pop(key, None)
                        result["semantic_sha256"] = digest(snap)
                    else:
                        plan = harness.plan_next(task, "benchmark", candidates=[{
                            "solver": "python", "method": {"name": "allocate", "steps": ["model capacity", "check constraints"]}}])
                        result.update(status=plan["status"], wm_calls=plan["model_calls_made"],
                            candidate_count=len(plan["candidates"]), failure=plan.get("failure"))
        result["elapsed_s"] = time.perf_counter() - started
        result["counts"] = counts
        if runtime:
            result["performance"] = runtime.snapshot()
        result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        return result
    finally:
        if harness:
            harness.close()
        if temporary:
            temporary.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--workload", choices=("index", "budget", "snapshot", "plan"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root / "src"))
    os.environ["OR_EMBEDDING_BACKEND"] = "none"
    os.environ["OR_HARNESS_WM_PREDICTION_MODE"] = "joint"
    os.environ["OR_HARNESS_WM_INDEPENDENT_FALLBACK"] = "0"
    if args.command == "prepare":
        prepare(args.directory)
        return
    if args.workload is None:
        parser.error("run requires --workload")
    result = benchmark(args.workload, args.directory)
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
