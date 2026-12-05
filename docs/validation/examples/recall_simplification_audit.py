"""Compare real recall outputs and WM material on two copies of one safe bank.

No network, solver or production bank is used. The baseline must be an
export of the requested Git commit. Outputs are program returns, not mock
JSON examples. Run from the repository with PYTHONPATH=src.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
TASK = {"task_id": "query", "family": "routing", "text": "Integer route allocation with shared capacity and demand bounds."}
CUTOFF = 1700001000.


def seed(home):
    from or_harness.api import ORHarness
    from or_harness.core.schema import CostVector, ExecutionRecord, ProblemProfile, StrategicEntry
    from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
    h = ORHarness(home, embedding=LocalHashEmbeddingBackend())
    try:
        for n in range(10):
            task = {**TASK, "task_id": "past-" + str(n % 7),
                    "text": TASK["text"] + " Public constraints: each route receives a nonnegative integer amount. " * 8}
            record = ExecutionRecord(execution_id="ex_fixture_" + str(n), task_id=task["task_id"], strategy_id="S" + str(n),
                profile_snapshot=h.profile(task), solver={"name": "python", "config": {"seed": n}},
                method_planned={"name": "direct", "steps": ["Derive valid capacity bounds.", "Solve the reduced integer model."]},
                method_actual={"name": "direct", "steps": ["Derive valid capacity bounds.", "Solve the reduced integer model."]},
                quality={"status": "optimal", "feasible": True, "objective": n + 1, "gap": 0},
                cost=CostVector(tool_calls=2, latency_s=3, measured={"tool_calls", "latency_s"}),
                task_text_digest=h.capture_task_text(task), created_at=1700000000. + n,
                execution_features={"solution_variables": {"x_" + str(i): i for i in range(120)},
                                    "task_check": {"state": "passed", "scope": {"basis": ["synthetic public feasibility"]}}})
            h.record(record)
        for n in range(8):
            entry = StrategicEntry(entry_id="", strategy_id="S" + str(n), pattern={"predicates": {"family": "routing"}},
                created_at=1700000000. + n, support_n=2,
                claim={"kind": "mechanism", "text": "Preserve integer feasibility and the stated objective. " * 5,
                    "conditions": {"note": "Shared capacity and fixed route demand apply."},
                    "method": {"name": "capacity bound", "steps": ["Derive valid capacity bounds.", "Solve the reduced integer model."]}})
            h.sbank.add(entry)
        h.index_sync.sync_entries()
        h.store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        h.close()


def observe(home, online):
    import time
    time.time = lambda: CUTOFF
    from or_harness.api import ORHarness
    from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
    from or_harness.world_model.contracts import CandidateRef
    from or_harness.world_model.strategy_prediction import build_joint_strategy_outcome_request
    h = ORHarness(home, embedding=LocalHashEmbeddingBackend())
    try:
        recall = h.recall(TASK, top=99, **({"solving": True} if online else {}))
        candidates = [CandidateRef(action_type="execute_strategy", task_id="query", episode_id="E", solver="python",
            strategy_id="direct", method={"name": "direct", "steps": ["Derive valid capacity bounds.", "Solve the reduced integer model."]})]
        context = h.build_prediction_context(TASK, "E", candidates=candidates, top=8, vector_top_k=9, persist=False)
        request = build_joint_strategy_outcome_request(context, candidates, harness=h)
        # Context/snapshot IDs are deliberately fresh. Compare the actual
        # research material and request budget fields, not those new IDs.
        wm = {"history_retrieval": context.history_retrieval,
              "retrieval": context.retrieval.to_dict(),
              "strategy_calibration": context.strategy_calibration,
              "paired_feedback": context.paired_feedback,
              "hplus_feedback": context.hplus_feedback,
              "request_material": {k: v for k, v in request["prediction_context"].items()
                  if k not in ("context_id", "snapshot_id", "snapshot", "conditions")},
              "request_budget": request.get("request_size")}
        return {"recall": recall, "wm": wm}
    finally:
        h.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--observe", type=Path)
    p.add_argument("--online", action="store_true")
    args = p.parse_args()
    if args.observe:
        print(json.dumps(observe(str(args.observe), args.online), ensure_ascii=False))
        return
    if not args.baseline_root or not args.output:
        p.error("--baseline-root and --output are required")
    with tempfile.TemporaryDirectory(prefix="or-recall-audit-") as tmp:
        root = Path(tmp)
        seed(str(root / "source"))
        values = []
        for label, package, online in (("before", args.baseline_root, False), ("after", ROOT, True)):
            bank = root / label
            shutil.copytree(root / "source", bank)
            env = {**os.environ, "PYTHONPATH": str(package / "src"), "OR_EMBEDDING_BACKEND": "none",
                   "OR_HARNESS_GCR_EVIDENCE_CHARS": "100000",
                   "OR_HARNESS_WM_PREDICTION_MODE": "joint"}
            command = [sys.executable, str(Path(__file__).resolve()), "--observe", str(bank)]
            if online:
                command.append("--online")
            values.append(json.loads(subprocess.check_output(command, env=env, text=True, cwd=root)))
        before, after = values
        def counts(value, online):
            r = value["recall"]
            return ({"unique_rules": len(r["strategic_knowledge"]), "executions": len(r["execution_evidence"]),
                     "statistics": len(r["conditional_statistics"])} if online else {
                "structural_rules": sum(row["evidence"] == "strategic_entry" for row in r["recommendations"]),
                "semantic_rules": len(r["vector_recall"]["strategic_knowledge"]),
                "executions": len(r["vector_recall"]["execution_evidence"]),
                "statistics": sum(row["evidence"] == "conditional_stats" for row in r["recommendations"])})
        import copy
        compared = [copy.deepcopy(v["wm"]) for v in values]
        for value in compared:
            value["request_material"]["sources"].pop("snapshot", None)
        output = {"source": "synthetic fixture, actual program returns", "baseline": "1f7eb574c9638dc040481b99bc0bea1763e335b0",
            "before": before["recall"], "after": after["recall"],
            "counts": {"before": counts(before, False), "after": counts(after, True)},
            "characters": {name: len(json.dumps(v["recall"], ensure_ascii=False, separators=(",", ":")))
                           for name, v in zip(("before", "after"), values)},
            "wm_identity_normalization": ["request_material.sources.snapshot (fresh snapshot ID)"],
            "wm_material_equal": compared[0] == compared[1],
            "wm_material_before": before["wm"], "wm_material_after": after["wm"]}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({k: output[k] for k in ("counts", "characters", "wm_material_equal")}))


if __name__ == "__main__":
    main()
