#!/usr/bin/env python3
"""Remote acceptance on a PRIVATE COPY of a frozen home; never call a WM.

Cases JSON: [{"task": {...}, "candidates": [<plan-next candidate>, ...]}, ...].
Probe batch compatibility first, then deterministically sample exactly 20 cases.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from or_harness.api import ORHarness
from or_harness.strategy.embedding_index import (
    LAYER_EXECUTION, OpenAICompatibleEmbeddingBackend, create_embedding_backend,
    cosine, embed_queries, embed_query, validate_vectors,
)
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.history_retrieval import build_query_views, _view_floor
from or_harness.world_model.strategy_prediction import build_joint_strategy_outcome_request


def vector_difference(left, right):
    return {"max_abs_delta": max(abs(a - b) for a, b in zip(left, right)),
            "cosine": cosine(left, right), "exact": left == right}


def clean(value):
    # Compare retrieval content, not collection time or its incidental digest.
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()
                if k not in ("generated_at", "cutoff", "recall_digest")}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return value


def sent_material(request):
    keys = ("g_candidate_evidence", "cost_evidence", "implementation_r_evidence",
            "retrieval_evidence", "history_retrieval")
    contexts = [request["prediction_context"]] + [c["prediction_context"] for c in request["candidates"]]
    return clean({"shared_history": request.get("shared_history"),
                  "contexts": [{k: context[k] for k in keys if k in context} for context in contexts]})


def threshold_diagnostics(views, singles, batches, index, floors, epsilon, top_k):
    near, crossings, order_changes, cut_changes = [], [], [], []
    for view in views:
        floor = _view_floor(view["name"], floors)
        if floor is None:
            continue
        auxiliary = view["kind"] == "problem" and any(row.get("task_vector") for row in index)
        rows = [row for row in index if row.get("task_vector")] if auxiliary else index
        def scores(vectors):
            return {str(row["id"]): cosine(vectors[view["text"]],
                row["task_vector"] if auxiliary else row.get("vector") or []) for row in rows}
        left, right = scores(singles), scores(batches)
        a = sorted(left, key=lambda key: (-left[key], key))
        b = sorted(right, key=lambda key: (-right[key], key))
        ar, br = {key: i + 1 for i, key in enumerate(a)}, {key: i + 1 for i, key in enumerate(b)}
        for key in a:
            entry = {"view": view["name"], "execution_id": key, "threshold": floor,
                "single_score": left[key], "batch_score": right[key],
                "single_rank": ar[key], "batch_rank": br[key],
                "channel": "task_text_vector" if auxiliary else "full_document"}
            if min(abs(left[key] - floor), abs(right[key] - floor)) <= epsilon:
                near.append(entry)
                if ar[key] != br[key]:
                    order_changes.append(entry)
            if (left[key] >= floor) != (right[key] >= floor):
                crossings.append(entry)
            if not auxiliary and (ar[key] <= top_k) != (br[key] <= top_k):
                cut_changes.append(entry)
    return {"near_threshold": near, "near_threshold_rank_changes": order_changes,
            "threshold_crossings": crossings, "raw_top_k_changes": cut_changes}


def verify(args):
    backend = create_embedding_backend()
    if not isinstance(backend, OpenAICompatibleEmbeddingBackend):
        raise ValueError("configure the real OR_EMBEDDING_BASE_URL/MODEL/API_KEY; local hashing is not remote acceptance")
    report = {"status": "running", "backend": backend.describe(), "seed": args.seed,
              "near_threshold_epsilon": args.near_threshold, "cases": []}
    # Compatibility before copying/loading the snapshot or starting the 20 cases.
    probe = ["OR-Harness batch probe: scarce factory capacity.",
             "OR-Harness batch probe: temporal route constraints."]
    deadline = time.monotonic() + args.case_budget
    singles = [embed_query(backend, text, deadline=deadline) for text in probe]
    batches = backend.embed_documents(probe, deadline=deadline)
    report["compatibility_probe"] = [vector_difference(a, b) for a, b in zip(singles, batches)]
    if any(row["max_abs_delta"] > args.vector_tolerance for row in report["compatibility_probe"]):
        report["status"] = "compatibility_probe_failed"
        return report
    cases_bytes = Path(args.cases).read_bytes()
    cases = json.loads(cases_bytes)
    if not isinstance(cases, list) or len(cases) < 20:
        raise ValueError("cases must contain at least 20 task/candidates objects")
    chosen = random.Random(args.seed).sample(list(enumerate(cases)), 20)
    report["cases_sha256"] = hashlib.sha256(cases_bytes).hexdigest()
    source = Path(args.snapshot_home).resolve()
    if not (source / "or_harness.db").is_file():
        raise ValueError("snapshot-home must be a frozen harness home containing or_harness.db")
    with tempfile.TemporaryDirectory(prefix="or-embedding-acceptance-") as scratch:
        destination = Path(scratch) / "home"
        shutil.copytree(source, destination)
        provider = None
        if args.world_model:
            from or_harness.world_model.provider import HttpChatProvider
            base_url, model = args.world_model.rsplit("::", 1)
            provider = HttpChatProvider(base_url, model, os.environ.get("OR_WM_API_KEY") or "unused-readonly-acceptance")
        harness = ORHarness(destination, embedding=backend, world_model=provider)
        try:
            report["wm_model_identity"] = harness.strategy_predictions.model_identity_label
            report["wm_calls"] = 0
            index_status = harness.embedding_index.status(LAYER_EXECUTION)
            if not index_status.get("usable"):
                raise ValueError(f"snapshot execution index is unusable: {index_status.get('reason')}")
            report["index"] = index_status
            index = harness.embedding_index.items(LAYER_EXECUTION)
            for case_index, case in chosen:
                task, candidates = case["task"], case["candidates"]
                specs, rejections = harness._candidate_specs(task, case.get("episode_id"), candidates, 3)
                if rejections or not specs:
                    raise ValueError(f"case {case_index} candidate normalization refused: {rejections}")
                refs = [CandidateRef.from_action_spec(spec) for spec in specs]
                root = harness.snapshot(task, case.get("episode_id"), persist=False)
                runs = {}
                # Alternate order to reduce systematic warm-cache advantage.
                for mode in (("single", "batch") if case_index % 2 == 0 else ("batch", "single")):
                    captured, encoding_s, request_count = {}, 0.0, 0
                    def encode(encoder, texts, **kwargs):
                        nonlocal encoding_s, request_count
                        started = time.monotonic()
                        if mode == "single":
                            unique = list(dict.fromkeys(t for t in texts if (t or "").strip()))
                            vectors = [embed_query(encoder, t, deadline=kwargs.get("deadline")) for t in unique]
                            validate_vectors(vectors, len(unique), dimension=kwargs.get("expected_dimension", 0))
                            result = dict(zip(unique, vectors))
                            request_count += len(unique)
                        else:
                            result = embed_queries(encoder, texts, **kwargs)
                            request_count += int(bool(result))
                        encoding_s += time.monotonic() - started
                        captured.update(result)
                        return result
                    started = time.monotonic()
                    with patch("or_harness.strategy.embedding_index.embed_queries", side_effect=encode):
                        context = harness.build_prediction_context(task, case.get("episode_id"), snapshot=root,
                            historical=False, persist=False, candidates=specs,
                            deadline=time.monotonic() + args.case_budget)
                    request = build_joint_strategy_outcome_request(context, refs, provider=harness.world_model, harness=harness)
                    runs[mode] = {"context": context, "vectors": captured, "encoding_s": encoding_s,
                                  "preprocessing_s": time.monotonic() - started,
                                  "request_count": request_count, "material": sent_material(request)}
                a, b = runs["single"], runs["batch"]
                if set(a["vectors"]) != set(b["vectors"]):
                    raise ValueError(f"case {case_index} query identities differ")
                differences = [vector_difference(a["vectors"][text], b["vectors"][text]) for text in a["vectors"]]
                history_a, history_b = a["context"].history_retrieval, b["context"].history_retrieval
                row = {"case_index": case_index, "task_id": task.get("task_id"),
                    "query_count": len(differences), "vectors": differences,
                    "history_exact": clean(history_a) == clean(history_b),
                    "normal_recall_exact": clean(a["context"].retrieval.to_dict()) == clean(b["context"].retrieval.to_dict()),
                    "sent_gcr_material_exact": a["material"] == b["material"],
                    "single_pool_order": [r["execution_id"] for r in history_a["pool"]],
                    "batch_pool_order": [r["execution_id"] for r in history_b["pool"]],
                    "timing": {mode: {k: runs[mode][k] for k in ("encoding_s", "preprocessing_s", "request_count")}
                               for mode in runs},
                    **threshold_diagnostics(build_query_views(task, harness.profile(task), refs), a["vectors"], b["vectors"],
                        index, history_a["config"]["similarity_thresholds"], args.near_threshold,
                        history_a["config"]["pool_size"])}
                if not row["sent_gcr_material_exact"]:
                    row["changed_material"] = {"single": a["material"], "batch": b["material"]}
                report["cases"].append(row)
        finally:
            harness.close()
    cases = report["cases"]
    report["summary"] = {
        "n_cases": len(cases),
        "n_pool_order_changes": sum(c["single_pool_order"] != c["batch_pool_order"] for c in cases),
        "n_history_changes": sum(not c["history_exact"] for c in cases),
        "n_normal_recall_changes": sum(not c["normal_recall_exact"] for c in cases),
        "n_sent_material_changes": sum(not c["sent_gcr_material_exact"] for c in cases),
        "n_threshold_crossings": sum(len(c["threshold_crossings"]) for c in cases),
        "n_near_threshold_rows": sum(len(c["near_threshold"]) for c in cases),
        "n_near_threshold_rank_changes": sum(len(c["near_threshold_rank_changes"]) for c in cases),
        "max_vector_abs_delta": max(v["max_abs_delta"] for c in cases for v in c["vectors"]),
        "median_encoding_s": {mode: statistics.median(c["timing"][mode]["encoding_s"] for c in cases)
                              for mode in ("single", "batch")},
        "median_preprocessing_s": {mode: statistics.median(c["timing"][mode]["preprocessing_s"] for c in cases)
                                   for mode in ("single", "batch")},
        "requests": {mode: sum(c["timing"][mode]["request_count"] for c in cases) for mode in ("single", "batch")},
    }
    report["status"] = "review_differences" if (any(not c[k] for c in cases for k in
        ("history_exact", "normal_recall_exact", "sent_gcr_material_exact"))
        or report["summary"]["max_vector_abs_delta"] > args.vector_tolerance) else "passed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-home", required=True, help="frozen, consistent snapshot; copied before opening")
    parser.add_argument("--cases", required=True, help="at least 20 task/candidates objects")
    parser.add_argument("--output", required=True)
    parser.add_argument("--world-model", help="same URL::MODEL as deployment; identity/request construction only, never invoked")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--case-budget", type=float, default=120)
    parser.add_argument("--near-threshold", type=float, default=1e-4)
    parser.add_argument("--vector-tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    try:
        report = verify(args)
    except Exception as exc:
        report = {"status": "failed", "error_type": type(exc).__name__, "detail": str(exc)}
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "summary": report.get("summary"), "output": args.output}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
