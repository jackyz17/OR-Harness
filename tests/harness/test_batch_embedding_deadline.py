"""Batch equivalence, malformed responses, real HTTP deadlines and workers."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from helpers import HarnessTestCase
from test_build73_joint import JointProvider
from or_harness.api import ORHarness
from or_harness.core.schema import ExecutionRecord, ProblemProfile
from or_harness.deadline import PlanningDeadlineExceeded
from or_harness.strategy.embedding_index import (
    EmbeddingBatchError, LAYER_EXECUTION, LAYER_STRATEGIC,
    LocalHashEmbeddingBackend, OpenAICompatibleEmbeddingBackend,
    document_digest, document_execution, embed_queries,
)
from or_harness.strategy.vector_recall import recall_vectors
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.history_retrieval import build_history_retrieval, build_query_views
from or_harness.world_model.planner import PlanLimits


CANDIDATES = [{"strategy_id": "m" + str(i), "solver": "python",
               "name": name, "steps": [name, "verify capacities"]}
              for i, name in enumerate(("linear allocation", "integer assignment", "enumerate routes"))]


class CountingBackend(LocalHashEmbeddingBackend):
    def __init__(self):
        super().__init__()
        self.batches = []
        self.queries = []

    def embed_documents(self, texts):
        self.batches.append(list(texts))
        return super().embed_documents(texts)

    def embed_query(self, text):
        self.queries.append(text)
        return super().embed_query(text)


def seed(harness, count=25):
    documents, auxiliary = [], []
    # Fixture facts, not solver runs: no G/C/R/U/induction is exercised here.
    for i in range(count):
        task_id = "history-" + str(i)
        text = f"Allocate {i + 1} units among factories with limited capacity and delivery routes."
        record = ExecutionRecord(execution_id="ex-" + str(i), task_id=task_id,
            strategy_id="m" + str(i % 3), profile_snapshot=ProblemProfile(
                problem_id=task_id, family="allocation"),
            quality={"status": "optimal", "feasible": True}, solver={"name": "python"},
            task_text_digest=document_digest(text),
            execution_features={"method_planned": CANDIDATES[i % 3]})
        harness.store.put_task_text(task_id, text, record.task_text_digest)
        harness.bank.append(record)
        documents.append((record.execution_id, document_execution(record, text)))
        auxiliary.append((record.execution_id, text))
    harness.embedding_index.rebuild(LAYER_EXECUTION, documents, aux_documents=auxiliary)
    harness.embedding_index.rebuild(LAYER_STRATEGIC, [])


def task(number=0):
    return {"task_id": "query-" + str(number), "family": "allocation",
            "text": f"Allocate  {number + 1} units\n among factories with limited capacity and delivery routes."}


class TestBatchRetrieval(HarnessTestCase):
    def setUp(self):
        super().setUp()
        self.backend = CountingBackend()
        self.h = ORHarness(self.home, embedding=self.backend, world_model=JointProvider())
        self.addCleanup(self.h.close)
        seed(self.h)
        self.backend.batches.clear()
        self.backend.queries.clear()
        specs, _ = self.h._candidate_specs(task(), "episode", CANDIDATES, 3)
        self.refs = [CandidateRef.from_action_spec(spec) for spec in specs]

    def test_twenty_tasks_preserve_vectors_complete_pool_and_all_ordering(self):
        for number in range(20):
            current = task(number)
            profile = self.h.profile(current)
            views = build_query_views(current, profile, self.refs)
            single = {v["text"]: self.backend.embed_query(v["text"]) for v in views}
            batch = embed_queries(self.backend, [v["text"] for v in views])
            self.assertEqual(single, batch)
            for auxiliary in (True, False):
                # Both current task-vector and legacy full-document paths.
                index_items = self.h.embedding_index.items
                def items(layer):
                    rows = index_items(layer)
                    return rows if auxiliary else [{k: v for k, v in row.items() if k != "task_vector"} for row in rows]
                with patch.object(self.h.embedding_index, "items", side_effect=items):
                    old = build_history_retrieval(self.h, task=current, profile=profile,
                        candidates=self.refs, query_vectors=single)
                    new = build_history_retrieval(self.h, task=current, profile=profile,
                        candidates=self.refs, query_vectors=batch)
                old.pop("generated_at")
                new.pop("generated_at")
                self.assertEqual(old, new)
                self.assertTrue(new["pool"], "equivalence must not compare two empty pools")

    def test_plan_batches_normal_recall_and_every_history_view_once(self):
        current = task()
        result = self.h.plan_next(current, "episode", candidates=CANDIDATES)
        self.assertEqual(len(self.backend.batches), 1)
        self.assertEqual(self.backend.queries, [])
        expected = [current["text"]] + [v["text"] for v in build_query_views(
            current, self.h.profile(current), self.refs)]
        self.assertEqual(self.backend.batches[0], list(dict.fromkeys(expected)))
        self.assertEqual(result["model_calls_made"], 1)
        self.assertEqual(len(self.h.world_model.requests), 1)
        self.assertEqual(len(self.h.world_model.requests[0]["candidates"]), 3)

    def test_precomputed_vector_does_not_encode_again(self):
        vector = self.backend._embed(task()["text"])
        expected = recall_vectors(self.h, task()["text"])
        self.backend.queries.clear()
        actual = recall_vectors(self.h, task()["text"], query_vector=vector)
        self.assertEqual(expected, actual)
        self.assertEqual(self.backend.queries, [])

    def test_batch_fault_aborts_without_retry_partial_history_or_wm(self):
        for fault in (OSError("batch rejected"), [[1.0]], [[1.0]] * 6, [[float("nan")]] * 6):
            with self.subTest(fault=repr(fault)):
                number = len(self.h.actions.query())
                with patch.object(self.backend, "embed_documents", side_effect=fault if isinstance(fault, Exception) else None,
                                  return_value=fault) as encode:
                    result = self.h.plan_next(task(number), "fault", candidates=CANDIDATES)
                self.assertEqual(result["failure"]["kind"], "embedding_batch_failed")
                self.assertFalse(result["authorization"]["allowed"])
                self.assertEqual(result["model_calls_made"], 0)
                self.assertEqual(encode.call_count, 1)
                self.assertEqual(self.h.world_model.requests, [])
                self.assertEqual(self.h.actions.get(result["decision_action_id"]).status, "failed")

    def test_request_construction_overrun_releases_context_and_skips_wm(self):
        from or_harness.world_model import strategy_prediction as service
        original = service.build_joint_strategy_outcome_request
        def slow(*args, **kwargs):
            result = original(*args, **kwargs)
            time.sleep(.18)
            return result
        with patch.object(service, "build_joint_strategy_outcome_request", side_effect=slow):
            result = self.h.plan_next(task(), "slow-build", candidates=CANDIDATES,
                limits={"time_budget_s": .45, "wm_reserve_s": .30})
        self.assertEqual(result["failure"]["kind"], "preprocessing_overrun")
        self.assertEqual(self.h.world_model.requests, [])
        self.assertEqual(self.h.store.conn.execute("SELECT COUNT(*) FROM runtime_inputs").fetchone()[0], 0)
        self.assertFalse(any(a.status == "running" for a in self.h.actions.query()))

    def test_independent_request_construction_has_the_same_reserve_guard(self):
        from or_harness.world_model import strategy_prediction as service
        original = service.build_strategy_outcome_request
        def slow(*args, **kwargs):
            result = original(*args, **kwargs)
            time.sleep(.18)
            return result
        with patch.dict(os.environ, {"OR_HARNESS_WM_PREDICTION_MODE": "independent"}), patch.object(
                service, "build_strategy_outcome_request", side_effect=slow):
            result = self.h.plan_next(task(), "slow-independent", candidates=CANDIDATES,
                limits={"time_budget_s": .45, "wm_reserve_s": .30})
        self.assertEqual(result["failure"]["kind"], "preprocessing_overrun")
        self.assertEqual(self.h.world_model.requests, [])
        self.assertEqual(self.h.store.conn.execute("SELECT COUNT(*) FROM runtime_inputs").fetchone()[0], 0)

    def test_deadline_interrupts_index_scan_before_resolving_later_rows(self):
        index_items = self.h.embedding_index.items
        def delayed(layer):
            for row in index_items(layer):
                time.sleep(.01)
                yield row
        with patch.object(self.h.embedding_index, "items", side_effect=delayed):
            with self.assertRaises(PlanningDeadlineExceeded):
                recall_vectors(self.h, task()["text"], query_vector=self.backend._embed("allocate"),
                               deadline=time.monotonic() + .035)

    def test_overrun_while_saving_pending_predictions_rolls_back_batch(self):
        original = self.h.strategy_predictions._save_with_conditions
        monotonic = time.monotonic
        elapsed = 0
        delayed = False
        def save(*args, **kwargs):
            nonlocal delayed, elapsed
            result = original(*args, **kwargs)
            if not delayed:
                delayed = True
                elapsed += 100
            return result
        with patch.object(time, "monotonic", side_effect=lambda: monotonic() + elapsed), patch.object(
                self.h.strategy_predictions, "_save_with_conditions", side_effect=save):
            result = self.h.plan_next(task(), "late-pending", candidates=CANDIDATES,
                limits={"time_budget_s": 10, "wm_reserve_s": 1})
        self.assertTrue(delayed)
        self.assertEqual(result["failure"]["kind"], "preprocessing_overrun")
        self.assertEqual(result["model_calls_made"], 0)
        self.assertEqual(self.h.world_model.requests, [])
        # The absolute SQL deadline now aborts the atomic pending batch,
        # before it can commit incomplete in-flight prediction receipts.
        self.assertFalse(result["authorization"]["allowed"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.h.strategy_predictions.query(task_id=task()["task_id"]), [])
        self.assertFalse(any(a.status == "running" for a in self.h.actions.query()))
        self.assertEqual(self.h.store.conn.execute("SELECT COUNT(*) FROM runtime_inputs").fetchone()[0], 0)

    def test_reserve_defaults_legacy_override_and_validation(self):
        self.assertEqual((PlanLimits().time_budget_s, PlanLimits().wm_reserve_s), (480, 360))
        self.assertEqual(PlanLimits.from_dict({"time_budget_s": 45}).wm_reserve_s, 0)
        for total, reserve in ((0, 0), (3, 3), (3, -1), (math.inf, 1), (3, math.nan)):
            with self.assertRaises(ValueError):
                PlanLimits(time_budget_s=total, wm_reserve_s=reserve)

    def test_threshold_report_exposes_small_order_and_admission_changes(self):
        script = Path(__file__).resolve().parents[2] / "scripts" / "verify_batch_embedding.py"
        spec = importlib.util.spec_from_file_location("batch_acceptance", script)
        acceptance = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(acceptance)
        floor = .45
        a, b = floor + 1e-7, floor + 2e-7
        index = [{"id": "a", "vector": [a, math.sqrt(1 - a*a)]},
                 {"id": "b", "vector": [b, -math.sqrt(1 - b*b)]}]
        views = [{"name": "candidate:0", "kind": "candidate_method", "text": "method"}]
        single = {"method": [1., 0.]}
        exact = acceptance.threshold_diagnostics(views, single, single, index,
            {"candidate_method": floor}, 1e-4, 1)
        self.assertEqual(len(exact["near_threshold"]), 2)
        self.assertEqual(exact["near_threshold_rank_changes"], [])
        shifted = acceptance.threshold_diagnostics(views, single, {"method": [1., 1e-6]}, index,
            {"candidate_method": floor}, 1e-4, 1)
        self.assertEqual(len(shifted["near_threshold_rank_changes"]), 2)
        self.assertEqual(len(shifted["threshold_crossings"]), 1)
        self.assertEqual(len(shifted["raw_top_k_changes"]), 2)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, body))
        if self.path.endswith("embeddings"):
            if self.server.barrier:
                self.server.barrier.wait(timeout=3)
            if self.server.mode == "error":
                self.send_error(503)
                return
            result = {"data": [{"index": i, "embedding": LocalHashEmbeddingBackend()._embed(t)}
                               for i, t in reversed(list(enumerate(body["input"])))]}
        else:
            request = json.loads(body["messages"][1]["content"])
            result = {"choices": [{"message": {"content": json.dumps(
                JointProvider().predict(request)["payload"])}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10}}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        drip = self.server.mode == "drip" or self.server.mode == "wm-drip" and not self.path.endswith("embeddings")
        try:
            if drip:
                for _ in range(100):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(.02)
            else:
                time.sleep(self.server.delay)
                self.wfile.write(json.dumps(result).encode())
        except (BrokenPipeError, ConnectionResetError):
            self.server.disconnected.set()


class TestHTTPBatchAndDeadline(HarnessTestCase):
    def setUp(self):
        super().setUp()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.mode, self.server.delay = "ok", 0
        self.server.barrier, self.server.calls = None, []
        self.server.disconnected = threading.Event()
        worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = "http://127.0.0.1:" + str(self.server.server_port) + "/v1"
        self.backend = OpenAICompatibleEmbeddingBackend(self.url, "fixture-key", "fixture-model", timeout_seconds=2)

    def harness(self):
        h = ORHarness(self.home, embedding=self.backend, world_model=JointProvider())
        self.addCleanup(h.close)
        seed(h, 5)
        self.server.calls.clear()
        return h

    def test_reversed_response_maps_to_original_exact_texts(self):
        texts = ["one", "two\n", "三"]
        vectors = self.backend.embed_documents(texts, deadline=time.monotonic() + 2)
        self.assertEqual(vectors, [LocalHashEmbeddingBackend()._embed(t) for t in texts])
        self.assertEqual(self.server.calls[0][1]["input"], texts)

    def test_malformed_response_is_rejected_atomically(self):
        valid = [{"index": 0, "embedding": [1., 0.]}, {"index": 1, "embedding": [0., 1.]}]
        mutations = [None, {}, {"data": []}, {"data": valid[:1]},
            {"data": [valid[0], valid[0]]}, {"data": [{"embedding": [1., 0.]}, valid[1]]},
            {"data": [valid[0], {"index": 9, "embedding": [0., 1.]}]},
            {"data": [valid[0], {"index": 1, "embedding": [1.]}]},
            {"data": [valid[0], {"index": 1, "embedding": [float("nan"), 1.]}]},
            {"data": [valid[0], {"index": 1, "embedding": [True, 1.]}]},
            {"data": [valid[0], {"index": 1, "embedding": []}]}]
        for payload in mutations:
            with self.subTest(payload=payload), patch("or_harness.deadline_http.read_url",
                    return_value=json.dumps(payload).encode()) as transport:
                with self.assertRaises(EmbeddingBatchError):
                    self.backend.embed_documents(["one", "two"])
                self.assertEqual(transport.call_count, 1)

    def test_preprocessing_drip_deadline_kills_reaps_and_skips_wm(self):
        h = self.harness()
        self.server.mode = "drip"
        children = []
        popen = subprocess.Popen
        def track(*args, **kwargs):
            process = popen(*args, **kwargs)
            children.append(process)
            return process
        start = time.monotonic()
        with patch("or_harness.deadline_http.subprocess.Popen", side_effect=track):
            result = h.plan_next(task(), "drip", candidates=CANDIDATES,
                limits={"time_budget_s": .8, "wm_reserve_s": .4})
        self.assertLess(time.monotonic() - start, .95)
        self.assertEqual(result["failure"]["kind"], "preprocessing_overrun")
        self.assertEqual(h.world_model.requests, [])
        self.assertEqual(len(children), 1)
        self.assertTrue(all(p.poll() is not None and p.stdin.closed and p.stdout.closed for p in children))
        self.assertTrue(self.server.disconnected.wait(1))
        self.assertEqual(len(self.server.calls), 1)

    def test_http_failure_no_retry_and_no_wm(self):
        h = self.harness()
        self.server.mode = "error"
        result = h.plan_next(task(), "http-error", candidates=CANDIDATES)
        self.assertEqual(result["failure"]["kind"], "embedding_batch_failed")
        self.assertEqual(len(self.server.calls), 1)
        self.assertEqual(h.world_model.requests, [])

    def test_wm_drip_obeys_total_deadline_and_releases_context_lease(self):
        from or_harness.world_model.provider import HttpChatProvider
        h = self.harness()
        h.world_model = HttpChatProvider(self.url, "fixture-model", "fixture-key", timeout_s=2)
        h.strategy_predictions.provider = h.world_model
        self.server.mode = "wm-drip"
        start = time.monotonic()
        result = h.plan_next(task(), "wm-drip", candidates=CANDIDATES,
            limits={"time_budget_s": .8, "wm_reserve_s": .4})
        self.assertLess(time.monotonic() - start, 1.1)
        self.assertEqual(result["model_calls_made"], 1)
        self.assertIsNone(result["selected_prediction_id"])
        self.assertEqual(h.store.conn.execute("SELECT COALESCE(SUM(in_use),0) FROM runtime_inputs").fetchone()[0], 0)
        self.assertTrue(self.server.disconnected.wait(1))
        self.assertFalse(any(a.status == "running" for a in h.actions.query()))

    def test_four_workers_share_store_without_serializing_network(self):
        h = self.harness()
        self.server.barrier = threading.Barrier(4)
        def work(number):
            backend = OpenAICompatibleEmbeddingBackend(self.url, "fixture-key", "fixture-model")
            worker = ORHarness(self.home, embedding=backend, world_model=JointProvider())
            try:
                return worker.plan_next(task(number), "parallel", candidates=CANDIDATES,
                    limits={"time_budget_s": 4, "wm_reserve_s": 1})
            finally:
                worker.close()
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(work, range(4)))
        self.assertTrue(all(r["model_calls_made"] == 1 for r in results), results)
        self.assertEqual(len({r["decision_action_id"] for r in results}), 4)
        self.assertEqual(len(self.server.calls), 4)
        self.assertEqual(h.store.conn.execute("SELECT COALESCE(SUM(in_use),0) FROM runtime_inputs").fetchone()[0], 0)

    def test_four_cli_processes_share_store_and_complete_concurrent_batches(self):
        self.harness()
        self.server.barrier = threading.Barrier(4)
        env = dict(os.environ, OR_EMBEDDING_BACKEND="openai-compatible",
            OR_EMBEDDING_BASE_URL=self.url, OR_EMBEDDING_MODEL="fixture-model",
            OR_EMBEDDING_API_KEY="fixture-key", OR_WM_API_KEY="fixture-key",
            OR_WM_RESPONSE_FORMAT="json_object", OR_HARNESS_WM_PREDICTION_MODE="joint",
            OR_HARNESS_WM_INDEPENDENT_FALLBACK="0")
        children = []
        try:
            for number in range(4):
                children.append(subprocess.Popen([sys.executable, "-m", "or_harness.cli",
                    "--home", self.home, "--world-model", self.url + "::fixture-model",
                    "plan-next", "--task", json.dumps(task(number)), "--episode", "cli-parallel",
                    "--candidates", json.dumps(CANDIDATES), "--time-budget", "5", "--wm-reserve", "1"],
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE))
            for process in children:
                stdout, stderr = process.communicate(timeout=12)
                self.assertEqual(process.returncode, 0, stderr.decode())
                result = json.loads(stdout)["result"]["plan"]
                self.assertEqual(result["model_calls_made"], 1, result)
            self.assertEqual(sum(path.endswith("embeddings") for path, _ in self.server.calls), 4)
            self.assertEqual(sum(path.endswith("completions") for path, _ in self.server.calls), 4)
        finally:
            for process in children:
                if process.poll() is None:
                    process.kill()
                process.communicate()

    def test_remote_acceptance_script_runs_probe_then_twenty_cases(self):
        harness = self.harness()
        harness.close()
        self.server.delay = .015
        cases_path = Path(self.home) / "cases.json"
        cases_path.write_text(json.dumps([{"task": task(i), "candidates": CANDIDATES} for i in range(20)]))
        output = Path(self.home) / "acceptance.json"
        env = dict(os.environ, OR_EMBEDDING_BACKEND="openai-compatible",
            OR_EMBEDDING_BASE_URL=self.url, OR_EMBEDDING_MODEL="fixture-model",
            OR_EMBEDDING_API_KEY="fixture-key")
        script = Path(__file__).resolve().parents[2] / "scripts" / "verify_batch_embedding.py"
        process = subprocess.run([sys.executable, str(script), "--snapshot-home", self.home,
            "--cases", str(cases_path), "--output", str(output)],
            env=env, capture_output=True, timeout=50)
        report = json.loads(output.read_text())
        self.assertEqual(process.returncode, 0, report)
        self.assertEqual(report["summary"]["n_cases"], 20)
        self.assertEqual(report["summary"]["requests"], {"single": 120, "batch": 20})
        self.assertEqual(report["summary"]["n_threshold_crossings"], 0)
        self.assertEqual(report["summary"]["n_sent_material_changes"], 0)


if __name__ == "__main__":
    unittest.main()
