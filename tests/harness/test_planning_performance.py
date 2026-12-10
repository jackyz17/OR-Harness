"""Request-local reuse, exact budget replay and bounded planning ownership.

Only fixtures, local files, SQLite and controlled child processes are used.
"""
import copy
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from helpers import HarnessTestCase
from test_candidate_execution import CandidateCase, CandidateProvider, METHOD
from test_wm_material_budget import request
from or_harness.api import ORHarness
from or_harness.deadline import PlanningDeadlineExceeded
from or_harness.planning_runtime import PlanningRun, planning_run, timed_lock
from or_harness.strategy.embedding_index import (
    EmbeddingIndex, EmbeddingBatchError, LocalHashEmbeddingBackend, LAYER_EXECUTION,
)
from or_harness.world_model.joint_schema import prepare_keyed_request
from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model.request_budget import (
    deduplicate_joint_material, enforce_full_request_budget, measure_request,
    strip_request_diagnostics,
)
from or_harness.world_model.request_meter import RequestEstimateCache


def run_budget(seconds=10):
    now = time.monotonic()
    return PlanningRun(now, now + seconds, now + seconds)


class TestIndexReadScope(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.index = EmbeddingIndex(temporary.name, LocalHashEmbeddingBackend(dimension=8))
        self.index.rebuild(LAYER_EXECUTION, [("one", "allocate capacity"), ("two", "assign routes")])

    def test_metadata_status_and_one_parse_for_all_read_entries(self):
        run = run_budget()
        with planning_run(run), self.index.read_scope():
            self.assertEqual(self.index.status(LAYER_EXECUTION)["count"], 2)
            self.assertEqual(run.counters["index_full_parses"], 0)
            first = self.index.load(LAYER_EXECUTION)
            for _ in range(5):
                self.assertIs(self.index.load(LAYER_EXECUTION), first)
                self.assertEqual(self.index.items(LAYER_EXECUTION), first["items"])
            self.assertEqual(run.counters["index_full_parses"], 1)
        self.assertIsNone(self.index._read_scope.get())

    def test_legacy_or_bad_metadata_falls_back_to_one_parse(self):
        meta = self.index.path(LAYER_EXECUTION).with_suffix(".json.meta")
        original = json.loads(meta.read_text())
        for contents in (None, {"index_version": original["index_version"]}, "bad json"):
            if contents is None:
                meta.unlink(missing_ok=True)
            else:
                meta.write_text(json.dumps(contents))
            run = run_budget()
            with planning_run(run), self.index.read_scope():
                self.assertTrue(self.index.status(LAYER_EXECUTION)["usable"])
                self.assertEqual(len(self.index.items(LAYER_EXECUTION)), 2)
            self.assertEqual(run.counters["index_full_parses"], 1)

    def test_cached_objects_are_read_only_without_deepcopy_on_lookup(self):
        with self.index.read_scope():
            payload = self.index.load(LAYER_EXECUTION)
            for mutate in (lambda: payload.update(items=[]),
                           lambda: payload["items"].clear(),
                           lambda: payload["items"][0]["vector"].append(1),
                           lambda: payload["items"][0].update(id="changed")):
                with self.assertRaises(TypeError):
                    mutate()
            private = copy.deepcopy(payload)
            private["items"][0]["vector"].clear()
            self.assertEqual(len(self.index.items(LAYER_EXECUTION)[0]["vector"]), 8)

    def test_atomic_replacement_pins_one_version_and_next_scope_refreshes(self):
        with self.index.read_scope():
            self.index.status(LAYER_EXECUTION)  # pin descriptor before full parse
            self.index.rebuild(LAYER_EXECUTION, [("new", "different work")])
            self.assertEqual([r["id"] for r in self.index.items(LAYER_EXECUTION)], ["one", "two"])
        with self.index.read_scope():
            self.assertEqual([r["id"] for r in self.index.items(LAYER_EXECUTION)], ["new"])
        self.assertIsNone(self.index._read_scope.get())

    def test_in_place_change_is_not_misreported_as_empty_history(self):
        with self.index.read_scope():
            self.index.status(LAYER_EXECUTION)
            with self.index.path(LAYER_EXECUTION).open("ab") as handle:
                handle.write(b" ")
            with self.assertRaises(EmbeddingBatchError):
                self.index.items(LAYER_EXECUTION)

    def test_model_and_dimension_checks_survive_metadata_and_cache(self):
        for field, value in (("model_id", "another-model"), ("dimension", 12)):
            before = getattr(self.index.backend, field)
            setattr(self.index.backend, field, value)
            try:
                with self.index.read_scope():
                    self.assertFalse(self.index.status(LAYER_EXECUTION)["usable"])
                    self.assertEqual(self.index.items(LAYER_EXECUTION), [])
            finally:
                setattr(self.index.backend, field, before)


def joint_fixture(n=12, width=1300):
    context = request(n, width)["prediction_context"]
    context["hplus_feedback"] = {"settled_examples": [{"evaluation_id": "h" + str(i),
        "note": '汉字 é🙂 "escape\\\n" ' * (width // 20)} for i in range(4)]}
    context["harness_capability"] = {"notes": [{"id": str(i), "note": "notes " * width} for i in range(6)]}
    result = {"prediction_protocol": "wm-so-joint/1", "prediction_context": {},
              "candidates": [{"candidate_id": "candidate_" + str(i), "candidate_digest": "digest" + str(i),
                  "candidate": {"solver": str(i), "method": {"steps": ["real work"]}},
                  "prediction_context": copy.deepcopy(context)} for i in range(3)]}
    deduplicate_joint_material(result)
    return result


class TestIncrementalBudget(unittest.TestCase):
    def replay(self, raw, *, provider=None, budget=None):
        budget = budget or max(1000, measure_request(raw, "system 汉字", provider=provider)["tokens"] // 2)
        exact, fast = copy.deepcopy(raw), copy.deepcopy(raw)
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": str(budget)}):
            a = enforce_full_request_budget(exact, "system 汉字", provider=provider, _incremental=False)
            run = run_budget()
            with planning_run(run):
                b = enforce_full_request_budget(fast, "system 汉字", provider=provider)
        self.assertEqual(strip_request_diagnostics(fast), strip_request_diagnostics(exact))
        for key in ("tokens", "chars", "body_chars", "trimming", "material_delivery", "sendable"):
            self.assertEqual(b[key], a[key], key)
        self.assertLessEqual(b["tokens"], budget)
        return run, b

    def test_single_joint_and_native_schema_final_requests_are_exact(self):
        for mode in ("single", "joint", "schema"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "json_schema" if mode == "schema" else "json_object"}):
                raw = request(12, 1500) if mode == "single" else joint_fixture()
                if mode == "schema":
                    raw = prepare_keyed_request(raw)
                provider = HttpChatProvider("http://unused", "fixture", "", max_output_tokens=12288)
                run, result = self.replay(raw, provider=provider)
                self.assertGreater(result["n_trim_stages"], 10)
                from or_harness.world_model.request_budget import _material_contexts, _knowledge_hits
                knowledge = {row.get("identity") for _, view in _material_contexts(raw)
                             for row in _knowledge_hits(view.get("retrieval_evidence") or {})}
                # Four authoritative/cache checks plus one exact feasibility
                # check per distinct selected rule, never per trim iteration.
                self.assertEqual(run.counters["full_request_measurements"], 4 + len(knowledge))
                self.assertEqual(run.counters["incremental_budget_fallbacks"], 0)

    def test_character_estimator_matches_old_unicode_and_escape_counting(self):
        from or_harness.world_model.request_budget import estimate_tokens
        import math
        for text in ('ascii\n"\\', "中文é🙂\ud800", "", "α\t\r\x00" * 30):
            ascii = sum(ord(c) < 128 for c in text)
            cjk = sum('\u4e00' <= c <= '\u9fff' for c in text)
            other = len(text) - ascii - cjk
            result = estimate_tokens(text)
            from or_harness.world_model.request_budget import ASCII_CHARS_PER_TOKEN, CJK_TOKENS_PER_CHAR, NON_ASCII_TOKENS_PER_CHAR
            self.assertEqual(result["tokens"], math.ceil(ascii / ASCII_CHARS_PER_TOKEN + cjk * CJK_TOKENS_PER_CHAR + other * NON_ASCII_TOKENS_PER_CHAR))

    def test_nonlinear_real_counter_stays_on_authoritative_path(self):
        class CustomCounter:
            def count_tokens(self, text):
                return len(text.split("work")) * 17 + len(text) // 7
        run, _ = self.replay(request(10, 1400), provider=CustomCounter())
        self.assertEqual(run.counters["incremental_request_measurements"], 0)
        self.assertGreater(run.counters["full_request_measurements"], 4)

    def test_fast_path_mismatch_or_unsupported_value_replays_from_original(self):
        original = RequestEstimateCache.measure
        for mode in ("undercount", "overcount", "unsupported"):
            calls = 0
            def changed(meter, raw):
                nonlocal calls
                calls += 1
                result = original(meter, raw)
                if calls > 1:
                    if mode == "unsupported":
                        raise ValueError("unsupported changed material")
                    result["tokens"] += 1000 if mode == "overcount" else -1000
                return result
            with self.subTest(mode=mode), patch.object(RequestEstimateCache, "measure", changed):
                raw = request(12, 1500)
                raw["prediction_context"]["retrieval_evidence"]["n_hits"] = 99
                run, result = self.replay(raw)
            self.assertTrue(result["material_delivery"]["shared:retrieval_evidence"]["reported_count_mismatch"])
            self.assertEqual(run.counters["incremental_budget_fallbacks"], 1)

    def test_same_absolute_deadline_stops_trim_loop(self):
        from or_harness.world_model import request_budget
        raw, now = request(12, 1500), time.monotonic()
        original, offset = request_budget._trim_one, [0.0]
        def trim(*args, **kwargs):
            result = original(*args, **kwargs)
            offset[0] = 2
            return result
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": "1000"}), patch.object(
                request_budget, "_trim_one", trim), patch.object(time, "monotonic", side_effect=lambda: now + offset[0]):
            with self.assertRaises(PlanningDeadlineExceeded):
                enforce_full_request_budget(raw, "", deadline=now + 1)


class TestSnapshotReuse(HarnessTestCase):
    def test_cached_statistics_iteration_still_obeys_deadline(self):
        from or_harness.strategy import stats
        record = self.make_record()
        now, offset, calls = time.monotonic(), [0], [0]
        original = stats.cost_eligibility
        def observed(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 20:
                offset[0] = 2
            return original(*args, **kwargs)
        run = PlanningRun(now, now + 1, now + 3)
        with planning_run(run), patch.object(stats, "cost_eligibility", observed), patch.object(
                time, "monotonic", side_effect=lambda: now + offset[0]):
            with self.assertRaises(PlanningDeadlineExceeded):
                stats.ConditionalStats._aggregate("group", "method", [record] * 200)
        self.assertEqual(run.failed_phase, "snapshot_statistics")

    def test_nested_cleanup_does_not_restart_the_settlement_grace(self):
        now = time.monotonic()
        run = PlanningRun(now - 2, now - 1, now - .5)
        with patch.object(time, "monotonic", return_value=now):
            with run.cleanup():
                first = run.active_deadline
                with run.cleanup():
                    self.assertEqual(run.active_deadline, first)
        with patch.object(time, "monotonic", return_value=now + 2):
            with run.cleanup():
                self.assertEqual(run.active_deadline, first)
                with self.assertRaises(PlanningDeadlineExceeded):
                    run.check("settlement")

    def test_one_locked_decode_set_and_new_snapshot_observes_new_facts(self):
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        for i in range(8):
            h.bank.append(self.make_record(execution_id="ex" + str(i)))
        raw_before = [r.to_dict() for r in h.bank.all()]
        with planning_run(run_budget()) as run:
            first = h.snapshot({"task_id": "t1", "family": "routing", "text": "route demand"}, persist=False)
        self.assertEqual(run.counters["execution_full_decodes"], 8)
        self.assertGreater(run.counters["snapshot_statistics_cache_hits"], 0)
        self.assertEqual([r.to_dict() for r in h.bank.all()], raw_before)
        self.assertIsNone(h.bank._read_cache.get())
        self.assertIsNone(h.stats._snapshot_records.get())
        h.bank.append(self.make_record(execution_id="new"))
        second = h.snapshot({"task_id": "t1", "family": "routing", "text": "route demand"}, persist=False)
        self.assertEqual(first.harness_state["experience"]["task_execution_count"], 8)
        self.assertEqual(second.harness_state["experience"]["task_execution_count"], 9)


class TestBlockingDeadlines(HarnessTestCase):
    def test_cli_store_opening_uses_the_same_absolute_budget(self):
        held = (Path(self.home) / ".or_harness.lock").open("a+b")
        fcntl.flock(held, fcntl.LOCK_EX)
        try:
            completed = subprocess.run([sys.executable, "-m", "or_harness.cli", "--home", self.home,
                "plan-next", "--task", '{"task_id":"bounded-open","text":"allocate"}',
                "--candidates", "[]", "--time-budget", ".06"], capture_output=True, text=True, timeout=3)
        finally:
            held.close()
        payload = json.loads(completed.stdout)["result"]
        self.assertFalse(payload["authorization"]["allowed"])
        self.assertEqual(payload["plan"]["failure"]["stage"], "store_file_lock")
        self.assertEqual(payload["plan"]["performance"]["failed_stage"], "store_file_lock")
        self.assertEqual(payload["plan"]["model_calls_made"], 0)
        with self.store.locked():
            pass

    def test_thread_lock_timeout_does_not_acquire_or_leak_lock(self):
        lock = threading.Lock()
        lock.acquire()
        try:
            before = time.monotonic()
            with self.assertRaises(PlanningDeadlineExceeded):
                with timed_lock(lock, deadline=before + .04):
                    self.fail("entered held lock")
            self.assertLess(time.monotonic() - before, .5)
        finally:
            lock.release()
        with timed_lock(lock):
            pass

    def test_file_lock_timeout_releases_thread_lock_and_descriptor(self):
        held = (Path(self.home) / ".or_harness.lock").open("a+b")
        fcntl.flock(held, fcntl.LOCK_EX)
        try:
            with planning_run(run_budget(.04)):
                with self.assertRaises(PlanningDeadlineExceeded) as caught:
                    with self.store.locked():
                        self.fail("entered held file lock")
            self.assertEqual(caught.exception.stage, "store_file_lock")
        finally:
            held.close()
        with self.store.locked():
            self.assertEqual(self.store._local.lock_depth, 1)

    def test_sql_wait_consumes_remaining_budget_and_restores_legacy_timeout(self):
        other = sqlite3.connect(str(self.store.db_path))
        self.addCleanup(other.close)
        other.execute("BEGIN IMMEDIATE")
        before = time.monotonic()
        with planning_run(run_budget(.06)):
            with self.assertRaises(PlanningDeadlineExceeded):
                with self.store.transaction():
                    pass
            with self.assertRaises(PlanningDeadlineExceeded):
                self.store.conn.execute("SELECT 1")
        self.assertLess(time.monotonic() - before, .6)
        other.rollback()
        with self.store.transaction():
            self.store.conn.execute("SELECT 1").fetchone()
        self.assertEqual(self.store.conn.execute("PRAGMA busy_timeout").fetchone()[0], 30000)
        self.assertFalse(self.store.conn.in_transaction)

    def test_sql_progress_interrupt_rolls_back_and_releases_store(self):
        with planning_run(run_budget(.03)):
            with self.assertRaises(PlanningDeadlineExceeded):
                with self.store.transaction():
                    self.store.conn.execute("WITH RECURSIVE n(x) AS (VALUES(0) UNION ALL SELECT x+1 FROM n WHERE x<100000000) SELECT sum(x) FROM n").fetchone()
        self.assertFalse(self.store.conn.in_transaction)
        with self.store.transaction():
            self.assertEqual(self.store.conn.execute("SELECT 1").fetchone()[0], 1)


class CrashProvider(CandidateProvider):
    def predict(self, *args, **kwargs):
        os._exit(23)  # controlled owner death with an in-use context lease


def crash_plan(home, task):
    harness = ORHarness(home, world_model=CrashProvider())
    try:
        harness.plan_next(task, "E", candidates=[{"solver": "ortools", "method": METHOD}])
    finally:
        harness.close()


class TestEarlyPlanningGuard(CandidateCase):
    def test_discarded_cost_distribution_is_not_copied_into_provider_view(self):
        class Discarded(dict):
            def __deepcopy__(self, memo):
                raise AssertionError("discarded conditional_cost was copied")
        context = self.h.build_prediction_context(self.task, "E")
        before = context.provider_view()
        original = {"groups": [{"dimensions": {"output_tokens": {"mean": 100}}}]}
        context.strategy_calibration["conditional_cost"] = Discarded(original)
        self.assertEqual(context.provider_view(), before)
        self.assertEqual(context.strategy_calibration["conditional_cost"], original)

    def test_duplicate_during_snapshot_skips_all_duplicate_heavy_work(self):
        entered, released = threading.Event(), threading.Event()
        pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(pool.shutdown)
        self.addCleanup(released.set)
        def first():
            harness = ORHarness(self.home, world_model=CandidateProvider())
            original = harness.snapshot
            def blocked(*args, **kwargs):
                entered.set()
                self.assertTrue(released.wait(5))
                return original(*args, **kwargs)
            try:
                with patch.object(harness, "snapshot", blocked):
                    return harness.plan_next(self.task, "E", candidates=[{"solver": "ortools", "method": METHOD}])
            finally:
                harness.close()
        future = pool.submit(first)
        self.assertTrue(entered.wait(3))
        with patch.object(self.h, "snapshot", side_effect=AssertionError("duplicate snapshot")):
            result = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        self.assertEqual(result["status"], "in_progress")
        self.assertFalse(result["authorization"]["allowed"])
        self.assertEqual(self.provider.requests, [])
        released.set()
        self.assertTrue(future.result(5)["authorization"]["allowed"])

    def test_dead_owner_is_recovered_without_waiting_for_lease_expiry(self):
        process = multiprocessing.get_context("fork").Process(target=crash_plan, args=(self.home, self.task))
        process.start()
        process.join(6)
        self.assertEqual(process.exitcode, 23)
        previous = [a for a in self.h.actions.running(task_id=self.task["task_id"]) if a.params.get("kind") == "plan_next"][0]
        self.assertEqual(self.h.store.conn.execute("SELECT SUM(in_use) FROM runtime_inputs").fetchone()[0], 1)
        current = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        self.assertTrue(current["authorization"]["allowed"])
        self.assertEqual(self.h.actions.get(previous.action_id).status, "failed")
        self.assertEqual(self.h.store.conn.execute("SELECT COUNT(*) FROM runtime_inputs").fetchone()[0], 0)
        self.assertFalse(self.h.plan_next(self.task, "E", resume=previous.action_id)["authorization"]["allowed"])
        self.assertEqual(len(self.provider.requests), 1)

    def test_unmarked_legacy_action_is_not_assumed_orphaned(self):
        old = self.h.actions.begin_action("select_strategy", self.task["task_id"], "E", params={"kind": "plan_next"})
        with patch.object(self.h, "snapshot", side_effect=AssertionError("legacy active action")):
            result = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        self.assertEqual(result["decision_action_id"], old.action_id)
        self.assertEqual(result["status"], "in_progress")
        self.assertEqual(self.h.actions.get(old.action_id).status, "running")

    def test_multiple_old_rows_do_not_allow_revoking_a_live_owner(self):
        from or_harness.planning_ownership import ownership
        key = "a" * 64
        with ownership(self.home, self.task["task_id"], "E", key=key) as owner:
            live = self.h.actions.begin_action("select_strategy", self.task["task_id"], "E",
                params={"kind": "plan_next", "planning_owner": dict(owner)})
            self.h.actions.begin_action("select_strategy", self.task["task_id"], "E",
                params={"kind": "plan_next", "planning_owner": {"version": "plan-owner/1", "key": "b" * 64}})
            with patch.object(self.h, "snapshot", side_effect=AssertionError("active owner")):
                result = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        self.assertEqual(result["decision_action_id"], live.action_id)
        self.assertEqual(self.h.actions.get(live.action_id).status, "running")
        self.assertEqual(len(self.h.actions.running(task_id=self.task["task_id"])), 2)

    def test_late_cost_is_retained_once_and_deadline_withholds_selection(self):
        now, elapsed = time.monotonic, [0]
        original = self.provider.predict
        def late(*args, **kwargs):
            response = original(*args, **kwargs)
            elapsed[0] = 100
            return response
        with patch.object(time, "monotonic", side_effect=lambda: now() + elapsed[0]), patch.object(self.provider, "predict", late):
            result = self.h.plan_next(self.task, "E", candidates=[{"solver": "ortools", "method": METHOD}],
                                      limits={"time_budget_s": 10, "wm_reserve_s": 1})
        self.assertFalse(result["authorization"]["allowed"])
        self.assertIsNone(result["selected_prediction_id"])
        action = self.h.actions.get(result["decision_action_id"])
        self.assertEqual(action.cost.llm_tokens, 150)
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(result["model_calls_made"], 1)
        self.assertEqual(self.h.store.conn.execute("SELECT COUNT(*) FROM runtime_inputs").fetchone()[0], 0)

    def test_expiry_after_final_commit_withholds_already_saved_selection(self):
        now, offset, selected = time.monotonic, [0], [False]
        original_choose = self.h.choose_next
        connection_type = type(self.h.store.conn)
        original_commit = connection_type.commit
        def choose(*args, **kwargs):
            result = original_choose(*args, **kwargs)
            selected[0] = True
            return result
        def commit(connection):
            result = original_commit(connection)
            if selected[0]:
                selected[0] = False
                offset[0] = 100
            return result
        with patch.object(time, "monotonic", side_effect=lambda: now() + offset[0]), patch.object(
                self.h, "choose_next", choose), patch.object(connection_type, "commit", commit):
            result = self.h.plan_next(self.task, "E", candidates=[{"solver": "ortools", "method": METHOD}],
                limits={"time_budget_s": 10, "wm_reserve_s": 1})
        self.assertFalse(result["authorization"]["allowed"])
        self.assertEqual(result["model_calls_made"], 1)
        self.assertEqual(self.h.actions.get(result["decision_action_id"]).cost.llm_tokens, 150)
        prediction = self.h.strategy_predictions.query(task_id=self.task["task_id"])[0]
        with self.assertRaises(ValueError):
            self.h._scored_decision(prediction)
        self.assertFalse(self.h.plan_next(self.task, "E", resume="latest")["authorization"]["allowed"])


if __name__ == "__main__":
    unittest.main()
