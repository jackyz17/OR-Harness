"""Episode-local planning claims, result recovery and late-return isolation."""
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from test_candidate_execution import CandidateCase, CandidateProvider, METHOD
from or_harness.api import ORHarness
from or_harness.world_model.execution_policy import selected_attempts


class BlockingProvider(CandidateProvider):
    def __init__(self):
        super().__init__()
        self.entered, self.release = threading.Event(), threading.Event()

    def predict(self, request, timeout_s=None):
        self.entered.set()
        if not self.release.wait(8):
            raise AssertionError("fixture failed to release WM request")
        return super().predict(request, timeout_s)


class TestPlanningLifecycle(CandidateCase):
    def background(self, episode="E", task=None):
        provider = BlockingProvider()
        pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(pool.shutdown, wait=True)
        self.addCleanup(provider.release.set)
        def run():
            with_h = ORHarness(self.home, world_model=provider)
            try:
                return with_h.plan_next(task or self.task, episode, candidates=[{"solver": "ortools", "method": METHOD}])
            finally:
                with_h.close()
        future = pool.submit(run)
        self.assertTrue(provider.entered.wait(4), "WM request not reached")
        return provider, future

    def test_same_episode_returns_in_progress_without_second_provider_call(self):
        provider, future = self.background()
        duplicate = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        self.assertEqual(duplicate["status"], "in_progress")
        self.assertFalse(duplicate["authorization"]["allowed"])
        self.assertEqual(self.provider.requests, [])
        self.assertEqual(len(self.h.actions.running(task_id=self.task["task_id"])), 1)
        # A transaction in another connection succeeds while WM is blocked.
        self.h.report_action("model", {**self.task, "task_id": "independent-task"}, "E", outcome={"real": True})
        provider.release.set()
        original = future.result(6)
        self.assertEqual(original["decision_action_id"], duplicate["decision_action_id"])
        self.assertTrue(original["authorization"]["allowed"])
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 1)

    def test_different_episodes_can_reach_provider_concurrently(self):
        a, first = self.background("E1")
        b, second = self.background("E2")
        a.release.set()
        b.release.set()
        one, two = first.result(6), second.result(6)
        self.assertNotEqual(one["decision_action_id"], two["decision_action_id"])
        self.assertTrue(one["authorization"]["allowed"])
        self.assertTrue(two["authorization"]["allowed"])

    def test_different_tasks_in_same_named_episode_do_not_block_each_other(self):
        a, first = self.background()
        b, second = self.background(task={**self.task, "task_id": "other-task"})
        a.release.set()
        b.release.set()
        self.assertTrue(first.result(6)["authorization"]["allowed"])
        self.assertTrue(second.result(6)["authorization"]["allowed"])

    def test_resume_has_no_wm_call_and_refreshes_live_permission(self):
        prediction = self.plan()
        resumed = self.h.plan_next(self.task, "E", resume="latest")
        self.assertTrue(resumed["authorization"]["allowed"])
        self.assertEqual(resumed["selected_prediction_id"], prediction.prediction_id)
        self.assertEqual(len(self.provider.requests), 1)
        self.execute(prediction)
        resumed = self.h.plan_next(self.task, "E", resume=resumed["decision_action_id"])
        self.assertTrue(resumed["authorization"]["repair_note_required"])
        self.assertEqual(resumed["authorization"]["remaining_formal_executes"], 2)
        self.assertEqual(len(self.provider.requests), 1)
        with self.assertRaisesRegex(ValueError, "different problem inputs"):
            self.h.plan_next({**self.task, "text": "Changed original constraint."}, "E", resume="latest")

    def test_new_plan_ends_old_permission_and_old_confirmation_cannot_restore_it(self):
        first = self.plan()
        old_id = first.trace.model_info["decision_action_id"]
        second = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        recovered = self.h.plan_next(self.task, "E", resume=old_id)
        self.assertFalse(recovered["authorization"]["allowed"])
        self.assertFalse(any(row["execution_allowed"] for row in recovered["candidates"]))
        with self.assertRaisesRegex(ValueError, "superseded"):
            self.h.choose_next(old_id, prediction_id=first.prediction_id)
        current = self.h.plan_next(self.task, "E", resume="latest")
        self.assertEqual(current["selected_prediction_id"], second["selected_prediction_id"])
        self.assertTrue(current["authorization"]["allowed"])

    def test_cancelled_late_response_keeps_spend_and_never_replaces_new_authorization(self):
        provider, future = self.background()
        old = next(a for a in self.h.actions.running(task_id=self.task["task_id"]) if a.params.get("kind") == "plan_next")
        self.h.end_action(old.action_id, status="cancelled", outcome={"reason": "fixture cancelled planning"})
        current = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        provider.release.set()
        late = future.result(6)
        self.assertEqual(late["status"], "cancelled")
        self.assertFalse(late["authorization"]["allowed"])
        self.assertIsNone(late["selected_prediction_id"])
        saved = self.h.actions.get(old.action_id)
        self.assertEqual(saved.status, "cancelled")
        self.assertGreater(saved.cost.llm_tokens, 0)
        self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 1)
        self.assertEqual(self.h.bank.pending(), [])
        self.assertEqual(self.h.actions.query(action_type="host_interrupt"), [])
        resumed = self.h.plan_next(self.task, "E", resume="latest")
        self.assertEqual(resumed["selected_prediction_id"], current["selected_prediction_id"])
        self.assertTrue(resumed["authorization"]["allowed"])

    def test_context_failure_settles_own_action_without_fake_stop_and_allows_new_planning(self):
        with patch.object(self.h, "build_prediction_context", side_effect=RuntimeError("fixture infrastructure failure")):
            with self.assertRaisesRegex(RuntimeError, "fixture infrastructure"):
                self.plan()
        saved = self.h.plan_next(self.task, "E", resume="latest")
        self.assertEqual(saved["status"], "failed")
        self.assertFalse(saved["authorization"]["allowed"])
        self.assertEqual(self.h.actions.running(task_id=self.task["task_id"]), [])
        self.assertEqual(selected_attempts(self.h, self.task["task_id"]), [])
        self.assertEqual(self.h.actions.query(action_type="host_interrupt"), [])
        self.assertEqual(self.h.bank.pending(), [])
        self.assertNotIsInstance(self.plan(), dict)

    def test_terminal_host_stop_during_call_withholds_late_selection(self):
        provider, future = self.background()
        self.h.record_session(self.task["task_id"], "E", reason="confirmed task session stop", cancelled=True)
        provider.release.set()
        result = future.result(6)
        self.assertEqual(result["status"], "cancelled")
        self.assertIsNone(result["selected_prediction_id"])
        self.assertFalse(result["authorization"]["allowed"])
        self.assertEqual(selected_attempts(self.h, self.task["task_id"]), [])
        self.assertEqual(self.h.actions.running(task_id=self.task["task_id"]), [])
        self.assertGreater(self.h.actions.get(result["decision_action_id"]).cost.llm_tokens, 0)

    def test_running_execute_prevents_conflicting_replanning_without_new_action(self):
        prediction = self.plan()
        started = self.h.begin_action("execute_strategy", self.task, "E", params={"strategy_id": "cp", "solver": "ortools"})
        self.h._claim_prediction_for_action(prediction.prediction_id, started["action_id"])
        result = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        self.assertEqual(result["status"], "execution_in_progress")
        self.assertEqual(result["execute_action_ids"], [started["action_id"]])
        self.assertFalse(result["authorization"]["allowed"])
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(len([a for a in self.h.actions.query() if a.params.get("kind") == "plan_next"]), 1)
        self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 1)
