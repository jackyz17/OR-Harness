"""Real execute -> published closeout -> retrieval -> joint request regression."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

from helpers import HarnessTestCase
from test_build73_joint import JointProvider
from or_harness.api import ORHarness
from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.g_signal import same_task_comparisons
from or_harness.world_model.strategy_prediction import build_joint_strategy_outcome_request


class TestProductionAttemptChanges(HarnessTestCase):
    def setUp(self):
        super().setUp()
        env = patch.dict("os.environ", {"OR_HARNESS_WM_PREDICTION_MODE": "joint",
            "OR_HARNESS_WM_ATTEMPT_CHANGES": "1", "OR_HARNESS_WM_INDEPENDENT_FALLBACK": "0"})
        env.start()
        self.addCleanup(env.stop)
        self.provider = JointProvider()
        self.h = ORHarness(self.home, world_model=self.provider, embedding=LocalHashEmbeddingBackend())
        self.addCleanup(self.h.close)
        self.task = {"task_id": "history", "family": "assignment", "text":
            "Assign BE and CFC to one factory. Both products must use the same factory; minimize cost."}
        self.executions = []

    def attempt(self, index, *, task=None):
        task = task or self.task
        method = {"name": "joint assignment " + str(index),
                  "steps": ["Keep the shared factory decision in one model.", "Verify assignment " + str(index)]}
        plan = self.h.plan_next(task, "E", candidates=[{"solver": "highs", "method": method}])
        self.assertIsNotNone(plan["selected_prediction_id"], plan)
        work = Path(self.home) / ("attempt-" + str(index))
        work.mkdir()
        script = work / "solve.py"
        result = {"status": "optimal", "objective_value": 1, "objective_bound": 1,
                  "variables": {"BE": 1, "CFC": 1}, "method_performed": method}
        script.write_text("import json, os\nr = " + repr(result) +
            "\nr['method_performed']['action_id'] = os.environ['OR_ACTION_ID']\n"
            "with open('result.json', 'w') as f: json.dump(r, f)\n")
        record = self.h.execute(task, prediction_id=plan["selected_prediction_id"],
            code_path=str(script), workspace=str(work), episode_id="E")
        self.assertEqual(record.quality["status"], "optimal")
        self.h.check_task_result(record.execution_id, {"semantic_probe": [{
            "path": "execution_features.solution_variables.CFC", "equals": 1}],
            "g_attribution": {"method_fidelity": "faithful", "failure_source": "unknown",
                "acceptance_scope": "original_task", "acceptance_id": "factory/v1",
                "source": "test auditor", "assessment": "The captured script and result preserve one factory for both products.",
                "evidence_refs": ["artifacts.submitted_script", "artifacts.workspace_result"]}})
        self.h.record(record)
        self.executions.append(record)
        return record

    def close_history(self, *, change_version=False):
        self.attempt(0)
        task = {**self.task, "text": self.task["text"] + " Factory 2 is unavailable."} if change_version else self.task
        self.attempt(1, task=task)
        self.h.report_action("finish_task", task, "E", outcome={"reason": "original task delivered"})
        self.closed = self.h.close_episode("history", "E")
        return self.closed

    def context(self):
        task = {**self.task, "task_id": "next"}
        candidate = CandidateRef(action_type="execute_strategy", task_id="next", episode_id="NEXT",
            strategy_id="assignment", solver="highs", method={"name": "joint assignment",
                "steps": ["Keep the shared factory decision in one model.", "Verify assignment"]})
        return self.h.build_prediction_context(task, "NEXT", candidates=[candidate]), candidate

    def request(self, context=None, candidate=None):
        if context is None:
            context, candidate = self.context()
        return build_joint_strategy_outcome_request(context, [candidate], harness=self.h)

    def test_actual_publication_reaches_provider_without_replicating_facts(self):
        self.close_history()
        context, candidate = self.context()
        rows = context.paired_feedback["observation_facts"]["rows"]
        self.assertEqual(len(rows), 2)
        for row in rows:
            for omitted in ("problem_identity_digest", "action_id", "method_planned", "method_actual", "execution_status"):
                self.assertNotIn(omitted, row)
            self.assertNotIn("facts", row.get("implementation_observation") or {})
        before = json.dumps(context.to_dict(), sort_keys=True)
        evaluations = copy.deepcopy(self.closed["evaluations"])
        writes = self.h.store.conn.total_changes
        request = self.request(context, candidate)
        groups = request["prediction_context"].get("local_attempt_changes", {}).get("groups", [])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["executions_in_time_order"], [r.execution_id for r in self.executions])
        self.assertEqual(groups[0]["observed_changes"][0]["field"], "method")
        self.assertEqual([r["faithful_g_observed"] for r in groups[0]["observed_results"]], [1, 1])
        self.assertEqual(self.h.store.conn.total_changes, writes)
        self.assertEqual(json.dumps(context.to_dict(), sort_keys=True), before)
        self.assertEqual(self.closed["evaluations"], evaluations)
        self.assertEqual(same_task_comparisons(rows), [])
        self.h.plan_next({**self.task, "task_id": "next"}, "NEXT", candidates=[candidate.to_dict()])
        self.assertEqual(self.provider.requests[-1]["prediction_context"].get("local_attempt_changes", {}).get("groups", []), groups)
        with patch.dict("os.environ", {"OR_HARNESS_WM_ATTEMPT_CHANGES": "0"}):
            self.assertNotIn("local_attempt_changes", self.request(context, candidate)["prediction_context"])

    def test_different_task_versions_do_not_link(self):
        self.close_history(change_version=True)
        self.assertEqual(self.request()["prediction_context"].get("local_attempt_changes", {}).get("groups", []), [])

    def test_publication_cutoff_and_eviction_are_enforced_for_real_rows(self):
        self.close_history()
        context, candidate = self.context()
        self.assertEqual(len(self.request(context, candidate)["prediction_context"].get("local_attempt_changes", {}).get("groups", [])), 1)
        self.h.store.set_closeout_published("history", "E", False)
        self.assertEqual(self.request(context, candidate)["prediction_context"].get("local_attempt_changes", {}).get("groups", []), [])
        self.h.store.set_closeout_published("history", "E", True)
        original = context.created_at
        context.created_at = min(r["available_at"] for r in context.paired_feedback["observation_facts"]["rows"]) - 1
        self.assertEqual(self.request(context, candidate)["prediction_context"].get("local_attempt_changes", {}).get("groups", []), [])
        context.created_at = original
        self.h.store.conn.execute("DELETE FROM executions WHERE execution_id=?", (self.executions[0].execution_id,))
        self.assertEqual(self.request(context, candidate)["prediction_context"].get("local_attempt_changes", {}).get("groups", []), [])

    def test_missing_or_future_original_evaluation_is_not_reconstructed(self):
        self.close_history()
        context, candidate = self.context()
        row = context.paired_feedback["observation_facts"]["rows"][0]
        key = "strategy_evaluation|" + row["evaluation_id"]
        raw = self.h.store.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()[0]
        data = self.h.store.loads(raw)
        data["created_at"] = context.created_at + 1
        self.h.store.conn.execute("UPDATE meta SET value=? WHERE key=?", (self.h.store.dumps(data), key))
        self.assertEqual(self.request(context, candidate)["prediction_context"].get("local_attempt_changes", {}).get("groups", []), [])
        self.h.store.conn.execute("DELETE FROM meta WHERE key=?", (key,))
        self.assertEqual(self.request(context, candidate)["prediction_context"].get("local_attempt_changes", {}).get("groups", []), [])
