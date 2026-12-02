"""Dynamic sequential-attempt facts without persistent execution relations."""
import copy
import json
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.world_model.actions import ActionRecord
from or_harness.world_model.contracts import CandidateRef, FAITHFUL_G_CONVENTION, StrategyOutcomePrediction
from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation, _put_evaluation
from or_harness.world_model.history_retrieval import local_attempt_changes
from or_harness.world_model.strategy_prediction import build_joint_strategy_outcome_request
from test_stage_e_history_retrieval import _history, _pool_row, _g_evaluation


class TestAttemptChanges(HarnessTestCase):
    def setUp(self):
        super().setUp()
        self.h = ORHarness(self.home)
        self.addCleanup(self.h.close)
        self.candidate = CandidateRef(action_type="execute_strategy", strategy_id="S04", solver="highs",
            task_id="current", method={"name": "model", "steps": ["solve"]})
        self.pairs = []
        for index, solver in enumerate(("highs", "pulp", "ortools", "highs")):
            record = self.make_record(execution_id="ex" + str(index), task_id="history", solver={"name": solver})
            record.task_text_digest = "same-original-input"
            record.action_id = "ac" + str(index)
            self.h.bank.append(record)
            self.h.actions._insert(ActionRecord(action_id=record.action_id, action_type="execute_strategy",
                task_id="history", episode_id="old", started_at=100 + index * 10, ended_at=101 + index * 10,
                status="completed", linked_execution_id=record.execution_id))
            self.pairs.append({"task_id": "history", "episode_id": "old", "evaluation_id": "ev" + str(index),
                "prediction_id": "sp" + str(index),
                "available_at": 200, "problem_identity_digest": "same-original-version",
                "action_id": record.action_id, "execution_ids": [record.execution_id], "scope": "attempt",
                "execution_conditions": {"execution_id": record.execution_id,
                    "comparison_key": {"solver": solver, "config": {"time_limit_s": 10 + index}}},
                "method_planned": {"name": "model", "steps": ["solve and verify"]},
                "benefit": {**FAITHFUL_G_CONVENTION, "observed": index % 2},
                "execution_status": "error" if index == 0 else "optimal"})
            # Unit fixtures retain the original prediction/evaluation association;
            # the production-chain tests below use actual closeout projections.
            pair = self.pairs[-1]
            prediction = StrategyOutcomePrediction(prediction_id=pair["prediction_id"], candidate=CandidateRef(
                action_type="execute_strategy", strategy_id="S04", solver=solver,
                task_id="history", episode_id="old", method=pair["method_planned"]))
            prediction.trace.created_at = 90
            prediction.trace.model_info.update(problem_identity_digest=pair["problem_identity_digest"],
                                               bound_action_id=record.action_id)
            self.h.strategy_predictions._save(prediction)
            _put_evaluation(self.h.store, StrategyPredictionEvaluation(
                evaluation_id=pair["evaluation_id"], prediction_id=prediction.prediction_id,
                task_id="history", episode_id="old", created_at=199,
                benefit={"execution_conditions": pair["execution_conditions"]},
                execution_status=pair["execution_status"]))
        self.h.store.put_closeout_registry("history", "old", closed_at=200, terminal_state="completed",
            evaluation_ids=[p["evaluation_id"] for p in self.pairs], published=True)
        self.context = self.h.build_prediction_context({"task_id": "current", "family": "f", "text": "task"},
                                                       "E", candidates=[self.candidate])
        self.context.paired_feedback = {"published_at": 200, "observation_facts": {
            "version": "wm-observation-facts/1", "rows": self.pairs}}
        self.context.history_retrieval = _history([_pool_row("ex1", "history", evaluation=_g_evaluation())],
                                                  candidate=self.candidate)
        self.views = [{"g_candidate_evidence": {"cases": [{"execution_id": "ex1", "similarity": {"overall": 2}}]}}]

    def test_adjacent_changes_are_factual_and_cause_and_inheritance_unknown(self):
        changes = local_attempt_changes(self.h, self.context, self.views, limit=3)
        self.assertEqual(len(changes["groups"]), 2)
        first = changes["groups"][0]
        self.assertEqual(first["executions_in_time_order"], ["ex0", "ex1"])
        self.assertEqual(first["observed_changes"][0], {"field": "solver_interface", "from": "highs", "to": "pulp"})
        self.assertEqual(first["supported_change_cause"], "unknown")
        self.assertEqual(first["inherited_state"], "unknown")
        self.assertEqual(first["observed_results"][0]["execution_status"], "error")
        self.assertIn("Sequential attempts", changes["limitations"])
        self.assertEqual(len(local_attempt_changes(self.h, self.context, self.views, limit=1)["groups"]), 1)

    def test_version_episode_future_and_unpublished_facts_are_not_joined(self):
        for field, value in (("problem_identity_digest", "another-version"), ("episode_id", "another-episode"),
                             ("available_at", self.context.created_at + 1)):
            with self.subTest(field=field):
                original = copy.deepcopy(self.pairs)
                for index in (0, 2):
                    self.pairs[index][field] = value
                self.assertEqual(local_attempt_changes(self.h, self.context, self.views)["groups"], [])
                self.pairs[:] = original
        self.h.store.set_closeout_published("history", "old", False)
        self.assertEqual(local_attempt_changes(self.h, self.context, self.views)["groups"], [])

    def test_expired_middle_does_not_bridge_or_retain_evidence(self):
        self.h.store.conn.execute("DELETE FROM executions WHERE execution_id='ex1'")
        self.assertEqual(local_attempt_changes(self.h, self.context, self.views)["groups"], [])
        self.assertIsNone(self.h.bank.get("ex1"))

    def test_existing_explicit_correction_view_is_not_duplicated(self):
        self.pairs[0]["implementation_observation"] = {"facts": [{"corrections": [{"retry_action_id": "ac1"}]}]}
        changes = local_attempt_changes(self.h, self.context, self.views)
        self.assertEqual([g["executions_in_time_order"] for g in changes["groups"]], [["ex1", "ex2"]])

    def test_legacy_labels_do_not_become_faithful_g_or_current_r(self):
        self.pairs[0]["benefit"] = {"metric": "old_acceptance", "observed": 1, "observation_rule_version": "old"}
        self.pairs[0]["risk_actual"] = [{"event": "implementation_failure", "label": 1,
                                        "observation_rule_version": "legacy/event-classification"}]
        result = local_attempt_changes(self.h, self.context, self.views)["groups"][0]["observed_results"][0]
        self.assertIsNone(result["faithful_g_observed"])
        self.assertEqual(result["technical_events"], [])

    def test_joint_view_is_request_only_and_feature_can_be_disabled(self):
        before = json.dumps(self.context.to_dict(), sort_keys=True)
        writes = self.h.store.conn.total_changes
        with patch.dict("os.environ", {"OR_HARNESS_WM_ATTEMPT_CHANGES": "1"}):
            request = build_joint_strategy_outcome_request(self.context, [self.candidate, self.candidate], harness=self.h)
        self.assertEqual(len(request["prediction_context"]["local_attempt_changes"]["groups"]), 2)
        self.assertEqual(self.h.store.conn.total_changes, writes)
        self.assertEqual(before, json.dumps(self.context.to_dict(), sort_keys=True))
        self.assertNotIn("prev_execution", json.dumps(self.context.to_dict()))
        with patch.dict("os.environ", {"OR_HARNESS_WM_ATTEMPT_CHANGES": "0"}):
            disabled = build_joint_strategy_outcome_request(self.context, [self.candidate], harness=self.h)
        self.assertNotIn("local_attempt_changes", disabled["prediction_context"])
