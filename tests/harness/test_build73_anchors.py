"""Opt-in descriptive anchors use only frozen, same-rule observations."""
import copy
import json
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.world_model.contracts import (
    CandidateRef, COST_SYSTEM_WINDOW_VERSION, COST_CANDIDATE_SCOPE, R_OBSERVATION_VERSION,
)
from or_harness.world_model.history_retrieval import (
    local_cost_anchor_aux, historical_probability_interval, refresh_c_history_coverage,
)
from or_harness.world_model.strategy_prediction import (
    build_joint_strategy_outcome_request, build_strategy_outcome_request, candidate_request_projection,
)
from test_stage_e_history_retrieval import _history, _pool_row, _c_evaluation


class TestNumericalAnchors(HarnessTestCase):
    def test_local_mean_is_not_median_and_windows_deduplicate(self):
        cases = [{"evaluation_id": "ev" + str(i), "grade": "strict", "scope": COST_CANDIDATE_SCOPE,
                  "window_coverage": "complete", "observation_rule_version": COST_SYSTEM_WINDOW_VERSION,
                  "cost": {"output_tokens": v}} for i, v in enumerate([0, 0, 90])]
        cases.append(copy.deepcopy(cases[-1]))
        cases.append({**cases[-1], "evaluation_id": "partial", "window_coverage": "partial"})
        block = {"observation_rule_version": COST_SYSTEM_WINDOW_VERSION, "cases": cases}
        aux = local_cost_anchor_aux(block)
        self.assertEqual(aux["by_comparability"]["strict"]["output_tokens"], {"n_observations": 3, "mean": 30})
        self.assertNotIn("tool_calls", aux["by_comparability"]["strict"])
        block["numerical_anchor_aux"] = aux
        block["cases"] = cases[:2]
        refresh_c_history_coverage(block)
        self.assertEqual(block["numerical_anchor_aux"]["by_comparability"]["strict"]["output_tokens"]["mean"], 0)

    def test_wilson_known_counts_and_small_support(self):
        for positive, absent, expected in [(0, 10, (0, .277533)), (1, 0, (.206549, 1)),
                                           (50, 50, (.403832, .596168))]:
            interval = historical_probability_interval({"occurred": positive, "not_occurred": absent,
                                                       "unknown": 1000})
            self.assertEqual(interval["n_known_labels"], positive + absent)
            for value, target in zip(interval["interval"], expected):
                self.assertAlmostEqual(value, target, places=6)
        for counts in ({"occurred": 0, "not_occurred": 0}, {"occurred": True, "not_occurred": 3},
                       {"occurred": 1, "not_occurred": 2, "n_known_labels": 5}):
            self.assertIsNone(historical_probability_interval(counts))

    def test_feature_is_independent_of_joint_mode_and_frozen_input_unchanged(self):
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        task = {"task_id": "current", "family": "assignment", "text": "Original task"}
        candidate = CandidateRef(action_type="execute_strategy", strategy_id="S04", solver="highs",
                                 task_id="current", method={"name": "model", "steps": ["solve"]})
        context = h.build_prediction_context(task, "E", candidates=[candidate])
        interface = {"observation_rule_version": R_OBSERVATION_VERSION, "occurred": 1, "not_occurred": 2,
                     "unknown": 7, "n_known_labels": 3, "support": "insufficient_evidence"}
        context.history_retrieval = _history([_pool_row(evaluation=_c_evaluation(values={"output_tokens": 123}))],
            candidate=candidate, r={"events": {"timeout": {"occurred": 0, "not_occurred": 3}},
                                  "solver_interface_base_rates": {"highs": interface}})
        before = json.dumps(context.to_dict(), sort_keys=True)
        with patch.dict("os.environ", {"OR_HARNESS_WM_NUMERICAL_ANCHORS": "0"}):
            disabled = build_strategy_outcome_request(context, candidate)
        self.assertNotIn("experimental_features", disabled)
        with patch.dict("os.environ", {"OR_HARNESS_WM_NUMERICAL_ANCHORS": "1"}):
            single = build_strategy_outcome_request(context, candidate)
            joint = build_joint_strategy_outcome_request(context, [candidate])
        for request, view in [(single, single["prediction_context"]),
                              (joint, candidate_request_projection(joint, "candidate_0")["prediction_context"])]:
            self.assertIn("numerical_anchors", request["experimental_features"])
            self.assertIn("numerical_anchor_aux", view["cost_evidence"])
            entry = view["implementation_r_evidence"]["solver_interface_base_rate"]
            self.assertEqual(entry["historical_probability_interval"]["n_known_labels"], 3)
            self.assertEqual(entry["support"], "insufficient_evidence")
        self.assertEqual(before, json.dumps(context.to_dict(), sort_keys=True))
