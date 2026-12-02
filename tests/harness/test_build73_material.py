"""Request-local deduplication, signal selection, coverage and total budget."""
import copy
import json
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.world_model.contracts import CandidateRef, FAITHFUL_G_CONVENTION
from or_harness.world_model.strategy_prediction import (
    build_joint_strategy_outcome_request, candidate_request_projection,
    JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT,
)
from or_harness.world_model.request_budget import (
    deduplicate_joint_material, resolve_joint_material, measure_request,
)
from test_stage_e_history_retrieval import _history, _pool_row, _g_evaluation, _c_evaluation


class TestJointMaterial(HarnessTestCase):
    def setUp(self):
        super().setUp()
        self.env = patch.dict("os.environ", {"OR_EMBEDDING_BACKEND": "none",
            "OR_HARNESS_INPUT_BUDGET_TOKENS": "80000", "OR_HARNESS_HISTORY_POOL": "60"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.h = ORHarness(self.home)
        self.addCleanup(self.h.close)
        self.task = {"task_id": "current", "family": "assignment", "text": "ORIGINAL_TASK_ONCE"}
        self.candidates = [CandidateRef(action_type="execute_strategy", strategy_id="S04", solver=s,
            task_id="current", method={"name": "joint selection", "steps": ["select the same factory"]})
            for s in ("highs", "pulp", "ortools")]
        self.context = self.h.build_prediction_context(self.task, "E", candidates=self.candidates)
        pool = []
        for i in range(10):
            evaluation = {**_g_evaluation("ev" + str(i)), **_c_evaluation("ev" + str(i), values={
                "output_tokens": 100 + i, "tool_calls": 2, "remaining_latency_s": 3, "retries": 0})}
            pool.append(_pool_row("ex" + str(i), task_id="old" + str(i), evaluation=evaluation,
                task_excerpt="FACT_BODY_" + str(i) + "_" + "work " * 80))
        self.context.history_retrieval = _history(pool, candidate=self.candidates[0])

    def test_shared_background_fact_bodies_and_candidate_matches(self):
        request = build_joint_strategy_outcome_request(self.context, self.candidates)
        wire = json.dumps({k: v for k, v in request.items() if k not in ("request_size", "request_diagnostics")})
        self.assertEqual(wire.count("ORIGINAL_TASK_ONCE"), 1)
        self.assertTrue(request["shared_history"])
        self.assertGreater(request["request_size"]["joint_material"]["before_dedup_chars"],
                           request["request_size"]["joint_material"]["after_dedup_chars"])
        for row, candidate in zip(request["candidates"], self.candidates):
            view = candidate_request_projection(request, row["candidate_id"])["prediction_context"]
            direct = self.context.provider_view(g_candidate=candidate, g_convention=FAITHFUL_G_CONVENTION,
                                                apply_budgets=False)
            for signal in ("g_candidate_evidence", "cost_evidence", "implementation_r_evidence"):
                self.assertEqual(view[signal]["cases"], direct[signal]["cases"])
            self.assertEqual(view["implementation_r_evidence"]["solver_interface"], candidate.solver)
        self.assertNotIn("shared_history", json.dumps(self.context.to_dict()))

    def test_fact_equality_requires_signal_window_and_content(self):
        body = {"execution_id": "same", "scope": "candidate", "window": {"anchor": 1},
                "cost": {"output_tokens": 50}, "details": "distinct-window " * 50}
        request = {"prediction_context": {}, "candidates": []}
        for i in range(3):
            case = {**copy.deepcopy(body), "similarity": {"overall": i}}
            if i == 2:
                case["window"] = {"anchor": 2}
            request["candidates"].append({"candidate_id": str(i), "prediction_context": {
                "cost_evidence": {"cases": [case]},
                "g_candidate_evidence": {"cases": [copy.deepcopy(case)]}}})
        deduplicate_joint_material(request)
        first, second, third = request["candidates"]
        c_ref = first["prediction_context"]["cost_evidence"]["cases"][0]["history_ref"]
        self.assertEqual(c_ref, second["prediction_context"]["cost_evidence"]["cases"][0]["history_ref"])
        self.assertNotEqual(c_ref, first["prediction_context"]["g_candidate_evidence"]["cases"][0]["history_ref"])
        self.assertNotIn("history_ref", third["prediction_context"]["cost_evidence"]["cases"][0])
        self.assertEqual(resolve_joint_material(second["prediction_context"], request["shared_history"])[
            "cost_evidence"]["cases"][0]["similarity"]["overall"], 1)

    def test_joint_ceiling_reports_delivery_and_preserves_all_references(self):
        with patch.dict("os.environ", {"OR_HARNESS_GCR_EVIDENCE_CHARS": "10000"}):
            request = build_joint_strategy_outcome_request(self.context, self.candidates)
        audit = request["request_size"]["joint_material"]
        self.assertTrue(request["request_size"]["sendable"])
        self.assertTrue(any(stage["stage"] == "joint_gcr_ceiling" for stage in request["request_size"]["trimming"]))
        self.assertNotEqual(audit["selected"], audit["delivered"])
        self.assertLessEqual(measure_request(request, JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT)["tokens"],
                             request["request_size"]["bound_tokens"])
        for row in request["candidates"]:
            view = candidate_request_projection(request, row["candidate_id"])["prediction_context"]
            for signal, count in audit["delivered"][row["candidate_id"]].items():
                self.assertEqual(len(view[signal]["cases"]), count)
            # A low budget may exhaust cases, but counts and per-signal omissions
            # are explicit; the full candidate and constraints survive intact.
            self.assertEqual(row["candidate"], self.candidates[int(row["candidate_id"].split("_")[1])].to_dict())

    def test_paired_feedback_display_cap_does_not_gate_signal_selection(self):
        with patch("or_harness.world_model.episode_closeout._paired_feedback_max_pairs", return_value=1):
            request = build_joint_strategy_outcome_request(self.context, self.candidates)
        for row in request["candidates"]:
            view = candidate_request_projection(request, row["candidate_id"])["prediction_context"]
            self.assertEqual(len(view["cost_evidence"]["cases"]), 10)
            self.assertEqual(len(view["g_candidate_evidence"]["cases"]), 10)

    def test_full_budget_protects_candidates_and_reserves_output(self):
        with patch.dict("os.environ", {"OR_HARNESS_INPUT_BUDGET_TOKENS": "24000",
                                        "OR_HARNESS_GCR_EVIDENCE_CHARS": "1000000"}):
            request = build_joint_strategy_outcome_request(self.context, self.candidates)
        size = request["request_size"]
        self.assertEqual(size["budget"]["candidate_count"], 3)
        self.assertEqual(size["budget"]["reserved_output_tokens"], 8192)
        self.assertEqual(size["bound_tokens"], 24000 - 8192)
        self.assertEqual(size["tokens"], measure_request(request, JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT)["tokens"])
        for row in request["candidates"]:
            candidate_request_projection(request, row["candidate_id"])
        self.assertEqual(len(request["candidates"]), 3)
        if size["sendable"]:
            self.assertLessEqual(size["tokens"], size["bound_tokens"])
        else:
            self.assertGreater(size["tokens"], size["bound_tokens"])
