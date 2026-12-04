"""Attempt Changes keep whole contrasts and soft-protect the best group."""
import copy
import json
import unittest
from unittest.mock import patch

from or_harness.world_model.request_budget import (
    deduplicate_joint_material, enforce_full_request_budget, resolve_joint_material,
    measure_request, trim_evidence_block,
)


def changes():
    return {"version": "wm-attempt-changes/1", "limit": 3, "groups": [
        {"id": i, "earlier_state": {"method": "earlier " * 90},
         "later_state": {"method": "later " * 90}, "observed_changes": ["change " * 90],
         "observed_results": [{"result": "observed " * 90}], "supported_change_cause": "unknown"}
        for i in range(3)]}


def request(joint=False, background=True):
    context = {"joint_problem": {"text": "Original task stays intact"},
        "execution_constraints": {"required": "unchanged"}, "local_attempt_changes": changes()}
    if background:
        context["harness_capability"] = {"notes": ["optional " * 2000]}
        context["g_candidate_evidence"] = {"cases": [
            {"execution_id": "ex" + str(i), "task_id": "old" + str(i), "note": "history " * 600}
            for i in range(6)]}
    result = {"prediction_context": context, "candidate": {"solver": "ortools", "method": {"steps": ["model", "solve"]}}}
    if joint:
        result["request_kind"] = "joint_strategy_outcome_prediction"
        result["candidates"] = [{"candidate_id": "c" + str(i), "candidate": copy.deepcopy(result["candidate"]),
            "prediction_context": {"g_candidate_evidence": copy.deepcopy(context.get("g_candidate_evidence") or {})}}
            for i in range(2)]
        context.pop("g_candidate_evidence", None)
        result.pop("candidate")
        deduplicate_joint_material(result)
    return result


class TestCandidateRetryBudget(unittest.TestCase):
    def test_ample_and_shared_gcr_pressure_preserve_best_whole_group(self):
        for joint in (False, True):
            for chars, expected in ((100000, 3), (7500, 1)):
                with self.subTest(joint=joint, ceiling=chars), patch.dict("os.environ", {
                    "OR_HARNESS_GCR_EVIDENCE_CHARS": str(chars), "OR_HARNESS_INPUT_BUDGET_TOKENS": "64000"}):
                    req = request(joint)
                    core = copy.deepcopy(req["prediction_context"]["joint_problem"])
                    audit = enforce_full_request_budget(req, "system")
                    groups = req["prediction_context"].get("local_attempt_changes", {}).get("groups", [])
                    self.assertEqual(groups, changes()["groups"][:expected])
                    self.assertTrue(audit["sendable"])
                    self.assertEqual(req["prediction_context"]["joint_problem"], core)
                    report = audit["attempt_changes"]
                    self.assertEqual(report["n_groups_selected"], 3)
                    self.assertEqual(report["n_groups_delivered"], expected)
                    self.assertEqual(report["n_groups_removed_by_budget"], 3 - expected)
                    self.assertIsNone(report["last_group_removal_reason"])
                    self.assertGreaterEqual(report["before_chars"], report["after_chars"])
                    if joint:
                        resolve_joint_material(req, req["shared_history"])
                        self.assertNotIn('"history_ref"', json.dumps(resolve_joint_material(req["candidates"], req["shared_history"])))

    def test_total_pressure_trims_other_material_before_last_group(self):
        for joint in (False, True):
            with self.subTest(joint=joint), patch.dict("os.environ", {
                "OR_HARNESS_GCR_EVIDENCE_CHARS": "100000", "OR_HARNESS_INPUT_BUDGET_TOKENS": "10500"}):
                req = request(joint)
                audit = enforce_full_request_budget(req, "system")
                groups = req["prediction_context"].get("local_attempt_changes", {}).get("groups", [])
                self.assertEqual(groups, changes()["groups"][:1])
                self.assertTrue(audit["sendable"])
                self.assertLessEqual(measure_request(req, "system")["tokens"], audit["bound_tokens"])
                self.assertEqual(audit["budget"]["reserved_output_tokens"], 8192)

    def test_extreme_hard_limit_removes_last_group_with_reason(self):
        for joint in (False, True):
            with self.subTest(joint=joint), patch.dict("os.environ", {
                "OR_HARNESS_GCR_EVIDENCE_CHARS": "100000", "OR_HARNESS_INPUT_BUDGET_TOKENS": "8500"}):
                req = request(joint, background=False)
                audit = enforce_full_request_budget(req, "system")
                self.assertNotIn("local_attempt_changes", req["prediction_context"])
                self.assertTrue(audit["sendable"])
                self.assertEqual(audit["attempt_changes"]["n_groups_removed_by_budget"], 3)
                self.assertEqual(audit["attempt_changes"]["last_group_removal_reason"],
                                 "hard_input_limit_after_other_material_reduced")

    def test_hard_core_refusal_and_group_trimmer_never_shortens_fields(self):
        block = changes()
        size = len(json.dumps(block, separators=(",", ":")))
        trimmed, _ = trim_evidence_block(block, size // 2, kind="local_attempt_changes")
        self.assertEqual(trimmed["groups"], block["groups"][:len(trimmed["groups"])])
        with patch.dict("os.environ", {"OR_HARNESS_INPUT_BUDGET_TOKENS": "8300"}):
            req = request(False, background=False)
            req["prediction_context"]["joint_problem"]["text"] = "protected " * 1000
            audit = enforce_full_request_budget(req, "system")
            self.assertFalse(audit["sendable"])
            self.assertEqual(req["prediction_context"]["joint_problem"]["text"], "protected " * 1000)
