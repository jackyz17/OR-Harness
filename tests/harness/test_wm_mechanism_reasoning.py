"""Prompt delivery and semantic boundaries for the D.2-G counterfactual world model."""
import hashlib
import json
from pathlib import Path
import unittest

from scripts.export_wm_reasoning_prompts import BASELINES, git_source, prompts_for_source
from or_harness.world_model import strategy_prediction as strategy
from or_harness.world_model.conditions import digest

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {
    "single": {"prediction_protocol": "wm-so/1"},
    "joint-array": {"prediction_protocol": "wm-so-joint/1"},
    "joint-keyed": {
        "prediction_protocol": "wm-so-joint/1",
        "response_wire_format": "wm-so-joint-keyed/1",
    },
}

EXPECTED_D2G_RAW_SHA256 = "44a02a38d331e759db63fbd81a45b6df32e7aabdabe9952f0cc711f768981f80"
EXPECTED_D2G_CANONICAL_JSON_SHA256 = "bc2887380df23314f6c4731e519cf1de4c3fe6ba3666d2518552997f2fbf2e06"


def assert_mechanism_guidance(case, prompt):
    """Verify the D.2-G counterfactual structure and key boundaries."""
    for heading in (
        "START WITH THE NEXT OBSERVATION",
        "MATHEMATICAL STOP RULE",
        "TWO EXAMPLES OF THE REQUIRED ABSTRACTION",
        "USING THE TWO MEMORY LAYERS",
        "FORECAST DEFINITIONS AND FIELD RULES",
        "FINAL RESPONSE |",
    ):
        case.assertIn(heading, prompt)
    for boundary in (
        "1. Freeze the common state once.",
        "2. Locate the change.",
        "3. Forecast the end of the window.",
        "4. Read the same forecast under four conditions.",
        "Do not derive the instance's decision values, optimum, numerical witness or certificate",
        "Finish when the remaining work belongs to the Agent. The thinking budget is a ceiling.",
        "execution_constraints.candidate_execution_policy",
        "wm-g-faithful/2",
        "cost_evidence.cases",
        "execution_constraints.host_wall_clock",
        "- capability_gain: object. Set decision to JSON number 0 or 1 in THIS SAME prediction",
    ):
        case.assertIn(boundary, prompt)


class TestMechanismReasoning(unittest.TestCase):
    def test_hplus_can_review_a_first_rule_without_assuming_publication(self):
        for variant, request in VARIANTS.items():
            with self.subTest(variant=variant):
                prompt = strategy.system_prompt_for_request(request)
                hplus = prompt.split("- capability_gain: object.", 1)[1].split(
                    "FINAL RESPONSE |", 1)[0]
                self.assertIn("Induction decides what to publish from actual results", hplus)
                self.assertIn("Assess the modelling choice separately from the solver choice", hplus)
                gap, decision = hplus.split("3. CHECK THE ACTUAL KNOWLEDGE GAP.", 1)[1].split(
                    "4. CHECK EVIDENCE AND DECIDE.", 1)
                self.assertIn("If the library is known to be empty, the proposed mechanism is uncovered", gap)
                self.assertIn("coverage is unknown outside this request", gap)
                self.assertIn("Lack of a comparison rule cannot justify 0", gap)
                self.assertIn("ordinary self-check can supply evidence", decision)
                self.assertIn("this candidate can reasonably test it", decision)
                self.assertIn("uncertainty about the result or eventual publication still calls for 1", decision)
                self.assertIn("the candidate cannot reasonably test it", decision)
                self.assertIn("empty library or missing review history is NEVER sufficient for 1", decision)

    def test_hplus_examples_and_feedback_in_all_formats(self):
        for variant, request in VARIANTS.items():
            with self.subTest(variant=variant):
                prompt = strategy.system_prompt_for_request(request)
                hplus = prompt.split("- capability_gain: object.", 1)[1].split(
                    "FINAL RESPONSE |", 1)[0]
                hypothesis = hplus.split("2. STATE THE LEARNING HYPOTHESIS.", 1)[1].split(
                    "3. CHECK THE ACTUAL KNOWLEDGE GAP.", 1)[0]
                for cue in (
                    "semantic disambiguation grounded in original task inputs",
                    "deriving a tight activation bound from resource rows",
                    "distinguishing per-unit from one-time charges",
                    "enumerating few opening subsets with residual transportation LPs",
                    "A consequential, testable interpretation or repair is not mere translation",
                    "checking peak use against the original requirement",
                    "An optimal status alone cannot test that reading",
                ):
                    self.assertIn(cue, hypothesis)
                feedback = hplus.split("CAPABILITY-GAIN FOLLOW-UP:", 1)[1]
                self.assertIn("Compare the frozen hypothesis, actual facts, supported conclusion", feedback)
                self.assertIn("An agent-supported substantive increment is positive", feedback)
                self.assertIn("An empty history or hplus_feedback does not establish rule coverage", feedback)

    def test_joint_keyed_prompt_matches_d2g_hashes_verbatim(self):
        prompt = strategy.system_prompt_for_request(VARIANTS["joint-keyed"])
        self.assertEqual(prompt, strategy.JOINT_KEYED_STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertEqual(
            hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            EXPECTED_D2G_RAW_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(json.dumps(prompt).encode("utf-8")).hexdigest(),
            EXPECTED_D2G_CANONICAL_JSON_SHA256,
        )
        self.assertEqual(digest(prompt), EXPECTED_D2G_CANONICAL_JSON_SHA256)

    def test_exported_system_prompts_match_actual_dispatch_and_version_hashes(self):
        source = (ROOT / "src/or_harness/world_model/strategy_prediction.py").read_text(encoding="utf-8")
        exported = prompts_for_source(source)
        for variant, request in VARIANTS.items():
            with self.subTest(variant=variant):
                prompt = strategy.system_prompt_for_request(request)
                self.assertEqual(prompt, exported[variant])
                assert_mechanism_guidance(self, prompt)
        # Exporter remains backward-compatible with historical baseline B.
        baseline_b = prompts_for_source(git_source(BASELINES["B"]))
        self.assertIn("JOINT OUTPUT FORMAT (wm-so-joint-keyed/1)", baseline_b["joint-keyed"])

    def test_single_and_joint_array_share_d2g_body_with_format_only_adaptation(self):
        keyed = strategy.system_prompt_for_request(VARIANTS["joint-keyed"])
        array = strategy.system_prompt_for_request(VARIANTS["joint-array"])
        single = strategy.system_prompt_for_request(VARIANTS["single"])
        self.assertEqual(
            keyed.split("FINAL RESPONSE |", 1)[0],
            array.split("FINAL RESPONSE |", 1)[0],
        )
        self.assertEqual(
            keyed.split("START WITH THE NEXT OBSERVATION", 1)[1].split("FINAL RESPONSE |", 1)[0],
            single.split("START WITH THE NEXT OBSERVATION", 1)[1].split("FINAL RESPONSE |", 1)[0],
        )
        self.assertIn("FINAL RESPONSE | wm-so-joint-keyed/1", keyed)
        self.assertIn("FINAL RESPONSE | wm-so-joint/1", array)
        self.assertIn("FINAL RESPONSE | wm-so/1", single)


if __name__ == "__main__":
    unittest.main()
