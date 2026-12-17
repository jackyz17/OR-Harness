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

EXPECTED_D2G_RAW_SHA256 = "2d9d2089732a5d0fd5f6cc5d5fbddb1d67872eee616947d376f4e28eb6f4e531"
EXPECTED_D2G_CANONICAL_JSON_SHA256 = "f9b47adfc376f8f538c96ce7a23de3df86bebb0c8cb9c87069926195246ef58e"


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
        "capability_gain.decision",
    ):
        case.assertIn(boundary, prompt)


class TestMechanismReasoning(unittest.TestCase):
    def test_semantic_readings_remain_hplus_opportunities_in_all_formats(self):
        for variant, request in VARIANTS.items():
            with self.subTest(variant=variant):
                prompt = strategy.system_prompt_for_request(request)
                hplus = prompt.split("2. STATE THE LEARNING HYPOTHESIS.", 1)[1].split(
                    "3. CHECK THE ACTUAL KNOWLEDGE GAP.", 1)[0]
                for cue in (
                    "assess the reusable interpretation separately",
                    "per-unit from one-time charges",
                    "divisible quantities versus whole packages",
                    "daily versus aggregate limits",
                    "capacity immediately after purchase versus at period end",
                    "implication versus mutual exclusion",
                    "ordered priorities versus a weighted objective",
                    "how this candidate could check it",
                    "A solver optimum alone cannot validate a reading",
                    "Ambiguity alone does not warrant 1",
                ):
                    self.assertIn(cue, hplus)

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
