"""Prompt delivery and semantic boundaries, not evidence of model compliance."""
import copy
import hashlib
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from scripts.export_wm_reasoning_prompts import runtime_source_hash
from or_harness.world_model import strategy_prediction as strategy
from or_harness.world_model.conditions import digest
from or_harness.world_model.context import PredictionContext, JointProblemRepresentation
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model.request_budget import strip_request_diagnostics
from or_harness.world_model.planner import PlanLimits, score_strategy_outcome_predictions
from test_build73_joint import content

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "docs/world_model/mechanism_reasoning/prompts"
VARIANTS = {"single": {"prediction_protocol":"wm-so/1"},
            "joint-array": {"prediction_protocol":"wm-so-joint/1"},
            "joint-keyed": {"prediction_protocol":"wm-so-joint/1","response_wire_format":"wm-so-joint-keyed/1"}}


def assert_mechanism_guidance(case, prompt):
    guidance=prompt.split("COUNTERFACTUAL REASONING\n",1)[1].split("OUTPUT RULES",1)[0]
    stages=re.findall(r"(?m)^[1-5]\. ([^.]+)\. (.*)$",guidance)
    case.assertEqual([name for name,_ in stages],
                     ["Shared setting","Candidate mechanisms","Provisional coverage","High-value refinement","Consolidate"])
    coverage=stages[2][1]
    for signal in ("G","C","R","H+"):
        case.assertIn(signal,coverage)
    case.assertIn("EVERY candidate",coverage)
    case.assertIn("internal reasoning and final output",prompt)
    # Check a few independent boundaries rather than snapshotting whole prose.
    for concept in ("predictive information gain","local derivations","material predictive uncertainty",
                    "without new evidence","upper bound, not a target","existing contract"):
        case.assertIn(concept,guidance)
    case.assertIn("Output forecasts only. Exclude concrete solutions",prompt)
    case.assertNotIn("COST REASONING (four steps",prompt)
    case.assertNotIn("IMPLEMENTATION R REASONING: (1)",prompt)


class TestMechanismReasoning(unittest.TestCase):
    def test_exported_system_prompts_match_actual_dispatch_and_version_hashes(self):
        manifest=json.loads((PROMPTS/"manifest.json").read_text())
        for variant,request in VARIANTS.items():
            with self.subTest(variant=variant):
                prompt=strategy.system_prompt_for_request(request)
                info=manifest["versions"]["C"]["variants"][variant]
                self.assertEqual(prompt,(PROMPTS/info["file"]).read_text())
                self.assertEqual(info["chars"],len(prompt))
                self.assertEqual(info["text_sha256"],hashlib.sha256(prompt.encode()).hexdigest())
                self.assertEqual(info["prompt_version"],request["prediction_protocol"]+":"+digest(prompt))
                self.assertNotEqual(info["prompt_version"],manifest["versions"]["B"]["variants"][variant]["prompt_version"])
                self.assertLess(len(prompt),manifest["versions"]["B"]["variants"][variant]["chars"])
                assert_mechanism_guidance(self,prompt)

    def test_only_prompt_assignments_change_in_runtime_module(self):
        manifest=json.loads((PROMPTS/"manifest.json").read_text())
        source=(ROOT/"src/or_harness/world_model/strategy_prediction.py").read_text()
        self.assertEqual(runtime_source_hash(source),manifest["versions"]["B"]["runtime_source_sha256"])

    def test_definitions_hplus_calibration_and_wire_instructions_remain_exact(self):
        old=(PROMPTS/"B.single.txt").read_text()
        new=strategy.STRATEGY_OUTCOME_SYSTEM_PROMPT
        # Exclude only the rewritten G/C/R reasoning paragraphs. These spans
        # cover the full formal conditions, output fields and history guidance.
        spans=[("1. Respond with EXACTLY ONE raw JSON object","- benefit:"),
               ("- benefit:","Forecast original-task completion"),
               ("A modelling premise that misrepresents","- cost:"),
               ("- cost:","  COST REASONING"),
               ("  DO NOT predict `latency_s`","- risk:"),
               ("- risk:","  IMPLEMENTATION R REASONING"),
               ("  CANDIDATE COMPLEXITY AND TIMEOUT:","- uncertainty:"),
               ("- uncertainty:",None)]
        for start,end in spans:
            with self.subTest(region=start):
                original=old[old.index(start):old.index(end)] if end else old[old.index(start):]
                if end=="Forecast original-task completion":
                    actual=new[new.index(start):new.index("Assess faithful representation")]
                else:
                    actual=new[new.index(start):new.index(end)] if end else new[new.index(start):]
                self.assertEqual(actual,original)
        for variant,constant in (("joint-array",strategy.JOINT_OUTPUT_FORMAT_INSTRUCTIONS),
                                  ("joint-keyed",strategy.JOINT_KEYED_OUTPUT_FORMAT_INSTRUCTIONS)):
            self.assertEqual((PROMPTS/f"B.{variant}.txt").read_text().split("JOINT COMPARISON:",1)[0],constant)


if __name__=="__main__":
    unittest.main()
