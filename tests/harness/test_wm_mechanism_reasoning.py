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

    def test_replay_two_by_two_preserves_user_candidates_and_provider_settings(self):
        from wm_replay.fixed_request import vary
        from wm_replay.transport import parse
        for count,mode,variant in ((1,"json_object","single"),(2,"json_object","joint-array"),(3,"json_schema","joint-keyed")):
            with self.subTest(variant=variant), patch.dict("os.environ",{
                "OR_WM_RESPONSE_FORMAT":mode,"OR_WM_NO_RESPONSE_FORMAT":"",
                "OR_WM_ENABLE_THINKING":"1","OR_WM_THINKING_TOKEN_BUDGET":"2048"}):
                provider=HttpChatProvider("https://synthetic.invalid/v1","Qwen3.8-27B","",max_output_tokens=12288)
                context=PredictionContext(context_id="mechanism",task_id="mechanism-task",task_digest="frozen-task",snapshot_id="snapshot",
                    joint=JointProblemRepresentation("mechanism-task","Frozen artificial problem."))
                candidates=[CandidateRef(action_type="execute_strategy",task_id="mechanism-task",strategy_id="s"+str(i),
                    solver=solver,method={"name":"preserve constraints","steps":["formulate","solve","check"]})
                    for i,solver in enumerate(("highs","ortools","scip")[:count])]
                request=(strategy.build_strategy_outcome_request(context,candidates[0],provider=provider) if count==1 else
                         strategy.build_joint_strategy_outcome_request(context,candidates,provider=provider))
                body=provider.budget_payload(strip_request_diagnostics(request),strategy.system_prompt_for_request(request))
                frozen=copy.deepcopy(body)
                if count==1:
                    payload=content(request["benefit_convention"])
                    payload["risk"]={"events":[{"event":"implementation_failure","probability":.2}]}
                else:
                    rows=[{"candidate_id":r["candidate_id"],"candidate_digest":r["candidate_digest"],
                        **content(r["benefit_convention"]),"risk":{"events":[{"event":"implementation_failure","probability":.2}]}}
                        for r in request["candidates"]]
                    payload={"predictions":({r["candidate_id"]:{k:v for k,v in r.items() if k!="candidate_id"} for r in rows}
                                             if mode=="json_schema" else rows)}
                scores=[]
                for version,budget in (("B",2048),("C",2048),("B",4096),("C",4096)):
                    changed=vary(body,{"system_prompt":f"{version}.{variant}.txt","thinking_token_budget":budget},PROMPTS)
                    self.assertEqual(changed["messages"][1],frozen["messages"][1])
                    self.assertEqual({k:v for k,v in changed.items() if k not in ("messages","thinking_token_budget")},
                                     {k:v for k,v in frozen.items() if k not in ("messages","thinking_token_budget")})
                    self.assertEqual(changed["thinking_token_budget"],budget)
                    predictions=parse({"choices":[{"message":{"content":json.dumps(payload)}}]},json.loads(changed["messages"][1]["content"]))
                    self.assertTrue(all(p.status=="valid" for p in predictions))
                    utilities=[s.utility for s in score_strategy_outcome_predictions(predictions,PlanLimits())]
                    self.assertTrue(all(value is not None for value in utilities))
                    scores.append(utilities)
                self.assertTrue(all(s==scores[0] for s in scores))
                self.assertEqual(body,frozen)


if __name__=="__main__":
    unittest.main()
