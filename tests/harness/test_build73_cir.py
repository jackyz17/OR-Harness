"""Original-task CIR workflow and honest structural classification."""
import copy
import json
from pathlib import Path

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.core.schema import ProblemProfile, group_key, problem_class
from or_harness.profiling.profiler import profile_task
from or_harness.world_model.strategy_prediction import build_strategy_outcome_request
from or_harness.world_model.contracts import CandidateRef


def task_with_domains(*domains, linearity="linear", indexes=None):
    return {"task_id": "cir-task", "family": "allocation", "text": "Original requirements",
            "spec": {"linearity": linearity}, "coupling": {
                "decisions": [{"name": "decision_" + str(i), "indexes": indexes or [],
                               "attrs": {"domain": d} if d is not None else {}}
                              for i, d in enumerate(domains)]}}


class TestBuild73CIR(HarnessTestCase):
    def test_classification_requires_complete_supported_domains_and_linearity(self):
        for domains, linearity, expected in [
            (("continuous", "real"), "linear", "pure_lp"),
            (("integer", None), "linear", "milp"),
            (("boolean", "continuous"), "linear", "milp"),
            (("continuous", None), "linear", "unknown"),
            (("continuous", "unknown"), "linear", "unknown"),
            (("continuous", "unrecognised"), "linear", "unknown"),
            (("integer",), "nonlinear", "unknown"),
            (("continuous",), "nonlinear", "unknown"),
            (("binary",), None, "unknown"),
        ]:
            with self.subTest(domains=domains, linearity=linearity):
                self.assertEqual(profile_task(task_with_domains(*domains, linearity=linearity)).problem_class,
                                 expected)

    def test_network_and_time_precedence_and_blank_task(self):
        for indexes, expected in [(["arc"], "network"), (["period"], "scheduling"),
                                  (["arc", "period"], "mixed")]:
            self.assertEqual(profile_task(task_with_domains(None, indexes=indexes)).problem_class, expected)
        self.assertEqual(profile_task({"task_id": "T", "family": "f", "text": "unknown"}).problem_class,
                         "unknown")

    def test_legacy_variable_count_is_not_domain_or_linearity(self):
        for scale in ({"n_vars": 12}, {"n_int_vars": 0}, {"n_int_vars": 5}):
            self.assertEqual(problem_class(ProblemProfile(problem_id="T", family="f", scale_features=scale)),
                             "unknown")
        # Previously stored classes remain authoritative and old records readable.
        stored = ProblemProfile.from_dict({"problem_id": "T", "family": "f", "problem_class": "pure_lp"})
        self.assertEqual(problem_class(stored), "pure_lp")

    def test_host_task_can_be_enriched_and_reused_without_changing_original(self):
        original = {"task_id": "cir-task", "family": "allocation", "text": "Original requirements",
                    "spec": {"linearity": "linear"}}
        path = Path(self.home) / "task.json"
        path.write_text(json.dumps(original))  # host prepares it first
        task = json.loads(path.read_text())
        task["coupling"] = task_with_domains("integer", indexes=["product"])["coupling"]
        task["coupling"]["decisions"][0]["attrs"]["private_marker"] = "CIR_ONLY_BODY"
        path.write_text(json.dumps(task))
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        effective = json.loads(path.read_text())
        before = copy.deepcopy(effective)
        profile = h.profile(effective)
        recall = h.recall(effective)
        self.assertEqual(recall["profile"], profile.to_dict())
        context = h.build_prediction_context(effective, "E", candidates=[
            CandidateRef.from_dict({"action_type": "execute_strategy", "strategy_id": "S", "method": {"name": "linear model",
                "steps": ["model and verify"]}, "solver": "highs"})])
        candidate = CandidateRef.from_dict({"action_type": "execute_strategy", "task_id": "cir-task", "strategy_id": "S", "solver": "highs"})
        request = build_strategy_outcome_request(context, candidate)
        self.assertEqual(group_key(profile), group_key(ProblemProfile.from_dict(context.joint.profile)))
        plan = h.plan_next(effective, "E", candidates=[{
            "name": "linear model", "steps": ["model and verify"], "solver": "highs"}])
        plan_context = h.get_prediction_context(plan["prediction_context_id"])
        self.assertEqual(group_key(profile), group_key(ProblemProfile.from_dict(plan_context.joint.profile)))
        self.assertNotIn("CIR_ONLY_BODY", json.dumps(request))
        self.assertNotIn("cir", request["prediction_context"]["joint_problem"])
        self.assertEqual(effective, before)
        self.assertEqual({key: effective[key] for key in original}, original)
