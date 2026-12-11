"""Phase 1.2 delivery at the provider boundary, without external calls."""
import copy
import json
import os
import unittest
from collections import UserDict
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.world_model import conditional_history as history, request_budget as budget
from or_harness.world_model.contracts import CandidateRef, FAITHFUL_G_CONVENTION
from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model.strategy_prediction import (
    build_joint_strategy_outcome_request, build_strategy_outcome_request,
    candidate_request_projection, system_prompt_for_request,
)
from tests.harness.test_conditional_history import aggregate, fact
from tests.harness.test_wm_material_budget import request as material_request


CALIBRATION = "strategy_outcome_calibration"


def projected(candidate, publication):
    return history.select_profiles(publication, profile={"family": "A", "problem_class": "lp"}, solver=candidate)


def effective_views(request):
    if request.get("candidates"):
        return [candidate_request_projection(request, row["candidate_id"])["prediction_context"]
                for row in request["candidates"]]
    return [budget.resolve_joint_material(request["prediction_context"], request.get("shared_history") or {})]


def fit(request, limit, provider=None):
    budget.deduplicate_joint_material(request)
    if provider:
        request = provider.prepare_request(request)
    with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": str(limit)}):
        result = budget.enforce_full_request_budget(request, "system", provider=provider)
    return request, result


class TestProfileRetention(unittest.TestCase):
    def setUp(self):
        self.stats = aggregate([fact(i, family="A" if i < 20 else "B") for i in range(40)])

    def material(self, solvers, n_cases):
        source = material_request(n_cases, width=2300)
        shared = source["prediction_context"]
        shared["retrieval_evidence"]["hits"] = [{"identity": "strategic_knowledge:full",
            "content": {"body": "Confirm the original integer bounds and verify the optimum."}}]
        if len(solvers) == 1:
            shared["conditional_history"] = projected(solvers[0], self.stats)
            return source
        rows = []
        for i, solver in enumerate(solvers):
            rows.append({"candidate_id": "candidate_" + str(i), "candidate_digest": "digest-" + str(i),
                "candidate": {"solver": solver}, "benefit_convention": FAITHFUL_G_CONVENTION,
                "prediction_context": {"conditional_history": projected(solver, self.stats)}})
        source.update(prediction_protocol="wm-so-joint/1", candidates=rows)
        return source

    def test_qualified_profiles_and_local_witnesses_survive_ordinary_tail_trimming(self):
        for solvers in (["highs"], ["highs", "highs"], ["highs", "ortools.glop", "highs"]):
            with self.subTest(solvers=solvers):
                minimal, smallest = fit(self.material(solvers, 1), 100000)
                demand = self.material(solvers, 4)
                demand["prediction_context"]["notes"] = ["low priority context " * 200]
                request, result = fit(demand, smallest["tokens"] + 190)
                self.assertTrue(result["sendable"])
                self.assertGreater(result["n_trim_stages"], 0)
                self.assertTrue(any(t["block"] in budget.SIGNAL_BLOCKS for t in result["trimming"]))
                for expected, view in zip(effective_views(minimal), effective_views(request)):
                    self.assertEqual(len(view["conditional_history"]["profiles"]), 3)
                    self.assertEqual(view["conditional_history"], expected["conditional_history"])
                    for block in budget.SIGNAL_BLOCKS:
                        self.assertGreaterEqual(len(view[block]["cases"]), 1)
                    self.assertEqual(view["retrieval_evidence"]["hits"], expected["retrieval_evidence"]["hits"])

    def test_extreme_fallback_removes_shared_body_and_reports_each_lost_axis(self):
        solvers = ["highs", "highs", "ortools.glop"]
        source = self.material(solvers, 0)
        floor = copy.deepcopy(source)
        for row in floor["candidates"]:
            row["prediction_context"]["conditional_history"]["profiles"][1:] = []
        _, size = fit(floor, 100000)
        request, result = fit(source, size["tokens"] + 20)
        self.assertTrue(result["sendable"])
        views = effective_views(request)
        for i, view in enumerate(views):
            block = view["conditional_history"]
            self.assertEqual([p["condition_level"] for p in block["profiles"]], ["global"])
            self.assertEqual(set(block["profile_axes"].values()), {block["profiles"][0]["profile_id"]})
            self.assertEqual(set(block["fallback_reason"].values()), {"profile_trimmed_by_input_budget"})
            delivery = result["material_delivery"][f"candidate_{i}:conditional_history"]
            self.assertEqual((delivery["selected_count"], delivery["delivered_count"]), (3, 1))
            self.assertEqual({tuple(p["conditions"].items()) for p in delivery["trimmed_profiles"]},
                             {(('family', 'A'), ('problem_class', 'lp')), (('solver', solvers[i]),)})
            self.assertTrue(all(p["support"] and p["n_distinct_episodes"] >= 10 for p in delivery["trimmed_profiles"]))
        releases = [t for t in result["trimming"] if t["block"] == "conditional_history"]
        state = next(t for t in releases if t["removed_profiles"][0]["condition_level"] == "family+problem_class")
        self.assertEqual(state["removed_rows"], 3)
        self.assertEqual(len({p["history_ref"] for p in state["removed_profiles"]}), 1)
        self.assertNotIn(state["removed_profiles"][0]["history_ref"], request["shared_history"])
        self.assertTrue(result["strategic_knowledge_floor"]["feasible"])

    def test_already_equivalent_axes_and_sparse_solver_are_not_budget_losses(self):
        publication = aggregate([fact(i, family="A", solver="highs") for i in range(20)] +
                                [fact(20, family="A", solver="ortools.glop")])
        request = {"prediction_context": {"conditional_history": projected("ortools.glop", publication)}}
        request, result = fit(request, 100000)
        block = effective_views(request)[0]["conditional_history"]
        self.assertEqual(len(block["profiles"]), 1)
        self.assertEqual(block["same_population_as_global"], ["task_state"])
        self.assertEqual(block["fallback_reason"]["action"], "insufficient_independent_episode_support_or_unknown_solver")
        self.assertEqual(result["material_delivery"]["shared:conditional_history"]["trimmed_profiles"], [])


class TestCalibrationSharing(HarnessTestCase):
    def test_native_joint_keeps_each_candidate_calibration_exact(self):
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        context = h.build_prediction_context({"task_id": "cal", "family": "A", "text": "Original problem."}, "E")
        context.strategy_calibration = {"published_at": 42, "window": {"window": 250, "n_episodes": 40},
            "note": "Shared historical calibration contract and measurement scope. " * 12,
            "conditional_g": [{"metric": FAITHFUL_G_CONVENTION["metric"],
                "observation_rule_version": FAITHFUL_G_CONVENTION["observation_rule_version"],
                "scope": "attempt", "conditions": {"family": "A"}, "n_observed": 10 + i,
                "execution_conditions": {"solver": solver}} for i, solver in enumerate(("highs", "ortools.glop"))]}
        before = copy.deepcopy(context.strategy_calibration)
        candidates = [CandidateRef(action_type="execute_strategy", solver=solver, method={"steps": ["verify"]})
                      for solver in ("highs", "ortools.glop", "highs")]
        provider = HttpChatProvider("http://unused", "fixture", "")
        expected = [build_strategy_outcome_request(context, c, provider=provider, finalize=False)
                    ["prediction_context"][CALIBRATION] for c in candidates]
        self.assertNotEqual(expected[0]["conditional_g"], expected[1]["conditional_g"])
        request = build_joint_strategy_outcome_request(context, candidates, provider=provider)
        body = provider.budget_payload(budget.strip_request_diagnostics(request), system_prompt_for_request(request))
        wire = json.loads(body["messages"][1]["content"])
        self.assertEqual([v[CALIBRATION] for v in effective_views(wire)], expected)
        shared = [row for row in wire["shared_history"].values() if row["signal"] == CALIBRATION]
        self.assertEqual(len(shared), 1)
        self.assertNotIn("conditional_g", shared[0]["value"])
        self.assertEqual(wire["candidates"][0]["prediction_context"][CALIBRATION]["conditional_g"], expected[0]["conditional_g"])
        self.assertEqual(context.strategy_calibration, before)

    def test_json_types_and_required_shared_calibration_are_preserved_under_budget(self):
        common = {"window": {"window": 250, "n_episodes": 52}, "note": "shared measurement limitations " * 130}
        request = {"prediction_protocol": "wm-so-joint/1", "prediction_context": {
            "joint_problem": {"text": "required text"}, "notes": ["removable background " * 340]},
            "candidates": [{"candidate_id": f"c{i}", "candidate_digest": f"d{i}",
                "candidate": {}, "benefit_convention": FAITHFUL_G_CONVENTION,
                "prediction_context": {CALIBRATION: {**common, "precision": value}}}
                for i, value in enumerate((0, False, 0.0))]}
        budget.deduplicate_joint_material(request)
        required = budget._protected_request(request)
        self.assertEqual(len(required["shared_history"]), 1)
        threshold = budget.measure_request(required, "system")["tokens"]
        kept, result = fit(copy.deepcopy(request), threshold + 60)
        self.assertTrue(result["sendable"])
        self.assertGreater(result["n_trim_stages"], 0)
        self.assertEqual([type(v[CALIBRATION]["precision"]) for v in effective_views(kept)], [int, bool, float])
        self.assertTrue(all(v[CALIBRATION]["note"] == common["note"] for v in effective_views(kept)))
        _, refused = fit(request, threshold - 1)
        self.assertFalse(refused["sendable"])
        self.assertEqual(refused["over_budget"]["reason"], "protected_core_exceeds_input_budget")
        self.assertEqual(refused["n_trim_stages"], 0)


class TestTokenizerMapping(unittest.TestCase):
    def test_qwen_batch_encoding_counts_input_ids(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return UserDict({"input_ids": [[0] * 27], "attention_mask": [[1] * 27]})

        provider = HttpChatProvider("http://unused", "fixture", "", tokenizer=Tokenizer())
        size = budget.measure_request({"prediction_context": {}}, "system", provider=provider)
        self.assertEqual(size["message_template_tokens"], 27)
