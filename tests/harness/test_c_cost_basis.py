"""Candidate-specific C explanations; synthetic providers and temporary stores only."""
import copy
import hashlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.core.schema import PREDICTED_COST_DIMENSIONS
from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
from or_harness.world_model.contracts import (
    CandidateRef, FAITHFUL_G_CONVENTION, StrategyOutcomePrediction,
    validate_strategy_outcome,
)
from or_harness.world_model.provider import HttpChatProvider, WorldModelProvider
from or_harness.world_model.strategy_prediction import (
    JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT, STRATEGY_OUTCOME_SYSTEM_PROMPT,
    _cost_basis_reference_diagnostics, build_joint_strategy_outcome_request,
    build_strategy_outcome_request, parse_strategy_outcome_payload,
)


# Synthetic numbers test preservation only; no model is asked to use these as priors.
COST = {"output_tokens": 1700, "remaining_latency_s": 43, "tool_calls": 5, "retries": 0.4}
BASIS = {
    "output_tokens": "Generate the remaining model and checks; existing parsed data saves generation.",
    "remaining_latency_s": "Allow for generation, two executions and result inspection; tool waiting is uncertain.",
    "tool_calls": "Write the implementation, execute and inspect it; a local correction can add interactions.",
    "retries": "One possible local correction contributes a fractional expected count; abandonment adds no retry.",
}


def payload():
    return {
        "benefit": {**{key: FAITHFUL_G_CONVENTION[key] for key in ("kind", "metric", "unit")},
                    "value": 0.8, "baseline": {"kind": "declared", "value": 0}},
        "cost": dict(COST), "cost_basis": dict(BASIS),
        "risk": {"events": [{"event": name, "probability": value} for name, value in
                             (("implementation_failure", .2), ("timeout", .1), ("environment_failure", .05))]},
        "capability_gain": {"decision": 0, "basis": ["Synthetic fixture, no reusable increment proposed."]},
    }


def candidate(name="one"):
    return CandidateRef(action_type="execute_strategy", strategy_id=name, task_id="cost-basis",
                        episode_id="E", solver="highs",
                        method={"name": name, "steps": ["model", "implement", "check"]})


class TestCostBasisParsing(unittest.TestCase):
    def parse(self, value):
        return parse_strategy_outcome_payload(value, candidate(), context=SimpleNamespace(
            snapshot_id="bs_synthetic", effective_input_digest="synthetic-input"))

    def test_complete_basis_is_separate_and_round_trips_without_aliasing(self):
        value = payload()
        prediction = self.parse(value)
        self.assertEqual(prediction.status, "valid")
        self.assertEqual(prediction.trace.cost_basis, BASIS)
        self.assertNotIn("cost_basis_diagnostics", prediction.trace.model_info)
        saved = json.loads(json.dumps(prediction.to_dict()))
        self.assertEqual(StrategyOutcomePrediction.from_dict(saved).to_dict(), saved)
        self.assertEqual(set(prediction.cost.measured), set(PREDICTED_COST_DIMENSIONS))
        value["cost_basis"]["output_tokens"] = "mutated input"
        saved["trace"]["cost_basis"]["tool_calls"] = "mutated serialization"
        self.assertEqual(prediction.trace.cost_basis, BASIS)

    def test_missing_basis_reports_only_diagnostics_and_preserves_all_signals(self):
        value = payload()
        complete = self.parse(value)
        del value["cost_basis"]
        missing = self.parse(value)
        self.assertEqual(missing.status, "valid")
        for field in ("benefit", "cost", "risk", "capability_gain"):
            self.assertEqual(getattr(missing, field).to_dict(), getattr(complete, field).to_dict())
        issues = missing.trace.model_info["cost_basis_diagnostics"]
        self.assertEqual({x["field"] for x in issues}, {"cost_basis." + d for d in COST})
        self.assertEqual({x["code"] for x in issues}, {"missing"})
        self.assertEqual(validate_strategy_outcome(missing), validate_strategy_outcome(complete))

    def test_malformed_or_partial_basis_never_invalidates_valid_numbers(self):
        cases = [None, [], "explanation", 42, True, {},
                 {"output_tokens": " ", "tool_calls": 5, "retries": ["repair"]},
                 {"output_tokens": BASIS["output_tokens"], "remaining_latency_s": None},
                 {"solver_runtime_s": "not an active prediction", "notes": "wrong field"}]
        for basis in cases:
            with self.subTest(basis=basis):
                value = payload()
                value["cost_basis"] = basis
                prediction = self.parse(value)
                self.assertEqual(prediction.status, "valid")
                self.assertEqual(prediction.cost.expected.measured_dims(), set(COST))
                for dim, expected in COST.items():
                    self.assertEqual(getattr(prediction.cost.expected, dim), expected)
                self.assertTrue(prediction.trace.model_info["cost_basis_diagnostics"])
        self.assertEqual(prediction.trace.cost_basis, {})

    def test_valid_partial_basis_survives_bad_siblings(self):
        value = payload()
        value["cost_basis"] = {"output_tokens": BASIS["output_tokens"], "tool_calls": ["invalid"]}
        prediction = self.parse(value)
        self.assertEqual(prediction.trace.cost_basis, {"output_tokens": BASIS["output_tokens"]})
        issues = prediction.trace.model_info["cost_basis_diagnostics"]
        self.assertIn({"code": "invalid_text", "field": "cost_basis.tool_calls",
                       "detail": "expected nonempty text"}, issues)

    def test_only_actually_predicted_dimensions_require_basis(self):
        value = payload()
        value["cost"] = {"output_tokens": None, "tool_calls": 3}
        value["cost_basis"] = {"tool_calls": BASIS["tool_calls"]}
        prediction = self.parse(value)
        self.assertEqual(prediction.status, "valid")
        self.assertEqual(prediction.cost.measured, ["tool_calls"])
        self.assertNotIn("cost_basis_diagnostics", prediction.trace.model_info)

    def test_basis_cannot_create_cost_or_a_prediction(self):
        prediction = self.parse({"cost_basis": BASIS, "capability_gain": {"decision": 0}})
        self.assertEqual(prediction.status, "contract_only")
        self.assertIsNone(prediction.cost)
        self.assertFalse(prediction.has_predicted_content)
        self.assertEqual({x["code"] for x in prediction.trace.model_info["cost_basis_diagnostics"]},
                         {"unpredicted_dimension"})

    def test_cost_still_rejects_annotations_historical_dimensions_and_non_numbers(self):
        for field, value in (("basis", {}), ("cost_basis", BASIS), ("notes", "work"),
                             ("latency_s", 1), ("solver_runtime_s", 1), ("llm_tokens", 1),
                             ("output_tokens", "not-a-number"), ("tool_calls", -1)):
            with self.subTest(field=field, value=value):
                raw = payload()
                raw["cost"][field] = value
                self.assertEqual(self.parse(raw).status, "invalid")

    def test_older_prediction_with_no_basis_reads_without_new_requirements(self):
        saved = self.parse(payload()).to_dict()
        saved["trace"].pop("cost_basis")
        restored = StrategyOutcomePrediction.from_dict(saved)
        self.assertEqual(restored.trace.cost_basis, {})
        self.assertNotIn("cost_basis_diagnostics", restored.trace.model_info)
        self.assertEqual(restored.to_dict(), saved)

    def test_malformed_archived_basis_is_local_to_trace(self):
        saved = self.parse(payload()).to_dict()
        saved["trace"]["cost_basis"] = {"output_tokens": BASIS["output_tokens"], "tool_calls": False}
        saved["trace"]["model_info"]["cost_basis_diagnostics"] = None
        restored = StrategyOutcomePrediction.from_dict(saved)
        self.assertEqual(restored.status, "valid")
        self.assertEqual(restored.trace.cost_basis, {"output_tokens": BASIS["output_tokens"]})
        self.assertEqual(restored.cost.to_dict(), self.parse(payload()).cost.to_dict())
        self.assertEqual(restored.trace.model_info["cost_basis_diagnostics"][0]["code"], "invalid_text")

    def test_basis_and_diagnostics_do_not_change_c_u_or_ranking(self):
        from test_c_aggregation_weights import synthetic_prediction, synthetic_scores
        original = [synthetic_prediction("a"), synthetic_prediction("b", {d: 0 for d in COST})]
        annotated = copy.deepcopy(original)
        annotated[0].trace.cost_basis = BASIS
        annotated[1].trace.model_info["cost_basis_diagnostics"] = [{"code": "missing"}]
        self.assertEqual([s.to_dict() for s in synthetic_scores(original)],
                         [s.to_dict() for s in synthetic_scores(annotated)])

    def test_basis_is_not_added_to_paired_feedback_or_future_material(self):
        from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation, _paired_feedback_row
        from test_c_aggregation_weights import synthetic_prediction
        prediction = synthetic_prediction()
        prediction.trace.model_info["bound_action_id"] = "synthetic-action"
        evaluation = StrategyPredictionEvaluation(
            prediction_id=prediction.prediction_id, task_id=prediction.candidate.task_id,
            episode_id="E", scope=prediction.scope)
        before = _paired_feedback_row(evaluation, prediction)
        prediction.trace.cost_basis = dict(BASIS)
        prediction.trace.model_info["cost_basis_diagnostics"] = [{"code": "missing"}]
        self.assertEqual(_paired_feedback_row(evaluation, prediction), before)
        self.assertNotIn("cost_basis", json.dumps(before))


class TestCostBasisReferences(unittest.TestCase):
    def test_visible_identifiers_and_paths_and_missing_references_are_diagnostic_only(self):
        request = {"prediction_context": {"cost_evidence": {
            "cases": [{"execution_id": "ex-visible", "source_refs": ["eval-visible"]}],
            "global_cost": {"dimensions": {"output_tokens": {"n": 4, "p50": 30}}}}}}
        basis = {"output_tokens": "Current generation resembles [ref:ex-visible] and [ref:eval-visible]; "
                 "check [ref:cost_evidence.global_cost.dimensions.output_tokens].",
                 "tool_calls": "Inspect current conditions [ref:prediction_context.cost_evidence].",
                 "retries": "Unknown history [ref:ex-invented] and [ref:]."}
        frozen = copy.deepcopy(request)
        issues = _cost_basis_reference_diagnostics(basis, request, None)
        self.assertEqual({x["reference"] for x in issues}, {"ex-invented", ""})
        self.assertEqual(request, frozen)

    def test_joint_references_are_candidate_specific_and_resolve_only_reachable_history(self):
        request = {"prediction_protocol": "wm-so-joint/1", "prediction_context": {},
                   "candidates": [
                       {"candidate_id": "a", "prediction_context": {"cost_evidence": {"cases": [{"history_ref": "h0"}]}}},
                       {"candidate_id": "b", "prediction_context": {"cost_evidence": {"cases": [{"history_ref": "h1"}]}}}],
                   "shared_history": {"h0": {"value": {"execution_id": "ex-a"}},
                                      "h1": {"value": {"execution_id": "ex-b"}}}}
        basis = {"output_tokens": "Use [ref:ex-a] [ref:h0]; unavailable here [ref:ex-b] [ref:h1]."}
        issues = _cost_basis_reference_diagnostics(basis, request, "a")
        self.assertEqual({x["reference"] for x in issues}, {"ex-b", "h1"})


class BasisProvider(WorldModelProvider):
    def __init__(self):
        self.requests = []
        self.mutate = None

    def predict(self, request, timeout_s=None):
        self.requests.append(copy.deepcopy(request))
        if "candidates" in request:
            rows = [{"candidate_id": row["candidate_id"], "candidate_digest": row["candidate_digest"],
                     **payload()} for row in request["candidates"]]
            for row in rows:
                row["cost_basis"]["output_tokens"] += " For " + row["candidate_id"] + "."
            if self.mutate:
                self.mutate(rows)
            result = {"predictions": list(reversed(rows))}
        else:
            result = payload()
            if self.mutate:
                self.mutate([result])
        return {"payload": result, "usage": {"prompt_tokens": 100, "completion_tokens": 40}, "latency_s": .01}


class TestCostBasisPersistence(HarnessTestCase):
    def setUp(self):
        super().setUp()
        env = patch.dict("os.environ", {"OR_EMBEDDING_BACKEND": "none"})
        env.start()
        self.addCleanup(env.stop)
        self.provider = BasisProvider()
        self.h = ORHarness(self.home, world_model=self.provider, embedding=LocalHashEmbeddingBackend())
        self.addCleanup(self.h.close)
        self.candidates = [candidate("one"), candidate("two")]
        self.context = self.h.build_prediction_context(
            {"task_id": "cost-basis", "family": "allocation", "text": "Synthetic model and verify."},
            "E", candidates=self.candidates)

    def assert_saved(self, prediction):
        raw = self.h.store.loads(self.h.store.get_contract_prediction(prediction.prediction_id))
        self.assertEqual(raw["trace"]["cost_basis"], prediction.trace.cost_basis)
        other = ORHarness(self.home, embedding=LocalHashEmbeddingBackend())
        try:
            restored = other.get_strategy_outcome_prediction(prediction.prediction_id)
            self.assertEqual(restored.to_dict(), prediction.to_dict())
        finally:
            other.close()

    def test_single_request_contract_persistence_and_readback(self):
        prediction = self.h.strategy_predictions.predict(self.context, self.candidates[0])
        self.assertEqual(prediction.status, "valid")
        request = self.provider.requests[0]
        self.assertIn("cost_basis", request["output_contract"]["allowed_fields"])
        self.assertEqual(prediction.trace.cost_basis, BASIS)
        self.assert_saved(prediction)
        self.assertEqual(len(self.provider.requests), 1)

    def test_joint_basis_binds_to_candidate_despite_reordering_and_call_cost_stays_once(self):
        predictions = self.h.strategy_predictions.predict_joint(self.context, self.candidates)
        for i, prediction in enumerate(predictions):
            self.assertEqual(prediction.status, "valid")
            self.assertIn("candidate_" + str(i), prediction.trace.cost_basis["output_tokens"])
            self.assert_saved(prediction)
        self.assertIn("cost_basis", self.provider.requests[0]["output_contract"]["item_fields"])
        self.assertEqual(sum(p.trace.call_cost is not None for p in predictions), 1)
        self.assertEqual(len(self.provider.requests), 1)

    def test_bad_and_missing_joint_basis_do_not_trigger_atomic_failure_or_extra_calls(self):
        def mutate(rows):
            rows[0]["cost_basis"] = []
            del rows[1]["cost_basis"]
        self.provider.mutate = mutate
        predictions = self.h.strategy_predictions.predict_joint(self.context, self.candidates)
        self.assertTrue(all(p.status == "valid" for p in predictions))
        for prediction in predictions:
            self.assertTrue(prediction.trace.model_info["cost_basis_diagnostics"])
            self.assertEqual(prediction.cost.expected.output_tokens, COST["output_tokens"])
            restored = self.h.get_strategy_outcome_prediction(prediction.prediction_id)
            self.assertEqual(restored.trace.model_info["cost_basis_diagnostics"],
                             prediction.trace.model_info["cost_basis_diagnostics"])
        self.assertEqual(len(self.provider.requests), 1)

    def test_unavailable_reference_is_persisted_without_invalidating_or_retrying(self):
        self.provider.mutate = lambda rows: rows[0]["cost_basis"].update(
            output_tokens="Current model generation with unsupported history [ref:ex-invented].")
        prediction = self.h.strategy_predictions.predict(self.context, self.candidates[0])
        self.assertEqual(prediction.status, "valid")
        self.assertEqual(prediction.trace.model_info["cost_basis_diagnostics"][0]["code"], "unavailable_reference")
        self.assert_saved(prediction)
        self.assertEqual(len(self.provider.requests), 1)

    def test_partial_single_basis_preserves_valid_text_and_diagnostics_on_read(self):
        self.provider.mutate = lambda rows: rows[0].update(
            cost_basis={"output_tokens": BASIS["output_tokens"], "tool_calls": 5})
        prediction = self.h.strategy_predictions.predict(self.context, self.candidates[0])
        self.assertEqual(prediction.status, "valid")
        self.assertEqual(prediction.trace.cost_basis, {"output_tokens": BASIS["output_tokens"]})
        self.assertTrue(prediction.trace.model_info["cost_basis_diagnostics"])
        self.assert_saved(prediction)
        self.assertEqual(len(self.provider.requests), 1)

    def test_prediction_basis_does_not_enter_later_context_material(self):
        prediction = self.h.strategy_predictions.predict(self.context, self.candidates[0])
        later = self.h.build_prediction_context(
            {"task_id": "later", "family": "allocation", "text": "Synthetic later task."}, "E")
        view = later.provider_view()
        self.assertNotIn("cost_basis", json.dumps(view))
        for text in prediction.trace.cost_basis.values():
            self.assertNotIn(text, json.dumps(view))

    def test_existing_100k_gcr_override_survives_single_and_joint_construction(self):
        with patch.dict('os.environ', {'OR_HARNESS_GCR_EVIDENCE_CHARS': '100000'}):
            single = build_strategy_outcome_request(self.context, self.candidates[0])
            joint = build_joint_strategy_outcome_request(self.context, self.candidates)
        self.assertEqual(single['prediction_context']['budget_limits']['gcr_evidence']['budget_chars'], 100000)
        self.assertEqual(joint['request_size']['joint_material']['gcr_ceiling_chars'], 100000)

    def test_anchor_guidance_reuses_c_program_and_preserves_r_instructions(self):
        view = self.context.provider_view(g_candidate=self.candidates[0], apply_budgets=False)
        view['cost_evidence']['numerical_anchor_aux'] = {'support': 'synthetic fixture'}
        with patch.object(self.context, 'provider_view', return_value=view):
            request = build_strategy_outcome_request(self.context, self.candidates[0], finalize=False)
        guidance = request['numerical_anchor_guidance']
        self.assertIn('apply COST REASONING', guidance)
        self.assertIn('cost_basis', guidance)
        self.assertEqual(guidance[guidance.index('R intervals'):],
            'R intervals describe uncertainty in the same historical counts, not extra independent evidence, '
            'a single-run range or a candidate guarantee. Use mechanism-supported adjustments without fixed probability shifts.')


class TestCMechanismPrompt(unittest.TestCase):
    def test_four_steps_and_basis_replace_scattered_cost_reasoning(self):
        prompt = STRATEGY_OUTCOME_SYSTEM_PROMPT
        start, end = prompt.index('- cost:'), prompt.index('- risk:')
        cost = prompt[start:end]
        steps = ['1. Reconstruct remaining work.', '2. Quantify that work.',
                 '3. Consider meaningful branches.', '4. Check and compare.']
        self.assertEqual(sorted(cost.index(x) for x in steps), [cost.index(x) for x in steps])
        for concept in ('not mathematical difficulty', 'Exclude work already done', 'thinking',
                        'not a fixed phase template', 'Missing historical dimensions are unknown',
                        'R event probability is not retries', 'Historical totals already include',
                        'Persistent underprediction', 'allow equal costs', 'No fixed solver coefficient',
                        '[ref:<id or path>]', 'No full chain of thought'):
            self.assertIn(concept, cost)
        self.assertEqual(prompt.count('COST REASONING'), 1)
        self.assertNotIn('Transfer the historical work, not just its number', prompt)
        self.assertIn('cost_basis for C and existing basis/notes for other signals', JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT)

    def test_non_c_mechanisms_preserved_with_explicit_candidate_execution_policy(self):
        prompt = STRATEGY_OUTCOME_SYSTEM_PROMPT
        regions = {
            'benefit': (prompt[prompt.index('- benefit:'):prompt.index('- cost:')],
                        'b399e40984886685df9ddfcb5e31514f34f55c49074c4926f2acbe87c1278f2c'),
            'risk_hplus': (prompt[prompt.index('- risk:'):prompt.index('CALIBRATION EVIDENCE:')].replace(
                'Timeout/environment target the FIRST formal Execute\'s scopes',
                'Timeout/environment retain bound formal scopes'),
                           '362f89bbcc555d708638bc08f8da3b129ceb16f4dda0f64511ffe43c4a2f4426'),
            'calibration_prefix': (prompt[prompt.index('CALIBRATION EVIDENCE:'):prompt.index('  * `basis: insufficient_evidence`')],
                                   '05f662d60a7dd13eed43da36bfd8eb20e5f585aba747b3ba2fdc03276bf47c7a'),
            'feedback_and_g_history': (prompt[prompt.index('  * `basis: insufficient_evidence`'):],
                                      '9ca499dd8515ade5b5d5ac1a40d48b030e13da4b22a933869603a30fa95104d5'),
            'cost_scope': (prompt[prompt.index('  COST SCOPE:'):prompt.index('  COST TARGET:')],
                           '6db42c787136df8f16d8d783c4d56e25150e90b95d1fb6a9c288d4d96eb9669f'),
        }
        for name, (text, expected) in regions.items():
            with self.subTest(region=name):
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), expected)

    def test_total_system_prompts_are_no_longer_than_before(self):
        self.assertLessEqual(len(STRATEGY_OUTCOME_SYSTEM_PROMPT), 37400)
        # Joint-only format strengthening gets 1500 characters; the shared
        # signal body and its semantic/hash protections remain unchanged.
        self.assertLessEqual(len(JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT), 38773 + 1500)

    def test_actual_http_system_prompt_contains_the_same_c_program_for_both_protocols(self):
        with patch.dict('os.environ', {'OR_WM_ENABLE_THINKING': '', 'OR_WM_THINKING_TOKEN_BUDGET': ''}):
            provider = HttpChatProvider('https://synthetic.invalid/v1', 'synthetic-model', 'synthetic-key')
        for protocol, expected in (('wm-so/1', STRATEGY_OUTCOME_SYSTEM_PROMPT),
                                   ('wm-so-joint/1', JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT)):
            reply = {'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}]}
            with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(reply).encode())) as send:
                provider.predict({'prediction_protocol': protocol})
            body = json.loads(send.call_args.args[0].data)
            self.assertEqual(body['messages'][0]['content'], expected)


if __name__ == '__main__':
    unittest.main()
