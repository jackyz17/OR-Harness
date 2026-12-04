"""Strict joint coverage/identity diagnostics; no real model calls."""
import copy
import hashlib
import json
import unittest
from unittest.mock import patch

from helpers import HarnessTestCase
from test_build73_joint import JointProvider
from or_harness.api import ORHarness
from or_harness.world_model.strategy_prediction import (
    JOINT_OUTPUT_FORMAT_INSTRUCTIONS, JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT,
    STRATEGY_OUTCOME_SYSTEM_PROMPT,
)


class TestJointOutputContract(HarnessTestCase):
    def setUp(self):
        super().setUp()
        env = patch.dict('os.environ', {'OR_HARNESS_WM_PREDICTION_MODE': 'joint',
            'OR_HARNESS_WM_INDEPENDENT_FALLBACK': '0', 'OR_EMBEDDING_BACKEND': 'none',
            'OR_WM_DUMP_FAILED_RESPONSE': '0'})
        env.start()
        self.addCleanup(env.stop)
        self.provider = JointProvider()
        self.h = ORHarness(self.home, world_model=self.provider)
        self.addCleanup(self.h.close)
        self.task = {'task_id': 'joint-contract', 'family': 'allocation', 'text': 'Synthetic allocation.'}
        self.candidates = [{'solver': solver, 'method': {'name': 'allocation',
            'steps': ['model', 'solve', 'verify']}, 'config': {'variant': i}}
            for i, solver in enumerate(('highs', 'pulp', 'ortools'))]

    def plan(self):
        plan = self.h.plan_next(self.task, 'E', candidates=self.candidates, limits={'max_model_calls': 1})
        predictions = [self.h.get_strategy_outcome_prediction(row['prediction_id']) for row in plan['candidates']]
        return plan, predictions

    def failure(self, mutate):
        self.provider.mutate = mutate
        plan, predictions = self.plan()
        self.assertIsNone(plan['selected_prediction_id'])
        self.assertTrue(all(p.status == 'invalid' and p.benefit is None and p.cost is None for p in predictions))
        self.assertEqual(plan['model_calls_made'], 1)
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(plan['planning_cost']['cost']['llm_tokens'], 150)
        self.assertEqual(sum(p.trace.call_cost is not None for p in predictions), 1)
        failures = [p.trace.model_info['failure'] for p in predictions]
        self.assertTrue(all(value == failures[0] for value in failures))
        self.assertEqual(failures[0]['kind'], 'joint_response_invalid')
        self.assertEqual(failures[0]['expected_count'], 3)
        self.assertIn('expected=3', failures[0]['detail'])
        return failures[0]

    def test_complete_two_and_three_candidates_have_exact_request_count(self):
        for n in (2, 3):
            with self.subTest(n=n):
                self.candidates = self.candidates[:n] if n == 2 else self.candidates + [
                    {'solver': 'ortools', 'method': {'name': 'allocation', 'steps': ['solve', 'verify']}}]
                plan, predictions = self.plan()
                self.assertTrue(all(p.status == 'valid' for p in predictions))
                self.assertIsNotNone(plan['selected_prediction_id'])
                contract = self.provider.requests[-1]['output_contract']
                self.assertEqual(contract['candidate_count'], n)
                self.assertEqual(contract['allowed_fields'], ['predictions'])
                self.assertEqual(set(contract['item_fields']), {'candidate_id', 'candidate_digest',
                    'benefit', 'cost', 'cost_basis', 'risk', 'uncertainty', 'capability_gain',
                    'evidence_basis', 'unsupported_fields'})

    def test_reordered_rows_still_bind_to_request_identity(self):
        self.provider.mutate = lambda rows: rows.reverse()
        _, predictions = self.plan()
        for i, prediction in enumerate(predictions):
            self.assertEqual(prediction.trace.model_info['candidate_id'], 'candidate_' + str(i))
            self.assertEqual(prediction.candidate.config['variant'], i)
            self.assertAlmostEqual(prediction.benefit.value, .7 + .05 * i)

    def test_missing_one_candidate_reports_ids_and_counts(self):
        failure = self.failure(lambda rows: rows.pop())
        self.assertEqual(failure['received_count'], 2)
        self.assertEqual(failure['missing_candidate_ids'], ['candidate_2'])
        self.assertIn("missing candidate_id: ['candidate_2']; expected=3; received=2", failure['detail'])

    def test_missing_multiple_candidates_reports_all_missing_ids(self):
        failure = self.failure(lambda rows: rows.__delitem__(slice(1, None)))
        self.assertEqual(failure['received_count'], 1)
        self.assertEqual(failure['missing_candidate_ids'], ['candidate_1', 'candidate_2'])

    def test_duplicate_identity_reports_actual_count_and_duplicate_id(self):
        failure = self.failure(lambda rows: rows.append(copy.deepcopy(rows[0])))
        self.assertEqual(failure['received_count'], 4)
        self.assertEqual(failure['duplicate_candidate_ids'], ['candidate_0'])
        self.assertEqual(failure['candidate_id'], 'candidate_0')
        self.assertIn('duplicate candidate_id', failure['detail'])

    def test_unknown_identity_and_its_displaced_candidate_are_both_reported(self):
        failure = self.failure(lambda rows: rows[0].update(candidate_id='unrequested'))
        self.assertEqual(failure['unknown_candidate_ids'], ['unrequested'])
        self.assertEqual(failure['missing_candidate_ids'], ['candidate_0'])
        self.assertEqual(failure['received_count'], 3)
        self.assertIn('unknown candidate_id', failure['detail'])

    def test_digest_mismatch_is_still_an_atomic_failure(self):
        failure = self.failure(lambda rows: rows[1].update(candidate_digest='wrong'))
        self.assertEqual(failure['candidate_id'], 'candidate_1')
        self.assertEqual(failure['missing_candidate_ids'], [])
        self.assertEqual(failure['received_count'], 3)
        self.assertIn('candidate identity mismatch', failure['detail'])

    def test_unexpected_fields_report_exact_names_and_candidate(self):
        failure = self.failure(lambda rows: rows[1].update(comparison_notes='discarded value',
                                                          extra_summary='discarded value'))
        self.assertEqual(failure['candidate_id'], 'candidate_1')
        self.assertEqual(failure['unexpected_fields'], ['comparison_notes', 'extra_summary'])
        self.assertIn("unexpected prediction fields for candidate_1: ['comparison_notes', 'extra_summary']",
                      failure['detail'])

    def test_candidate_id_as_a_field_is_not_accepted_or_salvaged(self):
        failure = self.failure(lambda rows: rows[0].update(candidate_1=copy.deepcopy(rows[1])))
        self.assertEqual(failure['unexpected_fields'], ['candidate_1'])
        self.assertEqual(failure['candidate_id'], 'candidate_0')

    def test_nested_merged_candidate_objects_are_rejected(self):
        def merge(rows):
            rows[0]['candidate_1'] = rows[1]
            del rows[1:]
        failure = self.failure(merge)
        self.assertEqual(failure['received_count'], 1)
        self.assertEqual(failure['missing_candidate_ids'], ['candidate_1', 'candidate_2'])
        self.assertEqual(failure['unexpected_fields'], ['candidate_1'])

    def test_non_object_item_is_rejected_with_received_count(self):
        failure = self.failure(lambda rows: rows.__setitem__(0, []))
        self.assertIn('prediction item must be an object', failure['detail'])
        self.assertEqual(failure['received_count'], 3)
        self.assertEqual(failure['missing_candidate_ids'], ['candidate_0'])

    def test_keyed_predictions_object_is_rejected_without_coercion(self):
        predict = self.provider.predict
        def keyed(request, timeout_s=None):
            result = predict(request, timeout_s=timeout_s)
            result['payload']['predictions'] = {row['candidate_id']: row
                for row in result['payload']['predictions']}
            return result
        self.provider.predict = keyed
        failure = self.failure(None)
        self.assertIn('predictions must be an array', failure['detail'])
        self.assertIsNone(failure['received_count'])

    def test_root_prediction_fields_are_rejected(self):
        predict = self.provider.predict
        def extra(request, timeout_s=None):
            result = predict(request, timeout_s=timeout_s)
            result['payload']['benefit'] = {'value': .9}
            return result
        self.provider.predict = extra
        failure = self.failure(None)
        self.assertIn('joint payload must contain only predictions', failure['detail'])
        self.assertEqual(failure['received_count'], 3)

    def test_non_string_candidate_identity_is_rejected_without_echoing_nested_content(self):
        failure = self.failure(lambda rows: rows[0].update(candidate_id={'raw': 'PRIVATE_NESTED_VALUE'}))
        self.assertIn('candidate_id must be a string; received type=dict', failure['detail'])
        self.assertNotIn('PRIVATE_NESTED_VALUE', failure['detail'])
        self.assertEqual(failure['missing_candidate_ids'], ['candidate_0'])

    def test_invalid_numeric_prediction_invalidates_the_whole_set(self):
        failure = self.failure(lambda rows: rows[2].update(cost={'tool_calls': -2}))
        self.assertEqual(failure['candidate_id'], 'candidate_2')
        self.assertIn('invalid candidate fields', failure['detail'])

    def test_bad_or_absent_cost_basis_remains_diagnostic_only(self):
        self.provider.mutate = lambda rows: rows[0].update(cost_basis=['not an object'])
        _, predictions = self.plan()
        self.assertTrue(all(p.status == 'valid' for p in predictions))
        self.assertTrue(all(p.trace.model_info['cost_basis_diagnostics'] for p in predictions))
        self.assertTrue(all(p.cost.expected.output_tokens == 100 for p in predictions))


class TestJointFormatPrompt(unittest.TestCase):
    def test_single_signal_body_and_joint_comparison_are_unchanged(self):
        self.assertEqual(hashlib.sha256(STRATEGY_OUTCOME_SYSTEM_PROMPT.encode()).hexdigest(),
                         # Candidate-window timeout guidance; joint formatting/comparison stays unchanged.
                         '31d0d4b7c2172060d40061f286399c45ab4b5c5450af29c0fa415819477e5e4b')
        joint = JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT
        comparison = joint[joint.index('JOINT COMPARISON:'):joint.index('You are a world model')]
        self.assertEqual(hashlib.sha256(comparison.encode()).hexdigest(),
                         '4f43ad4f4471ae56c0ff62f74d57087580c7e00d5a2523e833d4e7a8f46b190e')
        self.assertTrue(joint.endswith(STRATEGY_OUTCOME_SYSTEM_PROMPT
            .replace('under the wm-so/1', 'under the wm-so-joint/1')
            .replace('and ONE candidate strategy', 'and a set of candidate strategies')))

    def test_format_requires_exact_coverage_flat_items_and_internal_check_only(self):
        for text in ('ONLY root field is predictions', 'JSON array of exactly N items',
                     'ONE independent, flat candidate prediction object', 'never omit, duplicate or merge',
                     'candidate_id and candidate_digest verbatim', 'output_contract.item_fields',
                     'Do not nest other candidates', 'use candidate IDs as JSON field names',
                     'check complete candidate coverage', 'output no check steps or new fields',
                     'existing signal contracts', 'missing-value semantics'):
            self.assertIn(text, JOINT_OUTPUT_FORMAT_INSTRUCTIONS)

    def test_two_candidate_example_is_valid_json_with_only_placeholder_identity(self):
        example = next(line for line in JOINT_OUTPUT_FORMAT_INSTRUCTIONS.splitlines()
                       if line.startswith('{"predictions":'))
        parsed = json.loads(example)
        self.assertEqual(set(parsed), {'predictions'})
        self.assertEqual(len(parsed['predictions']), 2)
        for row in parsed['predictions']:
            self.assertEqual(set(row), {'candidate_id', 'candidate_digest'})
            self.assertTrue(all(isinstance(v, str) and v.startswith('PLACEHOLDER_') for v in row.values()))
        self.assertIn('NOT actual predictions', JOINT_OUTPUT_FORMAT_INSTRUCTIONS)
        self.assertIn('NOT complete predictions', JOINT_OUTPUT_FORMAT_INSTRUCTIONS)


if __name__ == '__main__':
    unittest.main()
