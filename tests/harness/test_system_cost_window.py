"""C system-window regressions: versions, call accounting and trusted boundaries."""
import copy
import math
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tests.harness.c_fixtures import CCase, REUSE
from tests.harness.test_c_aggregation_weights import synthetic_prediction
from or_harness.api import ORHarness
from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
from or_harness.world_model.contracts import COST_SYSTEM_WINDOW_VERSION
from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation, build_calibration_summary
from or_harness.world_model.history_retrieval import global_c_statistics
from or_harness.world_model.cost_signal import subsequent_wm_output_tokens

class TestVersionIsolation(unittest.TestCase):

    def test_cost_error_groups_do_not_mix_v1_and_v2(self):
        predictions = {}
        evaluations = []
        for index, (contract, version, actual) in enumerate((('wm-c-predict/4', 'wm-c-window/1', 1000), ('wm-c-predict/6', 'wm-c-window/3', 100))):
            p = synthetic_prediction(str(index), {'output_tokens': 100})
            from or_harness.world_model.execution_policy import configured_policy
            p.trace.model_info['execution_policy'] = configured_policy()
            p.cost.prediction_contract = contract
            predictions[p.prediction_id] = p
            fact = {'observation_rule_version': version, 'values': {'output_tokens': actual}, 'conditions': {'scope': 'remaining_to_candidate_end', 'window_coverage': 'complete'}, 'window': {'anchor': index, 'end': 10}, 'execution_ids': ['ex' + str(index)], 'source_refs': ['ex' + str(index)]}
            e = StrategyPredictionEvaluation(prediction_id=p.prediction_id, task_id='t' + str(index), episode_id='e' + str(index), scope='attempt', model_identity='same', benefit={'metric': p.benefit.metric, 'unit': 'probability', 'observation_rule_version': p.benefit.observation_rule_version}, cost={'observed_fact': fact, 'per_dim': {'output_tokens': {'actual': actual, 'predicted': 100, 'abs_error': actual - 100, 'signed_error': actual - 100, 'log_error': math.log(actual / 100), 'log_ratio': math.log(actual / 100)}}})
            evaluations.append(e)
        derived = {'window': [], 'evaluations': evaluations, 'by_id': {e.evaluation_id: (e, None) for e in evaluations}}
        original = [copy.deepcopy(e.to_dict()) for e in evaluations]
        with tempfile.TemporaryDirectory() as home:
            h = ORHarness(home=home, embedding=LocalHashEmbeddingBackend())
            try:
                with patch('or_harness.world_model.episode_closeout.calibration_window', return_value=[]), patch('or_harness.world_model.episode_closeout._live_validity_correction', return_value=(False, None)), patch('or_harness.world_model.episode_closeout._observation_summary', return_value={'occurrence': {}, '_records': []}), patch('or_harness.world_model.episode_closeout.conditional_g_statistics', return_value={}), patch('or_harness.world_model.r_signal.technical_r_statistics', return_value={}), patch.object(h.strategy_predictions, 'get', side_effect=lambda pid: predictions[pid]):
                    summary = build_calibration_summary(h, min_samples=1, derived=derived)
                means = [g.get('mean_cost_abs_error', {}).get('output_tokens') for g in summary['groups'].values()]
                self.assertEqual(means, [0.0])
                self.assertEqual(sum(g['n_samples'] for g in summary['groups'].values()), 2)
                self.assertEqual(summary['conditional_cost']['coverage']['output_tokens']['n_error'], 1)
                self.assertEqual([e.to_dict() for e in evaluations], original)
            finally:
                h.close()

    def test_explicit_legacy_per_dimension_measurement_is_not_current(self):
        pair = {'evaluation_id': 'old', 'task_id': 't', 'episode_id': 'e', 'cost_measured': {'output_tokens': {'actual': 1000, 'predicted': 100, 'observation_rule_version': 'wm-c-window/1'}}}
        result = global_c_statistics([pair])
        self.assertNotIn('output_tokens', result.get('dimensions', {}))

    def test_published_projection_preserves_the_cost_version(self):
        from or_harness.world_model.episode_closeout import _observation_fact_row
        from tests.harness.test_stage_e_history_retrieval import _pair
        pair = _pair('current', cost_values={'output_tokens': 2000})
        row = _observation_fact_row(pair, available_at=10)
        self.assertEqual(row['cost_observed_fact']['observation_rule_version'], COST_SYSTEM_WINDOW_VERSION)
        self.assertEqual(global_c_statistics([row])['dimensions']['output_tokens']['n'], 1)
        for version in (None, 'wm-c-window/1'):
            old = copy.deepcopy(row)
            old['cost_observed_fact']['observation_rule_version'] = version
            self.assertEqual(global_c_statistics([old]).get('dimensions', {}), {})

    def test_cached_old_calibration_keeps_g_r_without_reusing_c(self):
        from or_harness.world_model.conditions import calibration_projection
        group = {'mean_benefit_abs_error': .1, 'mean_brier_by_event': {'timeout': .2},
                 'mean_cost_abs_error': {'output_tokens': 900}}
        original = {'groups': {'cached': group}}
        saved = copy.deepcopy(original)
        projected = calibration_projection(original)['groups']['cached']
        self.assertNotIn('mean_cost_abs_error', projected)
        self.assertEqual(projected['mean_benefit_abs_error'], .1)
        self.assertEqual(projected['mean_brier_by_event'], {'timeout': .2})
        self.assertEqual(original, saved)
        group['cost_observation_rule_version'] = COST_SYSTEM_WINDOW_VERSION
        self.assertEqual(calibration_projection(original)['groups']['cached']['mean_cost_abs_error'],
                         {'output_tokens': 900})

    def test_saved_old_context_cannot_supply_new_cases_or_scales(self):
        from tests.harness.test_stage_e_history_retrieval import _history, _pool_row, _c_evaluation, _context, _candidate
        from or_harness.world_model.history_retrieval import decision_cost_scales, select_c_history_evidence
        history = _history([_pool_row(evaluation=_c_evaluation())], c={
            'dimensions': {'output_tokens': {'n': 20, 'p50': 900000}}})
        history['global']['c'].pop('observation_rule_version')
        history['pool'][0]['evaluation']['cost'].pop('observation_rule_version')
        original = copy.deepcopy(history)
        ctx = _context(history=history)
        self.assertEqual(decision_cost_scales(ctx, [])['output_tokens']['source'], 'cold_start_default')
        selected = select_c_history_evidence(history, context=ctx, candidate=_candidate())
        self.assertEqual(selected['cases'], [])
        self.assertNotIn('dimensions', selected['global_cost'])
        self.assertEqual(history, original)


class TestWmCallAccounting(unittest.TestCase):
    def call(self, name='call', *, start=12, stop=14, tokens=7, parent=None):
        p = synthetic_prediction(name)
        p.trace.created_at = start if start is not None else 12
        p.trace.model_info.update(call_started_at=start, call_ended_at=stop,
            call_usage={'completion_tokens': tokens}, call_state='returned')
        if parent:
            p.trace.model_info['decision_action_id'] = parent
        return p

    def count(self, calls, actions=()):
        return subsequent_wm_output_tokens(actions, anchor=10, anchor_id='own', end=20, predictions=calls)

    def test_plan_and_standalone_receipts_are_counted_once(self):
        action = SimpleNamespace(action_id='later', source='real', action_type='select_strategy',
            params={'kind': 'plan_next'}, started_at=12, ended_at=14, outcome={'wm_output_tokens': 9})
        standalone = self.call()
        total, refs, reason = self.count([self.call('own', parent='own'),
            self.call('child', tokens=9, parent='later'), standalone, standalone], [action])
        self.assertEqual(total, 16)
        self.assertEqual(refs, ['later', standalone.prediction_id])
        self.assertIsNone(reason)

    def test_missing_and_crossing_receipts_remain_unknown(self):
        for kwargs in ({'tokens': None}, {'start': None}, {'stop': None},
                       {'start': 9}, {'stop': 21}, {'parent': 'missing-action'}):
            with self.subTest(kwargs=kwargs):
                total, _, reason = self.count([self.call(**kwargs)])
                self.assertIsNone(total)
                self.assertTrue(reason)

    def test_outside_hypothetical_and_unsent_calls_are_not_charged(self):
        hypothetical, unsent = self.call('hypothetical'), self.call('unsent')
        hypothetical.trace.model_info['hypothetical'] = True
        unsent.trace.model_info['provider_called'] = False
        total, refs, reason = self.count([self.call('before', start=1, stop=9),
            self.call('after', start=20, stop=22), hypothetical, unsent])
        self.assertEqual((total, refs, reason), (0, [], None))

class TestNewWindowPublicFlow(CCase):

    def initial(self):
        self.provider.usage = {'prompt_tokens': 10, 'completion_tokens': 7}
        p = self.predict_c(cost={'output_tokens': 100})
        r = self.run_g(p)
        self.check_g(r)
        return p

    def finish_new(self, p, *, action='finish_task'):
        decision = self.h.actions.get(p.trace.model_info['decision_action_id'])
        end = time.time()
        self.h.report_action(action, self.task, 'ep1', started_at=end, ended_at=end, host_usage={'schema': 'or-host-usage/1', 'host': 'test-host', 'model': 'executor-model/v1', 'scope': 'remaining_to_candidate_end', 'report_id': 'new-window', 'tokens': {'prompt_tokens': 200, 'completion_tokens': 100}, 'measured': ['llm_tokens'], 'window': {'started_at': decision.ended_at, 'ended_at': end, 'anchor_action_id': decision.action_id, 'complete': True, 'end_event': 'finish_task'}})
        return self.h.close_episode(self.task['task_id'], 'ep1', min_calibration_samples=1)['evaluations'][0]['cost']

    def test_new_anchor_with_no_later_wm_counts_host_tokens(self):
        p = self.initial()
        cost = self.finish_new(p)
        self.assertEqual(cost['per_dim']['output_tokens']['actual'], 100)

    def test_later_plan_next_is_outside_the_candidate_window(self):
        p = self.initial()
        self.predict_c(cost={'output_tokens': 50})
        # The next planning call STARTS the next candidate window, so its own
        # completion tokens are not part of this candidate's cost.
        cost = self.finish_new(p)
        self.assertNotIn('output_tokens', cost.get('per_dim') or {})
        self.assertTrue(any('no complete matching' in reason
                            for reason in cost['observed_fact']['boundary_exclusions']))

    def test_later_standalone_world_model_call_is_also_system_cost(self):
        p = self.initial()
        later = self.h.predict_strategy_outcome(self.task, {'strategy_id': 'S04', 'solver': 'highs', 'method': REUSE}, 'ep1')
        completion = later.trace.model_info['call_usage']['completion_tokens']
        cost = self.finish_new(p)
        self.assertEqual(cost['per_dim']['output_tokens']['actual'], 100 + completion)

    def test_trusted_host_termination_does_not_require_an_extra_finish_action(self):
        p = self.initial()
        cost = self.finish_new(p, action='verify')
        self.assertEqual(cost['observed_fact']['values'].get('output_tokens'), 100)
        self.assertEqual(cost['observed_fact']['window']['end_basis'], 'complete_host_span')

    def test_missing_later_usage_preserves_unknown(self):
        p = self.initial()
        self.provider.usage = None
        self.h.predict_strategy_outcome(self.task, {'strategy_id': 'S04', 'solver': 'highs', 'method': REUSE}, 'ep1')
        cost = self.finish_new(p)
        self.assertNotIn('output_tokens', cost['observed_fact']['values'])
        self.assertTrue(any('completion usage' in reason for reason in cost['observed_fact']['boundary_exclusions']))

    def test_failed_later_call_still_contributes_measured_usage(self):
        p = self.initial()
        self.provider.payload = None
        later = self.h.predict_strategy_outcome(self.task,
            {'strategy_id': 'S04', 'solver': 'highs', 'method': REUSE}, 'ep1')
        self.assertEqual(later.status, 'invalid')
        cost = self.finish_new(p)
        self.assertEqual(cost['per_dim']['output_tokens']['actual'], 107)

if __name__ == "__main__":
    unittest.main()
