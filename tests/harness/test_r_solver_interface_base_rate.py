"""Interface rates use observed windows; scripted forecasts test delivery only."""
import copy
import json
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from decision_fixtures import planned_prediction
from or_harness.adapters.solver import canonical_solver_interface
from g_fixtures import GCase, COUPLED
from or_harness.world_model.contracts import (
    R_CONVENTION, R_OBSERVATION_VERSION, R_FORMAL_OBSERVATION_VERSION,
    RiskStatement,
)
from or_harness.world_model.history_retrieval import (
    global_r_statistics, select_r_history_evidence,
)
from or_harness.world_model.r_signal import technical_r_statistics
from or_harness.world_model.request_budget import (
    enforce_full_request_budget, measure_request, trim_evidence_block,
)
from or_harness.world_model.strategy_prediction import STRATEGY_OUTCOME_SYSTEM_PROMPT


def sample(interface, label, episode, selection, *, probability=.99,
           rule=R_OBSERVATION_VERSION, implemented=True, structure=None):
    fact = {
        'observation_rule_version': rule, 'label': label,
        'selection_action_id': selection, 'implemented': implemented,
        'solver_interface': interface, 'structure': structure,
        'r_events': {'implementation_failure': {'label': label}},
    }
    from or_harness.world_model.execution_policy import configured_policy
    prediction = SimpleNamespace(
        prediction_id='p-' + str(selection),
        candidate=SimpleNamespace(solver=interface),
        trace=SimpleNamespace(model_info={'risk_convention': copy.deepcopy(R_CONVENTION), 'execution_policy': configured_policy()}),
        risk=RiskStatement.from_dict({'events': [
            {'event': 'implementation_failure', 'probability': probability}]}))
    evaluation = SimpleNamespace(task_id='task', episode_id=episode,
                                 risk={'implementation_observation': fact})
    return evaluation, prediction


class TestInterfaceObservedStatistics(unittest.TestCase):
    def test_rates_follow_labels_not_forecasts_or_retrieved_pool(self):
        samples = [sample('highspy', 1, 'a', 'a'),
                   sample('highspy', 0, 'b', 'b'),
                   sample('ortools', 0, 'c', 'c'),
                   sample('ortools', 0, 'd', 'd')]
        stats = technical_r_statistics({}, samples, min_samples=2)
        rates = stats['solver_interface_base_rates']
        self.assertEqual(rates['highs']['occurrence_rate'], .5)
        self.assertEqual(rates['ortools']['occurrence_rate'], 0)
        self.assertTrue(all(r['support'] == 'measured' for r in rates.values()))
        changed = [sample(i, l, e, s, probability=.01)
                   for i, l, e, s in [('highspy', 1, 'a', 'a'), ('highspy', 0, 'b', 'b'),
                                      ('ortools', 0, 'c', 'c'), ('ortools', 0, 'd', 'd')]]
        self.assertEqual(rates, technical_r_statistics({}, changed, min_samples=2)
                         ['solver_interface_base_rates'])
        history = {'global': {'r': global_r_statistics({'technical_r': stats})}, 'pool': []}
        for interface in rates:
            block = select_r_history_evidence(history, context=SimpleNamespace(),
                                             candidate=SimpleNamespace(solver=interface))
            self.assertEqual(block['solver_interface_base_rate'], rates[interface])
            self.assertFalse(block['cases'])
            self.assertNotIn('solver_interface_base_rates', json.dumps(block))

    def test_duplicate_window_and_multiple_structures_share_episode_support(self):
        a = sample('highspy', 1, 'same', 'first', structure={'family': 'routing'})
        b = sample('highspy', 0, 'same', 'second', structure={'family': 'assignment'})
        rate = technical_r_statistics({}, [a, a, b], min_samples=2)['solver_interface_base_rates']['highs']
        self.assertEqual((rate['occurred'], rate['not_occurred'], rate['n_known_labels']), (1, 1, 2))
        self.assertEqual(rate['n_labelled_distinct_episodes'], 1)
        self.assertEqual(rate['support'], 'insufficient_evidence')
        c = sample('highspy', 0, 'other', 'third')
        rate = technical_r_statistics({}, [a, a, b, c], min_samples=2)['solver_interface_base_rates']['highs']
        self.assertEqual(rate['n_labelled_distinct_episodes'], 2)
        self.assertEqual(rate['support'], 'measured')

    def test_unknown_rule_identity_and_unimplemented_boundaries(self):
        legacy = sample('highspy', 0, 'legacy', 'legacy', rule=R_FORMAL_OBSERVATION_VERSION)
        legacy[1].trace.model_info['risk_convention']['observation_rule_version'] = R_FORMAL_OBSERVATION_VERSION
        samples = [sample('highspy', 1, 'a', 'a'), sample('highspy', None, 'b', 'b'),
                   sample('highspy', 0, 'old', 'old', rule=R_FORMAL_OBSERVATION_VERSION),
                   sample('highspy', 0, 'not-implemented', 'skip', implemented=False),
                   sample('highspy', 0, 'unselected', None),
                   sample('ortools', None, 'c', 'c'), sample(None, 1, 'd', 'd'), legacy]
        stats = technical_r_statistics({}, samples, min_samples=2)
        rates = stats['solver_interface_base_rates']
        self.assertEqual(set(rates), {'highs', 'ortools'})
        self.assertEqual((rates['highs']['occurred'], rates['highs']['not_occurred'],
                          rates['highs']['unknown']), (1, 0, 1))
        self.assertEqual(rates['highs']['occurrence_rate'], 1)
        self.assertEqual(rates['highs']['n_labelled_distinct_episodes'], 1)
        self.assertIsNone(rates['ortools']['occurrence_rate'])
        self.assertEqual(rates['ortools']['n_labelled_distinct_episodes'], 0)
        published = global_r_statistics({'technical_r': stats})
        self.assertIsNone(published['solver_interface_base_rates']['ortools']['occurrence_rate'])
        stats['observation_rule_version'] = R_FORMAL_OBSERVATION_VERSION
        self.assertFalse(global_r_statistics({'technical_r': stats}).get('solver_interface_base_rates'))

    def test_old_publication_unknown_interface_and_foreign_entry_degrade(self):
        stats = technical_r_statistics({}, [sample('highspy', 1, 'a', 'a')])
        stats.pop('solver_interface_base_rates')
        history = {'global': {'r': global_r_statistics({'technical_r': stats})}}
        for interface in ('highspy', 'missing', None):
            block = select_r_history_evidence(history, context=SimpleNamespace(),
                                             candidate=SimpleNamespace(solver=interface))
            self.assertIsNone(block['solver_interface_base_rate'])
            self.assertTrue(block['global_event_base_rates'])
        stats['solver_interface_base_rates'] = {'highspy': {
            'solver_interface': 'highspy', 'event': 'implementation_failure',
            'observation_rule_version': R_FORMAL_OBSERVATION_VERSION, 'occurrence_rate': 0}}
        self.assertFalse(global_r_statistics({'technical_r': stats})['solver_interface_base_rates'])

    def test_trim_and_full_request_refusal_keep_canonical_fields(self):
        stats = technical_r_statistics({}, [sample('highspy', None, 'a', 'a')])
        history = {'global': {'r': global_r_statistics({'technical_r': stats})}}
        block = select_r_history_evidence(history, context=SimpleNamespace(),
                                         candidate=SimpleNamespace(solver='highspy'))
        block['cases'] = [{'source_refs': ['x'] * 20, 'reason': 'details' * 100}] * 10
        frozen = copy.deepcopy(block)
        trimmed, _ = trim_evidence_block(block, 100, kind='implementation_r_evidence')
        self.assertEqual(block, frozen)
        self.assertEqual(trimmed['solver_interface_base_rate'], block['solver_interface_base_rate'])
        request = {'prediction_context': {'implementation_r_evidence': trimmed}}
        with patch.dict(os.environ, {'OR_HARNESS_INPUT_BUDGET_TOKENS': '100'}):
            size = enforce_full_request_budget(request, '')
        self.assertFalse(size['sendable'])
        summary = request['prediction_context']['implementation_r_evidence']
        for key in ('global_event_base_rates', 'global_prediction_performance', 'solver_interface_base_rate'):
            self.assertIn(key, summary)
        self.assertEqual(summary['solver_interface_base_rate'], block['solver_interface_base_rate'])
        self.assertIsNone(summary['solver_interface_base_rate']['occurrence_rate'])
        self.assertEqual(summary['global_event_base_rates']['implementation_failure']['unknown'], 1)
        self.assertEqual(summary['global_prediction_performance']['implementation_failure']['n_scorable'], 0)
        self.assertNotIn('events', summary)
        self.assertNotIn('prediction_performance', summary)


class TestInterfaceProviderDelivery(GCase):
    def implement_local(self, interface, episode, *, defect=False):
        p = planned_prediction(self.h, self.task, {
            'action_type': 'execute_strategy', 'strategy_id': 'S04',
            'solver': interface, 'method': COUPLED}, episode)
        choice = self.h.choose_next(p.trace.model_info['decision_action_id'], prediction_id=p.prediction_id)
        choice = self.h.actions.get(choice['action_id'])
        if defect:
            self.h.report_action('model', self.task, episode, outcome={'implementation_facts': [{
                'selection_action_id': choice.action_id, 'event_id': 'api-' + episode,
                'occurred_at': time.time(), 'phase': 'pre_execute', 'classification': 'implementation',
                'confirmed': True, 'requires_correction': True, 'observer': 'fixture-auditor',
                'summary': 'Verified API expression defect, subsequently repaired.',
                'evidence_refs': ['fixture:api-failure', 'fixture:repair-verification']} ]})
        stop = time.time()
        self.h.report_action('verify', self.task, episode, ended_at=stop, outcome={
            'implementation_coverage': {'selection_action_id': choice.action_id,
                'from': choice.started_at, 'through': stop, 'complete': True,
                'implemented': True, 'candidate_complete': True, 'observer': 'fixture-auditor',
                'evidence_refs': ['fixture:complete-implementation-span']}})
        return p

    def request_for(self, interface, episode, *, context=None):
        before = len(self.provider.requests)
        p = self.h.predict_strategy_outcome(self.task, {
            'action_type': 'execute_strategy', 'strategy_id': 'S04',
            'solver': interface, 'method': COUPLED}, episode, context=context)
        self.assertEqual(len(self.provider.requests), before + 1, p.trace.model_info)
        request = self.provider.requests[-1]
        return p, request['prediction_context']['implementation_r_evidence']

    def test_closed_local_windows_deliver_only_matching_rates_and_keep_llm_probability(self):
        for index in range(5):
            for interface in ('highspy', 'ortools'):
                episode = interface + str(index)
                self.task = {**self.task, 'task_id': 'rate-training-' + episode}
                self.implement_local(interface, episode, defect=(interface == 'highspy' and index < 2))
                self.close_g(episode)
        self.assertEqual(self.h.bank.count(), 0)  # no formal receipts or memory writes
        stats = self.h.calibration_summary()['technical_r']['solver_interface_base_rates']
        before_calls = len(self.provider.requests)
        for interface, expected in (('highspy', .4), ('ortools', 0)):
            prediction, evidence = self.request_for(interface, 'next-' + interface)
            rate = evidence['solver_interface_base_rate']
            self.assertEqual(rate, stats[canonical_solver_interface(interface)])
            self.assertEqual(rate['occurrence_rate'], expected)
            self.assertEqual(rate['support'], 'measured')
            self.assertFalse(evidence['cases'])  # full window, empty retrieval pool
            self.assertEqual([e.probability for e in prediction.risk.events], [.2])
            self.assertNotIn('solver_interface_base_rates', json.dumps(self.provider.requests[-1]))
        self.assertEqual(len(self.provider.requests) - before_calls, 2)

    def test_open_closed_and_frozen_context_time_boundaries(self):
        self.implement_local('highspy', 'past', defect=False)
        self.close_g('past')
        frozen = self.h.build_prediction_context(self.task, 'frozen')
        saved = copy.deepcopy(frozen.to_dict())
        self.implement_local('highspy', 'later', defect=True)
        _, open_evidence = self.request_for('highspy', 'before-close')
        self.assertEqual(open_evidence['solver_interface_base_rate']['n_known_labels'], 1)
        self.close_g('later')
        _, future = self.request_for('highspy', 'future')
        self.assertEqual(future['solver_interface_base_rate']['occurrence_rate'], .5)
        _, old = self.request_for('highspy', 'frozen', context=frozen)
        self.assertEqual(old['solver_interface_base_rate']['occurrence_rate'], 0)
        self.assertEqual(old['solver_interface_base_rate']['n_known_labels'], 1)
        self.assertEqual(frozen.to_dict(), saved)
        self.assertEqual(self.h.bank.count(), 0)

    def test_old_frozen_publication_still_reaches_provider(self):
        self.implement_local('highspy', 'past', defect=False)
        self.close_g('past')
        context = self.h.build_prediction_context(self.task, 'old')
        context.history_retrieval['global']['r'].pop('solver_interface_base_rates')
        _, evidence = self.request_for('highspy', 'old', context=context)
        self.assertIsNone(evidence['solver_interface_base_rate'])
        self.assertEqual(evidence['global_event_base_rates']['implementation_failure']['n_known_labels'], 1)

    def test_tight_final_provider_request_preserves_interface_and_budget(self):
        self.implement_local('highspy', 'past', defect=True)
        self.close_g('past')
        _, baseline = self.request_for('highspy', 'baseline')
        tokens = measure_request(self.provider.requests[-1], STRATEGY_OUTCOME_SYSTEM_PROMPT)['tokens'] + 5000
        # Only synthetic case bodies are large. The unified budget must remove
        # rows without replacing global observed facts by an extreme summary.
        original = select_r_history_evidence
        def bulky(*args, **kwargs):
            block = original(*args, **kwargs)
            block['cases'] = [{'execution_id': 'fixture-' + str(i),
                'solver_interface': 'highs', 'events': {'implementation_failure': {'label': 1}},
                'work': {'steps': ['synthetic work detail ' * 250]}} for i in range(10)]
            block['selection'].update(n_pool=10, n_condition_relevant=10)
            return block
        with patch('or_harness.world_model.history_retrieval.select_r_history_evidence', side_effect=bulky), \
             patch('or_harness.world_model.request_budget.input_token_budget', return_value={
                 'tokens': tokens, 'declared_tokens': tokens, 'reserved_output_tokens': 0,
                 'char_bound': tokens * 3, 'chars_per_token': 3, 'source': 'test'}):
            prediction, evidence = self.request_for('highspy', 'tight')
        self.assertNotIn('omitted_for_size', evidence)
        self.assertGreater(len(evidence['cases']), 0)
        self.assertLess(len(evidence['cases']), 10)
        self.assertEqual(evidence['solver_interface_base_rate'], baseline['solver_interface_base_rate'])
        self.assertEqual(evidence['solver_interface_base_rate']['occurred'], 1)
        self.assertEqual(evidence['solver_interface_base_rate']['support'], 'insufficient_evidence')
        self.assertIn('global_event_base_rates', evidence)
        size = prediction.trace.model_info['request_size']
        self.assertTrue(size['sendable'])
        self.assertLessEqual(size['tokens'], size['bound_tokens'])
