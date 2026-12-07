"""R terminal boundaries and light history projections, with no real model."""
import copy
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from g_fixtures import GCase
from tests.harness import test_build64_implementation as plumbing
from tests.harness.test_stage_e_history_retrieval import (
    _candidate, _context, _history, _pool_row, _r_evaluation,
)
from or_harness.world_model.actions import ActionRecord
from or_harness.world_model.contracts import R_OBSERVATION_VERSION
from or_harness.world_model.implementation_facts import implementation_window
from or_harness.world_model.history_retrieval import (
    _evaluation_fact, select_r_history_evidence,
)
from or_harness.world_model.request_budget import enforce_full_request_budget, trim_evidence_block


class TestTerminalBoundary(unittest.TestCase):
    def setUp(self):
        self.prediction = SimpleNamespace(prediction_id='p', candidate=SimpleNamespace(
            task_id='t', episode_id='e', solver='highs'))
        self.choice = self.action('choice', 'select_strategy', 10, 10,
            parent_action_id='decision', outcome={'kind': 'plan_next_choice',
                'selected': True, 'prediction_id': 'p'})

    def action(self, name, kind, start, end, **kwargs):
        return ActionRecord(name, kind, 't', 'e', start, ended_at=end,
                            **{'status': 'completed', **kwargs})

    def coverage(self, through=20, *, candidate_complete=False, implemented=True):
        return self.action('coverage', 'verify', through, through, outcome={
            'implementation_coverage': {'selection_action_id': 'choice', 'from': 10,
                'through': through, 'complete': True, 'implemented': implemented,
                'candidate_complete': candidate_complete, 'observer': 'test-observer',
                'evidence_refs': ['fixture:complete-span']}})

    def observe(self, *actions, cutoff=30):
        return implementation_window(self.prediction, [self.choice, *actions], cutoff=cutoff)

    def defect(self, classification='implementation', confirmed=True, excluded=False):
        return self.action('defect', 'model', 12, 12, outcome={'implementation_facts': [{
            'event_id': 'defect-1', 'selection_action_id': 'choice', 'prediction_id': 'p',
            'occurred_at': 12, 'classification': classification, 'confirmed': confirmed,
            'requires_correction': True, 'excluded': excluded, 'observer': 'test-observer',
            'evidence_refs': ['fixture:failure-and-repair']}]})

    def test_last_candidate_closes_at_real_finish_with_complete_coverage(self):
        finish = self.action('finish', 'finish_task', 20, 20)
        result = self.observe(self.coverage(), finish)
        self.assertEqual(result['label'], 0)
        self.assertEqual(result['end'], 20)
        self.assertTrue(result['complete'])
        self.assertEqual(result['end_sources'], [{'basis': 'finish_task', 'action_id': 'finish'}])

    def test_defect_is_positive_even_after_successful_repair(self):
        result = self.observe(self.defect(), self.coverage(), self.action('finish', 'finish_task', 20, 20))
        self.assertEqual(result['label'], 1)
        self.assertEqual([f['event_id'] for f in result['facts']], ['defect-1'])

    def test_cutoff_is_not_completion_and_short_coverage_is_unknown(self):
        missing = self.observe(self.coverage())
        self.assertIsNone(missing['end'])
        self.assertIsNone(missing['label'])
        short = self.observe(self.coverage(19), self.action('finish', 'finish_task', 20, 20))
        self.assertEqual(short['end'], 20)
        self.assertIsNone(short['label'])
        self.assertEqual(self.observe(self.defect(), self.coverage())['label'], 1)

    def test_early_completion_and_next_real_plan_keep_their_boundaries(self):
        finish = self.action('finish', 'finish_task', 20, 20)
        early = self.observe(self.coverage(15, candidate_complete=True), finish)
        self.assertEqual((early['end'], early['label']), (15, 0))
        next_plan = self.action('next', 'select_strategy', 18, 19, params={'kind': 'plan_next'})
        result = self.observe(self.coverage(18), next_plan, finish)
        self.assertEqual((result['end'], result['label']), (18, 0))

    def test_foreign_invalid_future_and_hypothetical_finishes_are_ignored(self):
        valid = self.action('finish', 'finish_task', 20, 20)
        variants = [{'task_id': 'other'}, {'episode_id': 'other'}, {'source': 'hypothetical'},
                    {'ended_at': None}, {'ended_at': float('nan')}, {'status': 'running'},
                    {'started_at': 21}, {'started_at': 8, 'ended_at': 9},
                    {'started_at': 31, 'ended_at': 31}]
        for fields in variants:
            with self.subTest(fields=fields):
                finish = copy.deepcopy(valid)
                for key, value in fields.items():
                    setattr(finish, key, value)
                self.assertIsNone(self.observe(self.coverage(), finish)['label'])

    def test_duplicates_do_not_extend_and_crossing_execution_prevents_zero(self):
        finish = self.action('finish', 'finish_task', 20, 20)
        duplicate = self.action('later-finish', 'finish_task', 25, 25)
        self.assertEqual(self.observe(self.coverage(), finish, finish, duplicate)['end'], 20)
        execute = self.action('execution', 'execute_strategy', 15, 21,
            params={'decision_choice_action_id': 'choice'}, linked_execution_id='ex')
        result = self.observe(self.coverage(), execute, finish)
        self.assertIsNone(result['label'])
        self.assertEqual(result['boundary_conflicts'], ['execution'])
        execute.started_at, execute.ended_at = 21, 22
        later = self.observe(self.coverage(), execute, finish, duplicate)
        self.assertIsNone(later['label'])
        self.assertEqual(later['boundary_conflicts'], ['execution'])
        defect = self.defect()
        defect.started_at = defect.ended_at = 22
        defect.outcome['implementation_facts'][0]['occurred_at'] = 22
        contradictory = self.observe(self.coverage(), finish, defect)
        self.assertIsNone(contradictory['label'])
        self.assertEqual(contradictory['boundary_conflicts'], ['defect'])

    def test_termination_and_excluded_nonimplementation_events_do_not_invent_labels(self):
        finish = self.action('cancelled', 'finish_task', 20, 20, status='cancelled')
        self.assertIsNone(self.observe(finish)['label'])
        self.assertIsNone(self.observe(self.coverage(implemented=False), finish)['label'])
        self.assertIsNone(self.observe(self.coverage(), self.defect('unknown'), finish)['label'])
        conflict = self.defect('mathematical')
        conflict.action_id = 'conflicting-source'
        self.assertIsNone(self.observe(self.coverage(), self.defect(), conflict, finish)['label'])
        for classification in ('mathematical', 'acceptance', 'environment', 'framework'):
            with self.subTest(classification=classification):
                self.assertNotEqual(self.observe(self.defect(classification), finish)['label'], 1)
        self.assertNotEqual(self.observe(self.defect(excluded=True), finish)['label'], 1)


class TestRHistoryMaterial(unittest.TestCase):
    def block(self, rows, limit=None):
        candidate = _candidate()
        return select_r_history_evidence(_history(rows, candidate=candidate),
                                         context=_context(), candidate=candidate, limit=limit)

    def row(self, name, label=0, solver='highs'):
        return _pool_row(name, solver=solver, evaluation=_r_evaluation(name, events={
            'implementation_failure': label, 'timeout': 0, 'environment_failure': 0}))

    def test_work_is_complete_and_identifies_actual_or_planned_source(self):
        row = self.row('actual')
        row['method']['actual'] = {'name': ' actual method ', 'steps': [' observed  operation '] + ['x'*500]*4}
        block = self.block([row])
        work = block['cases'][0]['work']
        self.assertEqual(work['source'], 'performed')
        self.assertEqual(work['name'], 'actual method')
        self.assertEqual(work['steps'], [s.strip() for s in row['method']['actual']['steps']])
        self.assertEqual(len(work['steps']), 5)
        row['method']['actual'] = None
        planned = self.block([row])['cases'][0]['work']
        self.assertEqual(planned['source'], 'planned')
        self.assertEqual(planned['steps'], ['do the historical work'])
        row['method'] = {}
        self.assertNotIn('work', self.block([row])['cases'][0])

    def test_implementation_known_case_precedes_more_complete_other_events(self):
        unknown, known = self.row('unknown', None), self.row('known', 0)
        known['evaluation']['risk_actual'] = known['evaluation']['risk_actual'][:1]
        known['r_events'] = {'implementation_failure': {'label': None}}
        block = self.block([unknown, known], limit=1)
        self.assertEqual(block['cases'][0]['execution_id'], 'known')
        self.assertEqual(block['cases'][0]['events']['implementation_failure']['label'], 0)
        full = self.block([unknown, known])
        self.assertEqual(len(full['cases']), 2)
        self.assertEqual(full['cases'][1]['events']['timeout']['label'], 0)

    def test_published_label_vocabulary_and_basis_match_effective_facts(self):
        for published, label in (('occurred', 1), ('not_occurred', 0), (None, None)):
            with self.subTest(published=published):
                row = self.row('published')
                event = row['evaluation']['risk_actual'][0]
                event.update(label=published, label_basis='saved window facts')
                result = self.block([row])['cases'][0]['events']['implementation_failure']
                self.assertEqual(result['label'], label)
                self.assertEqual(result['basis'], 'saved window facts')

    def test_delivered_counts_refresh_after_row_trim_and_budget_refusal(self):
        rows = [self.row('known'), self.row('unknown', None), self.row('other', 1, 'ortools')]
        block = self.block(rows)
        def counts(value):
            selection = value['selection']
            return tuple(selection[k] for k in ('n_same_interface_cases',
                'n_known_implementation_labels', 'n_same_interface_known_implementation_labels'))
        self.assertEqual(counts(block), (2, 2, 1))
        frozen = copy.deepcopy(block)
        for budget in (2000, 100):
            trimmed, _ = trim_evidence_block(block, budget, kind='implementation_r_evidence')
            cases = trimmed['cases']
            same = [c for c in cases if c['solver_interface'] == 'highs']
            known = lambda c: c['events']['implementation_failure']['label'] in (0, 1)
            self.assertEqual(counts(trimmed), (len(same), sum(known(c) for c in cases), sum(known(c) for c in same)))
            self.assertEqual(trimmed['selection']['n_included'], len(cases))
        request = {'prediction_context': {'implementation_r_evidence': copy.deepcopy(block)}}
        with patch.dict(os.environ, {'OR_HARNESS_INPUT_BUDGET_TOKENS': '100'}):
            size = enforce_full_request_budget(request, '')
        self.assertFalse(size['sendable'])
        delivered = request['prediction_context']['implementation_r_evidence']
        self.assertEqual(counts(delivered), (0, 0, 0))
        self.assertEqual(delivered['selection']['n_cases_included'], 0)
        self.assertEqual(block, frozen)


class TestHistoricalRRecovery(GCase):
    predict = plumbing.TestBuild64Implementation.predict

    def test_finish_and_coverage_do_not_label_a_foreign_interface_clean(self):
        p, choice = self.predict()
        record = self.run_g(p)
        stop = time.time()
        self.h.report_action('finish_task', self.task, 'ep1', started_at=stop, ended_at=stop, outcome={
            'implementation_coverage': {'prediction_id': p.prediction_id, 'from': choice.started_at,
                'through': stop, 'complete': True, 'implemented': True, 'candidate_complete': False,
                'observer': 'fixture-runner', 'evidence_refs': ['fixture:full-through-task-end']}})
        actions = self.h.actions.query(task_id=self.task['task_id'], episode_id='ep1')
        different_interface = copy.deepcopy(record)
        different_interface.solver = {'name': 'ortools'}
        result = implementation_window(p, actions, [different_interface], cutoff=stop)
        self.assertIsNone(result['label'])
        self.assertFalse(result['complete'])
        self.assertEqual(result['excluded_interface_execution_ids'], [record.execution_id])

    def test_rebuild_recovers_effective_labels_without_rewriting_history(self):
        p, choice = self.predict()
        record = self.run_g(p)
        stop = time.time()
        self.h.report_action('finish_task', self.task, 'ep1', started_at=stop, ended_at=stop, outcome={
            'implementation_coverage': {'prediction_id': p.prediction_id, 'from': choice.started_at,
                'through': stop, 'complete': True, 'implemented': True, 'candidate_complete': False,
                'observer': 'fixture-runner', 'evidence_refs': ['fixture:full-through-task-end']}})
        real = implementation_window
        def old_observation(*args, **kwargs):
            result = real(*args, **kwargs)
            result.update(label=None, complete=False, end=kwargs.get('cutoff'), reason='old missing terminal boundary')
            return result
        with patch('or_harness.world_model.implementation_facts.implementation_window', side_effect=old_observation):
            closed = self.h.close_episode(self.task['task_id'], 'ep1', min_calibration_samples=1)
        evaluation = closed['evaluations'][0]
        self.assertIsNone(evaluation['risk']['implementation_observation']['label'])
        eid = evaluation['evaluation_id']
        key = 'strategy_evaluation|' + eid
        stored = self.h.store.conn.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()[0]
        prediction = self.h.strategy_predictions.get(p.prediction_id).to_dict()
        sent = copy.deepcopy(self.provider.requests)
        from or_harness.world_model.episode_closeout import get_evaluation, paired_feedback_for_context
        original = get_evaluation(self.h.store, eid).to_dict()
        for _ in range(2):
            summary = self.h.calibration_summary(rebuild=True, min_samples=1)
            technical = summary['technical_r']
            event = technical['events']['implementation_failure']
            self.assertEqual((event['not_occurred'], event['unknown'], event['n_scorable']), (1, 0, 1))
            self.assertAlmostEqual(event['mean_brier'], .04)
            self.assertEqual(technical['solver_interface_base_rates']['highs']['occurrence_rate'], 0)
            self.assertEqual(technical['coverage']['n_selected_windows'], 1)
            self.assertTrue(any('risk' in c.get('fields', []) for c in summary['validity_corrections']))
            block = paired_feedback_for_context(self.h)
            fact = block['observation_facts']['rows'][0]
            observed = next(e for e in fact['risk_actual'] if e['event'] == 'implementation_failure')
            self.assertEqual(observed['label'], 'not_occurred')
            local = _pool_row(record.execution_id, evaluation=_evaluation_fact(fact))
            case = select_r_history_evidence(_history([local]), context=_context(), candidate=_candidate())['cases'][0]
            self.assertEqual(case['events']['implementation_failure']['label'], 0)
            self.assertEqual(self.h.store.conn.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()[0], stored)
            self.assertEqual(self.h.strategy_predictions.get(p.prediction_id).to_dict(), prediction)
            self.assertEqual(get_evaluation(self.h.store, eid).to_dict(), original)
            self.assertEqual(self.provider.requests, sent)
            self.assertEqual(summary['n_evaluations_total'], 1)


if __name__ == '__main__':
    unittest.main()
