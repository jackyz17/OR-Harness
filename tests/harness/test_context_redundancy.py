"""Deterministic GCR fitting and send-time deduplication; no real model calls."""
import copy
import json
import unittest
from unittest.mock import patch

from or_harness.strategy.applicability import rule_body, semantic_applicability
from or_harness.strategy.evidence_views import short_rule
from or_harness.world_model.context import RetrievalView, _project_retrieval_for_provider
from or_harness.world_model.contracts import ActionSpec, R_EVENT_DEFINITIONS
from or_harness.world_model.request_budget import (
    _fit_blocks, _size, apply_provider_block_budgets, enforce_full_request_budget,
    trim_evidence_block,
)
from or_harness.world_model.strategy_prediction import STRATEGY_OUTCOME_SYSTEM_PROMPT
from tests.harness.test_applicability_semantics import _rule_entry
from tests.harness.test_prediction_context import ContextCase, RecordingProvider, _task


def budget_fixture():
    from tests.harness.test_stage_e_history_retrieval import TestProviderBudget
    return TestProviderBudget()


def f150_fixture():
    """Synthetic 61,463-character input, not the original F150 observation."""
    blocks = budget_fixture()._gcr_blocks(count=10)
    for key, padding in (('g_candidate_evidence', 2400), ('cost_evidence', 700),
                         ('implementation_r_evidence', 1100)):
        for case in blocks[key]['cases']:
            case['task_excerpt'] += 'x' * padding
    gap = 61463 - sum(_size(block) for block in blocks.values())
    assert gap >= 0
    blocks['g_candidate_evidence']['cases'][-1]['task_excerpt'] += 'x' * gap
    assert sum(_size(block) for block in blocks.values()) == 61463
    return blocks


def strategy_fixture():
    entry = _rule_entry('7',
        '当共享资源与交付窗口同时约束任务时。 ' * 20,
        '保留联合约束，使用接口支持的建模步骤。 ' * 40,
        '保持原题可行域，并检查原题要求。 ' * 20,
        predicates={'resource_coupling': [0.25, 1.]})
    entry.rule.update(body_ref='rule-version:7@1#body', evidence=['ex-1'])
    entry.verification['scope'] = {'state': 'fact_checked', 'rule_version': 1}
    return entry


def strategy_view(entry=None, layer='strategic_knowledge'):
    entry = entry or strategy_fixture()
    content = {
        'entry_id': entry.entry_id, 'strategy_id': entry.strategy_id,
        'rule_body': rule_body(entry), 'knowledge': {
            'rule': short_rule(entry), 'verification': copy.deepcopy(entry.verification)},
        'semantic_applicability': semantic_applicability(entry),
        'machine_applicability': {'state': 'compatible', 'machine_compatible': True},
        'requires_agent_assessment': True, 'adoption_state': 'not_adopted',
        'adoption_note': 'The Agent decides whether to adopt this rule.',
        'verification_state': 'verified', 'evidence_refs': ['ex-1'],
    }
    return RetrievalView(channels_run=['semantic'], hits=[{
        'identity': layer+':'+entry.entry_id, 'layer': layer,
        'evidence_id': entry.entry_id, 'version': 'v1', 'channels': ['semantic'],
        'content': content}],
        structural={'recommendations': []},
        semantic={'execution_evidence': [], 'strategic_knowledge': []})


class TestProgressiveGCRBudget(unittest.TestCase):
    def fit(self, blocks, budget=60000):
        with patch.dict('os.environ', {'OR_HARNESS_GCR_EVIDENCE_CHARS': str(budget)}):
            apply_provider_block_budgets(blocks)
        return blocks['budget_limits']['gcr_evidence']

    def assert_retained(self, before, after):
        validator = budget_fixture()
        for key, block in before.items():
            if len(block['cases']) == len(after[key]['cases']):
                self.assertEqual(block, after[key])
            else:
                validator._assert_coverage_and_globals(block, after[key], key)
                self.assertEqual(after[key]['cases'], block['cases'][:len(after[key]['cases'])])

    def test_fitting_input_stays_byte_identical(self):
        blocks = budget_fixture()._gcr_blocks(padding=50)
        before = copy.deepcopy(blocks)
        report = self.fit(blocks)
        self.assertEqual({key: blocks[key] for key in before}, before)
        self.assertEqual(report['before_chars'], report['after_chars'])
        self.assertEqual(report['rounds'], 0)

    def test_f150_slight_overflow_removes_only_one_whole_tail_case(self):
        blocks = f150_fixture()
        before = copy.deepcopy(blocks)
        report = self.fit(blocks)
        self.assertEqual(report['before_chars'], 61463)
        self.assertEqual(report['rounds'], 1)
        self.assertEqual(len(blocks['g_candidate_evidence']['cases']), 9)
        self.assertEqual(len(blocks['cost_evidence']['cases']), 10)
        self.assertEqual(len(blocks['implementation_r_evidence']['cases']), 10)
        self.assertLessEqual(report['after_chars'], 60000)
        self.assertEqual(report['after_chars'], sum(_size(blocks[key]) for key in before))
        self.assert_retained(before, blocks)

    def test_large_uneven_cases_recompute_sizes_and_switch_blocks(self):
        blocks = budget_fixture()._gcr_blocks(padding=150)
        blocks['g_candidate_evidence']['cases'][-1]['task_excerpt'] += 'large' * 4000
        before = copy.deepcopy(blocks)
        report = self.fit(blocks, 30000)
        self.assertLessEqual(report['after_chars'], 30000)
        self.assertGreater(sum(len(before[k]['cases']) > len(blocks[k]['cases']) for k in before), 1)
        self.assertEqual(report['rounds'], sum(len(before[k]['cases'])-len(blocks[k]['cases']) for k in before))
        self.assert_retained(before, blocks)

    def test_irreducible_statistics_terminate_and_report_the_gap(self):
        blocks = budget_fixture()._gcr_blocks(count=10)
        before = copy.deepcopy(blocks)
        report = self.fit(blocks, 1)
        self.assertTrue(report['over_budget'])
        self.assertEqual(report['rounds'], 30)
        self.assertTrue(all(not blocks[key]['cases'] for key in before))
        self.assert_retained(before, blocks)
        request = {'prediction_context': blocks, 'candidate': {'strategy_id': 'S01'}}
        with patch.dict('os.environ', {'OR_HARNESS_INPUT_BUDGET_TOKENS': '100'}):
            self.assertFalse(enforce_full_request_budget(request, STRATEGY_OUTCOME_SYSTEM_PROMPT)['sendable'])

    def test_non_gcr_pool_keeps_existing_ratio_trimming(self):
        source = {'notes': ['a' * 100, 'b' * 100, 'c' * 100]}
        actual, expected = copy.deepcopy(source), copy.deepcopy(source)
        report = _fit_blocks(actual, ('notes',), 250, kind_for=lambda key: 'generic')
        expected['notes'] = expected['notes'][:1]  # existing 60% list rule
        self.assertEqual(actual, expected)
        self.assertEqual(report['rounds'], 1)


class TestRuleBodyProjection(unittest.TestCase):
    def sent_content(self, view):
        return _project_retrieval_for_provider(view)['hits'][0]['content']

    def test_equal_body_and_when_use_readable_same_hit_targets(self):
        view = strategy_view()
        view.hits[0]['content']['knowledge']['rule']['body']['source'] = 'original recorded source'
        original = copy.deepcopy(view.to_dict())
        content = self.sent_content(view)
        rule = content['knowledge']['rule']
        for key in ('when', 'do', 'expect'):
            self.assertNotIn(key, rule.get('body', {}))
        self.assertEqual(rule['body_content_ref'], 'content.rule_body')
        self.assertEqual(rule['body_ref'], 'rule-version:7@1#body')
        self.assertEqual(rule['body']['predicates'], content['rule_body']['predicates'])
        self.assertEqual(rule['body']['source'], 'original recorded source')
        self.assertEqual(rule['evidence'], ['ex-1'])
        self.assertEqual(content['knowledge']['verification'], original['hits'][0]['content']['knowledge']['verification'])
        self.assertEqual(content['semantic_applicability']['when_ref'], 'content.rule_body.when')
        self.assertNotIn('when', content['semantic_applicability'])
        self.assertTrue(all(isinstance(content['rule_body'][k], str) for k in ('when', 'do', 'expect')))
        for key in ('machine_applicability', 'adoption_note', 'adoption_state', 'requires_agent_assessment', 'evidence_refs'):
            self.assertEqual(content[key], original['hits'][0]['content'][key])
        self.assertEqual(view.to_dict(), original)
        self.assertEqual(json.dumps(content, ensure_ascii=False).count(content['rule_body']['do']), 1)

    def test_whitespace_is_normalized_but_different_content_is_kept(self):
        entry = strategy_fixture()
        entry.rule['body']['do'] = '  Build\n\tand   solve the joint model.  '
        view = strategy_view(entry)
        self.assertIn('body_content_ref', self.sent_content(view)['knowledge']['rule'])
        view.hits[0]['content']['knowledge']['rule']['body']['do'] = 'Use a different method.'
        view.hits[0]['content']['semantic_applicability']['when'] = 'A genuinely different boundary.'
        content = self.sent_content(view)
        self.assertEqual(content['knowledge']['rule']['body']['do'], 'Use a different method.')
        self.assertNotIn('body_content_ref', content['knowledge']['rule'])
        self.assertEqual(content['semantic_applicability']['when'], 'A genuinely different boundary.')
        self.assertNotIn('when_ref', content['semantic_applicability'])

    def test_missing_structured_and_conflicting_references_stay_inline(self):
        for value in (None, '', {'method': 'legacy structured'}, False):
            with self.subTest(value=value):
                view = strategy_view()
                view.hits[0]['content']['knowledge']['rule']['body']['do'] = value
                self.assertNotIn('body_content_ref', self.sent_content(view)['knowledge']['rule'])
        view = strategy_view()
        view.hits[0]['content']['knowledge']['rule']['body_content_ref'] = 'another-reference'
        self.assertIn('do', self.sent_content(view)['knowledge']['rule']['body'])

    def test_unverified_rules_deduplicate_and_execution_evidence_does_not_change(self):
        view = strategy_view()
        view.hits[0]['content']['verification_state'] = 'unverified'
        content = self.sent_content(view)
        self.assertEqual(content['verification_state'], 'unverified')
        self.assertIn('body_content_ref', content['knowledge']['rule'])
        execution_view = strategy_view(layer='execution_evidence')
        content = self.sent_content(execution_view)
        self.assertIn('do', content['knowledge']['rule']['body'])
        self.assertIn('when', content['semantic_applicability'])

    def test_repeated_projection_keeps_references_and_readable_targets(self):
        first = _project_retrieval_for_provider(strategy_view())
        again = _project_retrieval_for_provider(RetrievalView.from_dict(first))
        content = again['hits'][0]['content']
        self.assertEqual(content['knowledge']['rule']['body_content_ref'], 'content.rule_body')
        self.assertEqual(content['semantic_applicability']['when_ref'], 'content.rule_body.when')
        self.assertEqual(content['rule_body'], first['hits'][0]['content']['rule_body'])
        self.assertNotIn('do', content['knowledge']['rule'].get('body', {}))

    def test_later_trimming_keeps_whole_hits_and_their_reference_targets(self):
        view = strategy_view()
        first = copy.deepcopy(view.hits[0])
        view.hits = [dict(copy.deepcopy(first), identity=f'strategic_knowledge:{i}', evidence_id=str(i))
                     for i in range(12)]
        projected = _project_retrieval_for_provider(view)
        trimmed, _ = trim_evidence_block(projected, 20000, kind='retrieval_evidence')
        self.assertLess(len(trimmed['hits']), 12)
        self.assertTrue(trimmed['hits'])
        for hit in trimmed['hits']:
            content = hit['content']
            self.assertEqual(content['knowledge']['rule']['body_content_ref'], 'content.rule_body')
            self.assertEqual(content['semantic_applicability']['when_ref'], 'content.rule_body.when')
            self.assertTrue(content['rule_body']['do'])
            self.assertTrue(content['rule_body']['when'])


class TestPersistentBoundaryAndRiskAuthority(ContextCase):
    def test_projection_does_not_change_the_persisted_strategy(self):
        entry = strategy_fixture()
        eid = self.h.sbank.add(entry)
        from or_harness.strategy.rule_versions import _insert_version
        _insert_version(self.h, entry, entry.rule['body'],
                        {'declared_verification': entry.verification}, 1, state='active')
        before = self.h.sbank.get(eid).to_dict()
        view = strategy_view(self.h.sbank.get(eid))
        _project_retrieval_for_provider(view)
        self.assertEqual(self.h.sbank.get(eid).to_dict(), before)

    def test_real_request_contains_protected_definitions_once(self):
        from or_harness.api import ORHarness
        provider = RecordingProvider()
        h = ORHarness(home=self.home, world_model=provider, embedding=self.backend)
        self.addCleanup(h.close)
        task = _task()
        h.predict_strategy_outcome(task, ActionSpec('execute_strategy', task['task_id'], strategy_id='S01'), 'ep1')
        request = provider.requests[-1]
        self.assertEqual(request['risk_convention']['event_definitions'], R_EVENT_DEFINITIONS)
        serialized = json.dumps(request, ensure_ascii=False)
        for definition in R_EVENT_DEFINITIONS.values():
            self.assertNotIn(definition, STRATEGY_OUTCOME_SYSTEM_PROMPT)
            self.assertEqual(serialized.count(definition), 1)
        self.assertIn('request.risk_convention.event_definitions', STRATEGY_OUTCOME_SYSTEM_PROMPT)
        with patch.dict('os.environ', {'OR_HARNESS_INPUT_BUDGET_TOKENS': '100'}):
            result = enforce_full_request_budget(request, STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertFalse(result['sendable'])
        self.assertEqual(request['risk_convention']['event_definitions'], R_EVENT_DEFINITIONS)
        self.assertEqual(len(provider.requests), 1)


if __name__ == '__main__':
    unittest.main()
