"""Runtime histories expire; compact H+ dependencies outlive only real users."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from or_harness.api import ORHarness
from or_harness.core.evidence_encoding import share_values, resolve_values
from or_harness.world_model.conditions import (
    ContextExpired, expire_contexts, get_value, lease_context, put_value,
    release_context,
)
from or_harness.world_model.contracts import ActionSpec
from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
from or_harness.world_model.hplus import (
    configure, freeze_signal, get_job, jobs, _release_unused_input,
)
from tests.harness import test_prediction_context as context_tests
from tests.harness import test_hplus_binary as binary_tests


TASK = {'task_id': 'runtime-input', 'family': 'routing', 'text': 'A fixed current task.'}


def history_context(harness, revision=0, padding=30000):
    from tests.harness.test_stage_e_history_retrieval import _pair
    from or_harness.world_model.contracts import R_OBSERVATION_VERSION
    pair = _pair('historical-evaluation', cost_values={
        'output_tokens': 1200, 'remaining_latency_s': 10, 'tool_calls': 3, 'retries': 0},
        risk={'implementation_failure': (.3, 1)})
    pair.update(prediction_id='historical-prediction', method_planned={
        'name': 'joint selection', 'steps': ['Preserve the joint constraints.']},
        execution_ids=['historical-execution'], scope='attempt')
    pair['benefit']['observed'] = revision % 2
    block = {'feedback_version': 'wm-pairs/1', 'pairs': [pair],
             'n_pairs_total': 1, 'n_pairs_included': 1, 'n_pairs_omitted': 0,
             'model_identity': harness.strategy_predictions.model_identity_label}
    calibration = {'calibration_version': 'wm-calib/2', 'n_evaluations_total': 1,
        'groups': {}, 'conditional_cost': {'cases': [
            {'evaluation_id': 'historical-evaluation', 'revision': revision, 'audit': 'cost facts ' * padding}]},
        'technical_r': {'observation_rule_version': R_OBSERVATION_VERSION,
                        'events': {}}, 'published_at': 1.}
    with patch('or_harness.world_model.episode_closeout.calibration_summary_for_context', return_value=calibration), \
         patch('or_harness.world_model.episode_closeout.paired_feedback_for_context', return_value=block):
        return harness.build_prediction_context(TASK, 'e', candidates=[
            ActionSpec('execute_strategy', TASK['task_id'], strategy_id='S01',
                       method={'name': 'joint selection', 'steps': ['Preserve joint constraints.']})])


class TestRuntimeHistories(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.provider = context_tests.RecordingProvider()
        self.h = ORHarness(home=self.tmp.name, world_model=self.provider,
                           embedding=LocalHashEmbeddingBackend())
        self.addCleanup(self.h.close)

    def count_kind(self, kind):
        return self.h.store.conn.execute('SELECT count(*) FROM condition_values WHERE kind=?', (kind,)).fetchone()[0]

    def test_history_is_frozen_in_runtime_and_manifest_is_only_audit(self):
        ctx = history_context(self.h)
        loaded = self.h.get_prediction_context(ctx.context_id)
        self.assertEqual(loaded.to_dict(), ctx.to_dict())
        header = self.h.store.loads(self.h.store.get_prediction_context(ctx.context_id))
        self.assertEqual(header['feedback_versions']['calibration']['storage'], 'runtime_only')
        self.assertNotIn('cost facts', json.dumps(header))
        self.assertEqual(header['feedback_versions']['paired']['selected_pair_ids'], ['historical-evaluation'])
        self.assertEqual(self.count_kind('feedback'), 0)
        self.assertEqual(self.count_kind('feedback_pair'), 0)
        release_context(self.h.store, ctx.context_id)
        header = self.h.store.loads(self.h.store.get_prediction_context(ctx.context_id))
        self.assertEqual(header['runtime_body']['state'], 'released')
        with self.assertRaisesRegex(ContextExpired, 'expired or consumed'):
            self.h.get_prediction_context(ctx.context_id)

    def test_real_revision_and_last_context_release_keep_other_frozen_values(self):
        a, b = history_context(self.h, 0), history_context(self.h, 1)
        self.assertEqual(self.h.get_prediction_context(a.context_id).paired_feedback['pairs'][0]['benefit']['observed'], 0)
        self.assertEqual(self.h.get_prediction_context(b.context_id).paired_feedback['pairs'][0]['benefit']['observed'], 1)
        release_context(self.h.store, a.context_id)
        self.assertEqual(self.h.get_prediction_context(b.context_id).to_dict(), b.to_dict())
        release_context(self.h.store, b.context_id)
        self.assertEqual(self.h.store.conn.execute('SELECT count(*) FROM runtime_inputs').fetchone()[0], 0)
        self.assertEqual(self.count_kind('feedback_pair'), 0)

    def test_release_is_deferred_until_the_last_real_lease_ends(self):
        ctx = history_context(self.h)
        with lease_context(self.h.store, ctx):
            with lease_context(self.h.store, ctx):
                self.h.store.conn.execute('UPDATE runtime_inputs SET expires_at=0 WHERE context_id=?', (ctx.context_id,))
                self.assertFalse(release_context(self.h.store, ctx.context_id, reason='closed'))
                expire_contexts(self.h.store)
                self.assertEqual(self.h.get_prediction_context(ctx.context_id).paired_feedback, ctx.paired_feedback)
            self.assertIsNotNone(self.h.get_prediction_context(ctx.context_id))
        with self.assertRaises(ContextExpired):
            self.h.get_prediction_context(ctx.context_id)
        header = self.h.store.loads(self.h.store.get_prediction_context(ctx.context_id))
        self.assertEqual(header['lifecycle'], 'closed')

    def test_expiry_removes_new_history_bodies(self):
        ctx = history_context(self.h)
        self.h.store.conn.execute('UPDATE runtime_inputs SET expires_at=0 WHERE context_id=?', (ctx.context_id,))
        expire_contexts(self.h.store)
        with self.assertRaises(ContextExpired):
            self.h.get_prediction_context(ctx.context_id)
        self.assertEqual(self.count_kind('feedback'), 0)

    def test_pair_variants_do_not_create_permanent_projection_objects(self):
        pair = history_context(self.h).paired_feedback['pairs'][0]
        for index in range(20):
            variant = {**copy.deepcopy(pair), 'selected_reason': ['query '+str(index)],
                       'relevance': index, 'reduced': bool(index % 2)}
            encoded = share_values(self.h.store, {'pairs': [variant]})
            self.assertEqual(resolve_values(self.h.store, encoded), {'pairs': [variant]})
        self.assertEqual(self.count_kind('feedback_pair'), 0)

    def test_legacy_shared_feedback_remains_readable_and_is_not_cleaned(self):
        ctx = history_context(self.h)
        pair = ctx.paired_feedback['pairs'][0]
        with self.h.store.transaction() as conn:
            pair_ref = put_value(conn, self.h.store, 'feedback_pair', pair)
            legacy_ref = put_value(conn, self.h.store, 'feedback', {'pairs': [{'$shared': pair_ref}]})
        expected = {'pairs': [pair]}
        self.assertEqual(get_value(self.h.store, legacy_ref), expected)
        release_context(self.h.store, ctx.context_id)
        self.assertEqual(get_value(self.h.store, legacy_ref), expected)
        self.assertEqual(self.count_kind('feedback_pair'), 1)

    def test_multiple_candidates_share_the_exact_runtime_input(self):
        ctx = history_context(self.h)
        for sid in ('S01', 'S02'):
            self.h.predict_strategy_outcome(TASK, ActionSpec('execute_strategy', TASK['task_id'], strategy_id=sid),
                                           'e', context=ctx)
        a, b = self.provider.requests
        self.assertEqual(a['prediction_context'], b['prediction_context'])
        self.assertEqual(a['output_contract'], b['output_contract'])
        release_context(self.h.store, ctx.context_id)
        self.assertEqual(self.count_kind('hplus_input'), 0)

    def test_many_closed_inputs_do_not_accumulate_any_of_the_three_payloads(self):
        for index in range(12):
            ctx = history_context(self.h, index)
            self.h.predict_strategy_outcome(TASK, ActionSpec('execute_strategy', TASK['task_id'], strategy_id='S01'),
                                           'e', context=ctx)
            release_context(self.h.store, ctx.context_id)
        for kind in ('feedback', 'hplus_input', 'feedback_pair', 'evidence'):
            self.assertEqual(self.count_kind(kind), 0)
        self.assertEqual(self.h.store.conn.execute('SELECT count(*) FROM runtime_inputs').fetchone()[0], 0)
        self.assertEqual(self.h.bank.count(), 0)
        self.assertEqual(len(self.provider.requests), 12)


class TestHplusInputDependencies(binary_tests.BinaryCase):
    def test_repeat_freeze_keeps_one_compact_baseline_and_frozen_hypothesis(self):
        p, task = self.predict('repeat-freeze', 1)
        signal = copy.deepcopy(p.trace.model_info['hplus'])
        baseline = get_value(self.h.store, signal['input_ref'])
        self.assertEqual(baseline['version'], 'hplus-baseline/1')
        self.assertEqual(baseline['hypothesis'], p.capability_gain.to_dict())
        self.assertNotIn('prediction_execution_pairs', baseline)
        self.assertNotIn('strategy_outcome_calibration', baseline)
        from types import SimpleNamespace
        context = SimpleNamespace(snapshot_id=signal['snapshot_id'], context_id=signal['context_id'],
                                  joint=SimpleNamespace(profile={}))
        with patch('or_harness.world_model.hplus.put_value') as save:
            freeze_signal(self.h, p, context, {'prediction_context': {'changed': 'must not be saved'}})
        save.assert_not_called()
        self.assertEqual(p.trace.model_info['hplus'], signal)

    def test_pending_and_completed_reviews_retain_real_baseline_dependencies(self):
        p, record, closed = self.closed('retained-review', 1)
        job = get_job(self.h, closed['induction_schedule']['pending_ids'][0])
        baseline = get_value(self.h.store, job['signal']['source_snapshot_ref'])
        _release_unused_input(self.h, p, job)
        self.assertEqual(get_value(self.h.store, job['signal']['source_snapshot_ref']), baseline)
        self.empty(job['induction_id'])
        finished = get_job(self.h, job['induction_id'])
        self.assertEqual(finished['state'], 'completed')
        self.assertEqual(get_value(self.h.store, finished['signal']['source_snapshot_ref']), baseline)
        self.assertTrue(get_value(self.h.store, finished['receipt_ref']))

    def test_unexecuted_positive_drops_only_its_unused_new_baseline(self):
        p, task = self.predict('never-executed', 1)
        ref = p.trace.model_info['hplus']['source_snapshot_ref']
        self.h.close_episode(task['task_id'], task['task_id'])
        saved = self.h.strategy_predictions.get(p.prediction_id).trace.model_info['hplus']
        self.assertEqual(saved['decision'], 1)
        self.assertNotIn('input_ref', saved)
        self.assertEqual(saved['input_state'], 'released_unused')
        self.assertIsNone(self.h.store.conn.execute('SELECT 1 FROM condition_values WHERE value_id=?', (ref,)).fetchone())

    def test_skipped_random_job_releases_its_unused_baseline(self):
        configure(self.h, 'random')
        p, record, closed = self.closed('not-randomly-allocated', 1)
        job = jobs(self.h)[0]
        self.assertEqual(job['state'], 'skipped')
        self.assertNotIn('source_snapshot_ref', job['signal'])
        self.assertEqual(job['signal']['decision'], 1)
        self.assertEqual(self.h.store.conn.execute("SELECT count(*) FROM condition_values WHERE kind='hplus_input'").fetchone()[0], 0)

    def test_a_recorded_functional_consumer_prevents_baseline_deletion(self):
        p, task = self.predict('referenced-baseline', 1)
        ref = p.trace.model_info['hplus']['source_snapshot_ref']
        baseline = get_value(self.h.store, ref)
        with self.h.store.transaction() as conn:
            dependency = put_value(conn, self.h.store, 'hplus_comparison', {'evidence_refs': [ref]})
        self.h.close_episode(task['task_id'], task['task_id'])
        self.assertEqual(get_value(self.h.store, dependency)['evidence_refs'], [ref])
        self.assertEqual(get_value(self.h.store, ref), baseline)


class TestControlModeBaselines(unittest.TestCase):
    def test_zero_and_frozen_modes_have_distinct_real_material_needs(self):
        for branch, decision, retained in (
                ('hplus', 0, False), ('hplus', 1, True), ('nohplus', 0, True),
                ('random', 0, True), ('frozen', 1, False), ('manual', 1, False)):
            with self.subTest(branch=branch, decision=decision), tempfile.TemporaryDirectory() as home:
                from or_harness.core.schema import StrategicEntry
                from or_harness.world_model.hplus import frozen_rules
                provider = binary_tests.BinaryProvider()
                provider.gain['decision'] = decision
                h = ORHarness(home=home, world_model=provider, embedding=LocalHashEmbeddingBackend())
                try:
                    configure(h, branch)
                    eid = h.sbank.add(StrategicEntry(entry_id='', strategy_id='S01', pattern={'predicates': {}},
                        claim={'text': 'Frozen earlier knowledge.', 'method': {'steps': ['Earlier action']}},
                        verification={'state': 'verified'}))
                    ctx = h.build_prediction_context(TASK, 'e', candidates=[ActionSpec(
                        'execute_strategy', TASK['task_id'], strategy_id='S01')])
                    p = h.predict_strategy_outcome(TASK, ActionSpec('execute_strategy', TASK['task_id'], strategy_id='S01'),
                                                   'e', context=ctx)
                    signal = p.trace.model_info['hplus']
                    self.assertEqual(signal['decision'], decision)
                    self.assertEqual(bool(signal.get('input_ref')), retained)
                    self.assertEqual(h.store.conn.execute("SELECT count(*) FROM condition_values WHERE kind='hplus_input'").fetchone()[0], 0)
                    if retained:
                        original = frozen_rules(h, {'signal': signal})
                        self.assertEqual(len(original), 1)
                        entry = h.sbank.get(eid)
                        entry.claim['text'] = 'Future replacement must stay out.'
                        h.sbank.update(entry)
                        # Rehydration allocates a read timestamp, not a new rule.
                        stable = lambda r: {k: v for k, v in r.to_dict().items() if k != 'created_at'}
                        self.assertEqual([stable(r) for r in frozen_rules(h, {'signal': signal})],
                                         [stable(r) for r in original])
                    self.assertEqual(len(provider.requests), 1)
                finally:
                    h.close()

    def test_a_missing_control_baseline_is_not_rebuilt_from_today(self):
        from or_harness.world_model.hplus import frozen_rules
        with self.assertRaisesRegex(ValueError, 'current knowledge cannot replace'):
            frozen_rules(None, {'signal': {}})


if __name__ == '__main__':
    unittest.main()
