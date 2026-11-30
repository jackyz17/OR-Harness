"""Decision-only C review: synthetic arithmetic and frozen history, no WM calls."""
import copy
import math
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from or_harness.world_model.contracts import RETRIES_FUTURE_VERSION, COST_SYSTEM_WINDOW_VERSION
from or_harness.world_model.cost_signal import decision_cost_scales as wrapped_scales
from or_harness.world_model.history_retrieval import (
    build_history_retrieval, decision_cost_scales, global_c_statistics,
)
from or_harness.world_model.request_budget import trim_evidence_block
from tests.harness.test_c_aggregation_weights import synthetic_prediction, synthetic_scores
from tests.harness.test_stage_e_history_retrieval import _pair


DEFAULTS = {'output_tokens': 15000., 'remaining_latency_s': 350.,
            'tool_calls': 25., 'retries': 1.}
FLOORS = {'output_tokens': 1000., 'remaining_latency_s': 30.,
          'tool_calls': 1., 'retries': 1.}


def context(dimensions=None):
    return SimpleNamespace(created_at=100., history_retrieval={
        'global': {'c': {'observation_rule_version': COST_SYSTEM_WINDOW_VERSION,
                         'dimensions': dimensions or {}}}})


def values(scales):
    return {d: s['peak'] for d, s in scales.items()}


class TestSoftSaturation(unittest.TestCase):
    def normalized(self, dimension, x, scale):
        score = synthetic_scores([synthetic_prediction(costs={dimension: x})],
                                 cost_scales={dimension: scale})[0]
        return score.scoring_basis['cost_normalized_values'][dimension]

    def test_required_output_token_values(self):
        for x, expected in ((0, 0), (7500, 1/3), (15000, .5),
                            (30000, 2/3), (45000, .75), (150000, 10/11)):
            with self.subTest(x=x):
                self.assertAlmostEqual(self.normalized('output_tokens', x, 15000), expected, places=15)

    def test_retries_remain_distinct_above_one(self):
        results = []
        for x, expected in ((0, 0), (.5, 1/3), (1, .5), (2, 2/3), (3, .75), (7, .875)):
            with self.subTest(retries=x):
                results.append(self.normalized('retries', x, 1))
                self.assertAlmostEqual(results[-1], expected, places=15)
        self.assertTrue(all(a < b for a, b in zip(results, results[1:])))

    def test_extreme_finite_values_are_bounded_without_overflow(self):
        largest, smallest = sys.float_info.max, math.ulp(0.)
        for x, scale, expected in ((0., largest, 0.), (largest, largest, .5),
                (largest/2, largest, 1/3), (largest, largest/2, 2/3),
                (smallest, smallest, .5), (largest, smallest, 1.), (smallest, largest, 0.)):
            with self.subTest(x=x, scale=scale):
                n = self.normalized('output_tokens', x, scale)
                self.assertTrue(math.isfinite(n))
                self.assertAlmostEqual(n, expected, places=15)

    def test_normalized_values_are_monotone_and_not_rounded_before_aggregation(self):
        xs = [0., .000001, 1., 7500., 15000., 30000., 150000., 1e9]
        ns = [self.normalized('output_tokens', x, 15000) for x in xs]
        self.assertTrue(all(a < b for a, b in zip(ns, ns[1:])))
        self.assertNotEqual(ns[1], round(ns[1], 6))
        for x, n in zip(xs, ns):
            self.assertAlmostEqual(n, x/(x+15000), places=15)

    def test_invalid_missing_costs_remain_unavailable_for_all_candidates(self):
        for x in (None, -1, math.nan, math.inf, True):
            with self.subTest(x=x):
                a = synthetic_prediction('valid', {'output_tokens': 15000})
                b = synthetic_prediction('invalid', {'output_tokens': 1})
                b.cost.expected.output_tokens = x
                scores = synthetic_scores([a, b], cost_scales={'output_tokens': 15000})
                self.assertTrue(all(s.cost_normalized is None for s in scores))
                self.assertTrue(all(s.scoring_basis['cost_normalized_values'] == {} for s in scores))

    def test_costs_above_old_peak_still_change_c_and_u(self):
        scores = synthetic_scores([synthetic_prediction(str(x), {'retries': x})
                                   for x in (1, 2, 3, 7)], cost_scales={'retries': 1})
        self.assertTrue(all(a.cost_normalized < b.cost_normalized for a, b in zip(scores, scores[1:])))
        self.assertTrue(all(a.utility > b.utility for a, b in zip(scores, scores[1:])))


class TestDynamicCostScales(unittest.TestCase):
    def test_empty_and_one_to_four_observations_use_defaults(self):
        for n in range(5):
            ctx = context({d: {'n': n, 'p50': 90000,
                'observation_rule_version': RETRIES_FUTURE_VERSION} for d in DEFAULTS})
            scales = decision_cost_scales(ctx, [])
            self.assertEqual(values(scales), DEFAULTS)
            self.assertTrue(all(s['source'] == 'cold_start_default' for s in scales.values()))
            self.assertEqual(wrapped_scales(ctx, []), scales)

    def test_five_observations_use_p50_and_independent_floors(self):
        for median in (0., .1, 20000.):
            ctx = context({d: {'n': 5, 'p50': median, 'p90': 1e9,
                'observation_rule_version': RETRIES_FUTURE_VERSION} for d in DEFAULTS})
            scales = decision_cost_scales(ctx, [])
            self.assertEqual(values(scales), {d: max(median, floor) for d, floor in FLOORS.items()})
            self.assertTrue(all(s['source'] == 'pre_decision_measured_history' for s in scales.values()))

    def test_each_dimension_has_its_own_support_and_retry_contract(self):
        ctx = context({'output_tokens': {'n': 5, 'p50': 2000},
                       'tool_calls': {'n': 4, 'p50': 1000},
                       'retries': {'n': 8, 'p50': 9, 'observation_rule_version': 'old'}})
        self.assertEqual(values(decision_cost_scales(ctx, [])), {**DEFAULTS, 'output_tokens': 2000})
        ctx.history_retrieval['global']['c']['dimensions']['retries']['observation_rule_version'] = RETRIES_FUTURE_VERSION
        self.assertEqual(values(decision_cost_scales(ctx, []))['retries'], 9)

    def test_invalid_p50_and_sample_counts_fall_back(self):
        for field, bad in [('p50', x) for x in (None, -1, math.inf, math.nan, True, '5000')] + [
                ('n', x) for x in (None, -1, math.inf, math.nan, True, '5')]:
            with self.subTest(field=field, value=bad):
                stats = {'n': 5, 'p50': 5000, field: bad}
                self.assertEqual(decision_cost_scales(context({'output_tokens': stats}), [])['output_tokens']['peak'], 15000)

    def test_window_updates_but_candidate_values_do_not_set_scales(self):
        ctx = context({'output_tokens': {'n': 5, 'p50': 2000}})
        before = copy.deepcopy(ctx.history_retrieval)
        a = decision_cost_scales(ctx, [synthetic_prediction(costs={'output_tokens': 1})])
        b = decision_cost_scales(ctx, [synthetic_prediction(costs={'output_tokens': 1e308})])
        self.assertEqual(a, b)
        self.assertEqual(ctx.history_retrieval, before)
        ctx.history_retrieval['global']['c']['dimensions']['output_tokens'].update(n=7, p50=4000)
        self.assertEqual(decision_cost_scales(ctx, [])['output_tokens']['peak'], 4000)

    def test_scalar_and_structured_overrides_preserve_other_dynamic_dimensions(self):
        ctx = context({d: {'n': 5, 'p50': 5000,
            'observation_rule_version': RETRIES_FUTURE_VERSION} for d in DEFAULTS})
        for raw, expected in ((.5, .5), ({'peak': 31}, 31), ({'scale': 32}, 32),
                              ({'scale': 33, 'peak': 99}, 33)):
            with self.subTest(raw=raw):
                configured = {'tool_calls': copy.deepcopy(raw)}
                scales = decision_cost_scales(ctx, [], configured)
                score = synthetic_scores([synthetic_prediction()], cost_scales=scales)[0]
                basis = score.scoring_basis
                self.assertEqual(basis['cost_scales']['tool_calls'], expected)
                self.assertEqual(basis['cost_scale_sources']['tool_calls']['source'], 'explicit_plan_limits')
                self.assertEqual(basis['cost_scale_sources']['output_tokens']['source'], 'pre_decision_measured_history')
                self.assertEqual(configured, {'tool_calls': raw})

    def test_invalid_explicit_dimension_is_omitted_without_silent_default(self):
        for raw in (None, 0, -1, True, math.inf, math.nan, '3', {},
                    {'scale': None, 'peak': 30}, {'peak': 30, 'scope': 'attempt'}):
            with self.subTest(raw=raw):
                scales = decision_cost_scales(context(), [], {'tool_calls': raw})
                scores = synthetic_scores([synthetic_prediction()], cost_scales=scales)
                self.assertNotIn('tool_calls', scores[0].scoring_basis['cost_dimensions'])

    def test_invalid_explicit_container_is_rejected_consistently(self):
        for raw in ([], False, 0, '', [1], 'bad'):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, 'cost_scales'):
                    decision_cost_scales(context(), [], raw)
                with self.assertRaisesRegex(ValueError, 'cost_scales'):
                    synthetic_scores([synthetic_prediction()], cost_scales=raw)

    def test_direct_structured_override_has_explicit_audit_provenance(self):
        score = synthetic_scores([synthetic_prediction()], cost_scales={'tool_calls': {'scale': 30}})[0]
        self.assertEqual(score.scoring_basis['cost_scale_sources']['tool_calls']['source'], 'explicit_plan_limits')


class TestFrozenHistoryInputs(unittest.TestCase):
    def test_normal_plan_updates_scales_only_between_decisions_and_survives_tiny_budget(self):
        from or_harness.api import ORHarness
        from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
        from tests.harness.test_c_aggregation_weights import SyntheticProvider
        publication = {'feedback_version': 'wm-pairs/1', 'pairs': [],
            'observation_facts': {'version': 'wm-observation-facts/1', 'rows': []}}
        provider = SyntheticProvider()
        with tempfile.TemporaryDirectory() as home:
            h = ORHarness(home=home, world_model=provider, embedding=LocalHashEmbeddingBackend())
            try:
                for i in range(5):
                    row = _pair('ev'+str(i), cost_values={'output_tokens': 1000+i*1000})
                    row.update(model_identity=h.strategy_predictions.model_identity_label, available_at=1)
                    publication['observation_facts']['rows'].append(row)
                original_predict = provider.predict
                def update_after_first_call(request, timeout_s=None):
                    result = original_predict(request, timeout_s)
                    for row in publication['observation_facts']['rows']:
                        row['cost_observed_fact']['values']['output_tokens'] = 9000
                    return result
                task = {'task_id': 'shared-scales', 'family': 'synthetic', 'text': 'Fixed arithmetic fixture.'}
                with patch('or_harness.world_model.episode_closeout.calibration_summary_for_context', return_value={}), \
                     patch('or_harness.world_model.episode_closeout.paired_feedback_for_context', return_value=publication), \
                     patch.object(provider, 'predict', side_effect=update_after_first_call):
                    first = h.plan_next(task, 'first', candidates=[{'strategy_id': 'a'}, {'strategy_id': 'b'}])
                for row in first['candidates']:
                    source = row['score']['scoring_basis']['cost_scale_sources']['output_tokens']
                    self.assertEqual(source['peak'], 3000)
                    self.assertEqual(source['source'], 'pre_decision_measured_history')
                with patch('or_harness.world_model.episode_closeout.calibration_summary_for_context', return_value={}), \
                     patch('or_harness.world_model.episode_closeout.paired_feedback_for_context', return_value=publication), \
                     patch.dict('os.environ', {'OR_HARNESS_GCR_EVIDENCE_CHARS': '1'}):
                    second = h.plan_next(task, 'second', candidates=[{'strategy_id': 'a'}, {'strategy_id': 'b'}])
                for row in second['candidates']:
                    self.assertEqual(row['score']['scoring_basis']['cost_scales']['output_tokens'], 9000)
                self.assertEqual(first['model_calls_made'], 2)
                self.assertEqual(second['model_calls_made'], 2)
                self.assertEqual(len(provider.requests), 4)
                self.assertEqual(provider.requests[0]['prediction_context']['context_id'],
                                 provider.requests[1]['prediction_context']['context_id'])
                for kind in ('feedback', 'hplus_input', 'feedback_pair'):
                    self.assertEqual(h.store.conn.execute('SELECT count(*) FROM condition_values WHERE kind=?', (kind,)).fetchone()[0], 0)
            finally:
                h.close()

    def test_250_episode_configuration_uses_the_existing_closed_window(self):
        from or_harness.api import ORHarness
        from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
        from or_harness.world_model.episode_closeout import calibration_window
        with tempfile.TemporaryDirectory() as home:
            h = ORHarness(home=home, embedding=LocalHashEmbeddingBackend())
            try:
                with h.store.transaction() as conn:
                    conn.executemany('INSERT INTO episode_closeouts VALUES (?,?,?,?,?,?,?)',
                        [('t'+str(i), 'e'+str(i), float(i), 'solved', '[]', 1, 0) for i in range(251)])
                with patch.dict('os.environ', {'OR_CALIBRATION_WINDOW': '250'}):
                    window = calibration_window(h, readonly=True)
                self.assertEqual(len(window), 250)
                self.assertEqual(window[0]['task_id'], 't250')
                self.assertNotIn('t0', {r['task_id'] for r in window})
            finally:
                h.close()

    def test_only_available_model_matched_facts_feed_the_shared_median(self):
        rows = []
        for i, x in enumerate((1000, 2000, 3000, 4000, 5000, 900000, 900000, None)):
            row = _pair('ev'+str(i), cost_values={'output_tokens': x, 'retries': 7},
                        retry_rule='old' if i < 5 else RETRIES_FUTURE_VERSION)
            row.update(model_identity='own' if i != 6 else 'other', available_at=1 if i != 5 else 101)
            rows.append(row)
        publication = {'pairs': [], 'observation_facts': {'version': 'wm-observation-facts/1', 'rows': rows}}
        harness = SimpleNamespace(embedding_index=None, strategy_predictions=SimpleNamespace(model_identity_label='own'))
        history = build_history_retrieval(harness, task={'task_id': 'new'}, profile=None,
                                         cutoff=100, paired_feedback=publication)
        self.assertEqual(history['global']['c']['dimensions']['output_tokens']['n'], 5)
        ctx = context()
        ctx.history_retrieval = history
        scales = decision_cost_scales(ctx, [])
        self.assertEqual(scales['output_tokens']['peak'], 3000)
        self.assertEqual(scales['retries']['source'], 'cold_start_default')

    def test_request_trimming_does_not_mutate_framework_scale_inputs(self):
        pairs = [_pair('ev'+str(i), cost_values={'output_tokens': 2000+i*1000, 'retries': i},
                       retry_rule=RETRIES_FUTURE_VERSION) for i in range(5)]
        stats = global_c_statistics(pairs)
        ctx = context(stats['dimensions'])
        before = copy.deepcopy(ctx.history_retrieval)
        scales = decision_cost_scales(ctx, [])
        block = {'global_cost': stats, 'cases': [
            {'execution_id': 'ex'+str(i), 'grade': 'strict', 'cost': {'output_tokens': 2000+i*1000},
             'task': 'long task '*1000} for i in range(10)]}
        trimmed, _ = trim_evidence_block(block, 2000, kind='cost_evidence')
        self.assertLess(len(trimmed.get('cases', [])), len(block['cases']))
        self.assertEqual(ctx.history_retrieval, before)
        self.assertEqual(decision_cost_scales(ctx, []), scales)
        self.assertEqual(scales['output_tokens']['peak'], 4000)


if __name__ == '__main__':
    unittest.main()
