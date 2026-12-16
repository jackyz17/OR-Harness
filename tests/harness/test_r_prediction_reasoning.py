"""Synthetic R prompt/wire boundaries, not measured timeout predictions.

Scripted zero/missing probabilities exercise the existing contract. They do
not calibrate a model or prove that a large search must time out.
"""
import copy
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

from or_harness.world_model.contracts import RiskStatement, R_EVENT_DEFINITIONS, R_EVENTS
from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model.strategy_prediction import STRATEGY_OUTCOME_SYSTEM_PROMPT


class TestRiskReasoningPrompt(unittest.TestCase):
    def test_complexity_scope_and_probability_policy_reach_the_actual_provider(self):
        cases = (
            ('simple-lp', ['Solve the small continuous LP with a supported dual certificate.'], [], 0.0),
            ('unpruned-enumeration', ['Enumerate every tuple without pruning.'], [165, 159, 117, 118], None),
            ('pruned-search', ['Use derived feasibility bounds to prune before evaluating residual subproblems.'], [165, 159, 117, 118], None),
            ('branch-and-bound', ['Solve the coupled binary MILP with branch-and-bound and a solver time limit.'], [2] * 30, None),
        )
        provider = HttpChatProvider('https://synthetic.invalid/v1', 'synthetic-build62-model',
                                    'synthetic-key', temperature=0.17, max_output_tokens=512)
        for name, steps, domains, probability in cases:
            with self.subTest(case=name):
                request = {
                    'prediction_protocol': 'wm-so/1',
                    'candidate': {'strategy_id': 'synthetic-' + name,
                                  'method': {'name': name, 'steps': steps},
                                  'config': {'time_limit': 10}},
                    'prediction_context': {
                        'joint_problem': {'text': 'Synthetic pre-execution instance.',
                                          'domain_cardinalities': domains},
                        'execution_constraints': {'executor': {'timeout_seconds': 30}},
                        'implementation_r_evidence': {'cases': []},
                    },
                    'risk_convention': {'event_definitions': copy.deepcopy(R_EVENT_DEFINITIONS)},
                }
                event = {'event': 'timeout', 'basis': 'Scripted fixture; no measured execution throughput.'}
                if probability is not None:
                    event['probability'] = probability
                payload = {'risk': {'events': [event]}}
                response = json.dumps({'choices': [{'message': {
                    'content': json.dumps(payload)}, 'finish_reason': 'stop'}]}).encode()
                frozen = copy.deepcopy(request)
                with patch('or_harness.deadline_http.read_url', return_value=response) as send:
                    result = provider.predict(request, timeout_s=2)
                send.assert_called_once()
                wire = json.loads(send.call_args.args[0].data)
                prompt = wire['messages'][0]['content']
                self.assertEqual(prompt, STRATEGY_OUTCOME_SYSTEM_PROMPT)
                self.assertEqual(json.loads(wire['messages'][1]['content']), frozen)
                self.assertEqual(request, frozen)
                self.assertEqual(wire['model'], 'synthetic-build62-model')
                self.assertEqual(wire['temperature'], 0.17)
                self.assertEqual(wire['max_tokens'], 512)
                self.assertEqual(result['payload'], payload)
                self.assertEqual(RiskStatement.from_dict(result['payload']['risk']).events[0].probability,
                                 probability)
                # Current D.2-G host-candidate timeout semantics, independent of
                # whether a fixture method enumerates or invokes a solver.
                risk_section = prompt.split('R | Which observable events can occur under actual selection?', 1)[1].split('H+ |', 1)[0]
                self.assertIn('execution_constraints.host_wall_clock', risk_section)
                self.assertIn('Neither a solver limit, an Execute limit, an HTTP timeout nor a historical rate fills that gap', risk_section)
                self.assertNotIn('execution_constraints.executor.timeout_seconds', risk_section)
                self.assertIn('implementation_r_evidence.solver_interface_base_rate', risk_section)
                for event_name in R_EVENTS:
                    definition = R_EVENT_DEFINITIONS[event_name]
                    self.assertNotIn(definition, prompt)
                    self.assertEqual(frozen['risk_convention']['event_definitions'][event_name], definition)
                    self.assertEqual(wire['messages'][1]['content'].count(definition), 1)
                self.assertIn('risk_convention.event_definitions', risk_section)
                self.assertIn('maximum over common supported events', risk_section)
                self.assertIn('Do not sum them or compute a joint probability', risk_section)

    def test_synthetic_search_size_is_a_bound_not_a_runtime_label(self):
        # Fixture arithmetic only: no solver or performance claim is made.
        cardinalities = [165, 159, 117, 118]
        self.assertEqual(math.prod(cardinalities), 362_200_410)
        self.assertGreater(math.prod(cardinalities), 300_000_000)
        self.assertNotIn('362200410', STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertNotIn('362,200,410', STRATEGY_OUTCOME_SYSTEM_PROMPT)

    def test_agent_guidance_reuses_evidence_without_extra_cross_task_notes(self):
        root = Path(__file__).resolve().parents[2]
        skill = ' '.join((root / 'SKILL.md').read_text(encoding='utf-8').split())
        checks = ' '.join((root / 'references/self_check.md').read_text(encoding='utf-8').split())
        self.assertIn('Use the configured Harness banks for cross-task memory; per-task scratch files are temporary.', skill)
        self.assertIn('Limit API probes strictly to unconfirmed interface capabilities', skill)
        self.assertIn('Reuse existing code checks, results, derivations and credible solver bounds.', skill)
        self.assertIn('do not regenerate equivalent proofs', checks.lower())
        self.assertIn('Neither H+=1 nor a missing G label requires extra solving', checks)
        self.assertIn('Reuse a sufficient enumeration, bound or analytic proof', checks)


if __name__ == '__main__':
    unittest.main()
