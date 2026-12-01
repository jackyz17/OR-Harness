"""Candidate-window C: split boundaries, no-execute observations, isolation.

The build's C now prices ONE candidate implementation (planning completion ->
next real planning start or task termination). These regressions pin the three
audit claims: the windows of successive decisions do not overlap even when the
same ``strategy_id`` is replanned, an implemented-but-never-executed candidate
still yields a real cost observation without a fabricated G/R label, and an
archived task-end or unversioned C fact never enters current calibration,
history or feedback.
"""
import json
import time
import unittest

from g_fixtures import GCase
from c_fixtures import REUSE
from decision_fixtures import planned_prediction, execute_scored

from or_harness.world_model.contracts import (
    COST_CANDIDATE_SCOPE, COST_SYSTEM_WINDOW_VERSION,
)
from or_harness.world_model.cost_signal import conditional_cost_statistics
from or_harness.world_model.history_retrieval import (
    _cost_values_from_pair, global_c_statistics,
)
from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation
from test_c_aggregation_weights import synthetic_prediction


class CandidateWindowCase(GCase):
    def write_script(self, name, *, crash=False):
        from pathlib import Path
        work = Path(self.home) / name
        work.mkdir()
        script = work / "solve.py"
        script.write_text(
            "raise RuntimeError('script bug')\n" if crash else
            "import json\n"
            "result = {'status': 'optimal', 'objective_value': 100,\n"
            "          'objective_bound': 100, 'runtime_seconds': 0.01,\n"
            "          'variables': {'BE': 1, 'CFC': 1}}\n"
            "with open('result.json', 'w') as f:\n"
            "    json.dump(result, f)\n")
        return str(script), str(work)

    def decision(self, prediction):
        return self.h.actions.get(prediction.trace.model_info["decision_action_id"])

    def execute(self, prediction, name, *, crash=False):
        script, work = self.write_script(name, crash=crash)
        record = execute_scored(self.h, self.task, "S04", script, work,
                                solver="highs", episode_id="ep1",
                                prediction_id=prediction.prediction_id)
        self.h.record(record)
        return record


class TestCandidateWindows(CandidateWindowCase):
    def test_successive_decisions_split_the_ledger_even_for_the_same_strategy(self):
        self.provider.payload["cost"] = {"tool_calls": 1, "output_tokens": 5}
        first = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": REUSE}, "ep1")
        d1 = self.decision(first)
        ex1 = self.execute(first, "first")
        second = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": REUSE}, "ep1")
        d2 = self.decision(second)
        ex2 = self.execute(second, "second")
        self.assertNotEqual(first.prediction_id, second.prediction_id)
        self.assertEqual(first.candidate.strategy_id, second.candidate.strategy_id)
        end = time.time()
        calls = [
            {"id": "first-model", "kind": "model", "started_at": d1.ended_at + .001,
             "ended_at": d1.ended_at + .002, "prompt_tokens": 100,
             "completion_tokens": 10},
            {"id": "first-tool", "kind": "tool", "started_at": d1.ended_at + .003,
             "ended_at": d1.ended_at + .004},
            {"id": "second-model", "kind": "model", "started_at": d2.ended_at + .001,
             "ended_at": d2.ended_at + .002, "prompt_tokens": 100,
             "completion_tokens": 40},
            {"id": "second-tool", "kind": "tool", "started_at": d2.ended_at + .003,
             "ended_at": d2.ended_at + .004},
        ]
        self.h.report_action("finish_task", self.task, "ep1", started_at=end,
            ended_at=end, host_usage={
                "schema": "or-host-usage/1", "host": "test-host",
                "model": "executor-model/v1", "scope": COST_CANDIDATE_SCOPE,
                "report_id": "one-task-ledger",
                "window": {"started_at": d1.ended_at, "ended_at": end,
                           "complete": True, "end_event": "finish_task"},
                "call_details": calls,
                "call_details_complete": ["tool_calls", "llm_tokens",
                                          "output_tokens"],
                "provenance": {"tool_calls": "provider_usage",
                               "llm_tokens": "provider_usage",
                               "output_tokens": "provider_usage"},
                "measured": ["tool_calls", "llm_tokens", "output_tokens"]})
        result = self.h.close_episode("factory", "ep1", min_calibration_samples=1)
        facts = {e["prediction_id"]: e["cost"]["observed_fact"]
                 for e in result["evaluations"]}
        first_fact, second_fact = facts[first.prediction_id], facts[second.prediction_id]
        # The first window stops where the next planning call STARTS.
        self.assertEqual(first_fact["window"]["end"], d2.started_at)
        self.assertEqual(first_fact["window"]["end_basis"], "next_plan_start")
        self.assertEqual(second_fact["window"]["end_basis"], "finish_task")
        # No overlap: each execution belongs to exactly one candidate window.
        self.assertEqual(first_fact["execution_ids"], [ex1.execution_id])
        self.assertEqual(second_fact["execution_ids"], [ex2.execution_id])
        # The shared ledger is SLICED, so neither window absorbs the other or
        # the next planning call's overhead.
        self.assertEqual(first_fact["values"]["tool_calls"], 1)
        self.assertEqual(second_fact["values"]["tool_calls"], 1)
        self.assertEqual(first_fact["values"]["output_tokens"], 10)
        self.assertEqual(second_fact["values"]["output_tokens"], 40)
        self.assertEqual(first_fact["conditions"]["scope"], COST_CANDIDATE_SCOPE)
        self.assertEqual(first_fact["observation_rule_version"],
                         COST_SYSTEM_WINDOW_VERSION)

    def test_implemented_without_execution_yields_cost_but_no_g_r_label(self):
        prediction = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": REUSE}, "ep1")
        decision = self.decision(prediction)
        choice = self.h.actions.get(
            decision.outcome["implementation_selection_action_id"])
        self.assertIsNone(prediction.trace.model_info.get("bound_action_id"))
        stop = time.time()
        self.h.report_action("model", self.task, "ep1", started_at=stop,
            ended_at=stop, params={"phase": "implementation"}, outcome={
                "implementation_coverage": {
                    "prediction_id": prediction.prediction_id,
                    "from": choice.started_at, "through": stop,
                    "implemented": True, "complete": True,
                    "candidate_complete": True, "observer": "agent transcript",
                    "evidence_refs": ["artifact://solve.py"]}})
        # A new decision abandons this candidate before any formal execution.
        planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S05",
            "solver": "highs", "method": REUSE}, "ep1")
        end = time.time()
        self.h.report_action("finish_task", self.task, "ep1", started_at=end,
                             ended_at=end)
        result = self.h.close_episode("factory", "ep1", min_calibration_samples=1)
        evaluation = next(e for e in result["evaluations"]
                          if e["prediction_id"] == prediction.prediction_id)
        fact = evaluation["cost"]["observed_fact"]
        # Real C observation: the implemented span is measured, with no
        # fabricated execution record behind it.
        self.assertEqual(fact["conditions"]["scope"], COST_CANDIDATE_SCOPE)
        self.assertEqual(fact["window"]["selection_action_id"], choice.action_id)
        self.assertEqual(fact["window"]["end_basis"], "next_plan_start")
        self.assertEqual(fact["execution_ids"], [])
        self.assertIsNotNone(fact["values"].get("remaining_latency_s"))
        self.assertNotIn("tool_calls", fact["values"])
        # No G and no R truth is invented for an execution that never ran.
        self.assertEqual(evaluation["benefit"]["eligibility"], "unobserved")
        self.assertIsNone(evaluation["benefit"].get("observed"))
        self.assertEqual(evaluation["risk"]["observed_units"], {})
        self.assertEqual(evaluation["risk"]["scored"], [])
        self.assertEqual(self.h.bank.count(), 0)
        coverage = result["calibration_summary"]["conditional_cost"]["coverage"]
        self.assertEqual(coverage["remaining_latency_s"]["n_actual"], 1)
        self.assertEqual(coverage["remaining_latency_s"]["n_error"], 1)


class TestArchivedCostIsolation(unittest.TestCase):
    def _fact(self, *, version, scope):
        return {"observation_rule_version": version,
                "conditions": {"scope": scope, "window_coverage": "complete",
                               "retry_observation_rule_version":
                                   "wm-retry-corrective-rounds/1"},
                "values": {"output_tokens": 100},
                "window": {"anchor": 1.0, "end": 2.0},
                "execution_ids": ["ex1"], "source_refs": ["ex1"]}

    def _pair(self, fact, predicted=10):
        return {"task_id": "t", "episode_id": "e", "evaluation_id": "ev",
                "cost_observed_fact": fact,
                "cost_measured": {"output_tokens": {"predicted": predicted,
                                                    "actual": 100}},
                "implementation_observation": {}}

    def test_only_the_current_scope_and_version_count(self):
        current = self._pair(self._fact(version=COST_SYSTEM_WINDOW_VERSION,
                                        scope=COST_CANDIDATE_SCOPE))
        archived_task_end = self._pair(
            self._fact(version="wm-c-window/2", scope="remaining_to_task_end"))
        wrong_scope = self._pair(
            self._fact(version=COST_SYSTEM_WINDOW_VERSION,
                       scope="remaining_to_task_end"))
        unversioned = self._pair(self._fact(version=None,
                                            scope=COST_CANDIDATE_SCOPE))
        global_c = global_c_statistics([current, archived_task_end,
                                        wrong_scope, unversioned])
        self.assertEqual(global_c["dimensions"]["output_tokens"]["n"], 1)
        self.assertEqual(global_c["n_pairs_with_cost_fact"], 1)
        # The same rule holds for the local-history reader.
        self.assertEqual(_cost_values_from_pair(archived_task_end), {})
        self.assertEqual(_cost_values_from_pair(wrong_scope), {})
        self.assertEqual(_cost_values_from_pair(current),
                         {"output_tokens": 100})

    def test_conditional_cost_counts_only_current_observations(self):
        def sample(index, fact):
            prediction = synthetic_prediction("p" + str(index), {"output_tokens": 10})
            evaluation = StrategyPredictionEvaluation(
                prediction_id=prediction.prediction_id, task_id="t",
                episode_id="e", cost={"observed_fact": fact})
            return (evaluation, prediction)
        stats = conditional_cost_statistics([
            sample(0, self._fact(version=COST_SYSTEM_WINDOW_VERSION,
                                 scope=COST_CANDIDATE_SCOPE)),
            sample(1, self._fact(version="wm-c-window/2",
                                 scope="remaining_to_task_end")),
            sample(2, self._fact(version=COST_SYSTEM_WINDOW_VERSION,
                                 scope="remaining_to_task_end")),
        ], min_samples=1)
        self.assertEqual(stats["coverage"]["output_tokens"]["n_actual"], 1)


if __name__ == "__main__":
    unittest.main()
