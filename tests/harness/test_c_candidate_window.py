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

    def execute(self, prediction, name, *, crash=False, episode="ep1"):
        script, work = self.write_script(name, crash=crash)
        record = execute_scored(self.h, self.task, "S04", script, work,
                                solver="highs", episode_id=episode,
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
        self.assertEqual(fact["window"]["end_basis"], "implementation_complete")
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


    def test_implemented_candidate_with_correction_observes_all_four_dimensions(self):
        # No formal execution ever runs. The host reports a real defect, a
        # started correction, one complete ledger and complete coverage; C
        # must observe latency, output tokens, tool calls and retries without
        # fabricating an execution record.
        self.provider.payload["cost"] = {"tool_calls": 1, "output_tokens": 5,
                                         "retries": 1}
        prediction = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": REUSE}, "ep1")
        decision = self.decision(prediction)
        choice = self.h.actions.get(
            decision.outcome["implementation_selection_action_id"])
        started = time.time()
        self.h.report_action("model", self.task, "ep1", started_at=started,
            ended_at=started, params={"phase": "implementation"}, outcome={
                "implementation_facts": [{
                    "selection_action_id": choice.action_id,
                    "event_id": "local-defect", "occurred_at": started,
                    "phase": "pre_execute", "classification": "implementation",
                    "confirmed": True, "requires_correction": True,
                    "excluded": False, "observer": "agent transcript",
                    "summary": "The first expression build rejected a native scalar.",
                    "evidence_refs": ["artifact://failure.py"],
                    "correction": {"round_id": "round-1",
                                   "started_at": started,
                                   "method": "Normalize the scalar before building.",
                                   "result": "targeted check passed",
                                   "evidence_refs": ["artifact://repair.diff"]}}]})
        later = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S05",
            "solver": "highs", "method": REUSE}, "ep1")
        window_end = self.decision(later).started_at
        end = time.time()
        span = max(window_end - decision.ended_at, 1e-3)
        calls = [
            {"id": "m1", "kind": "model",
             "started_at": decision.ended_at + span * .2,
             "ended_at": decision.ended_at + span * .35,
             "prompt_tokens": 100, "completion_tokens": 40},
            {"id": "t1", "kind": "tool",
             "started_at": decision.ended_at + span * .4,
             "ended_at": decision.ended_at + span * .55},
        ]
        self.h.report_action("finish_task", self.task, "ep1", ended_at=end, outcome={
            "correction_coverage": {"from": decision.started_at, "through": end,
                                    "complete": True, "observer": "agent transcript",
                                    "evidence_refs": ["host-log:complete-span"]}},
            host_usage={"schema": "or-host-usage/1", "host": "test-host",
                "model": "executor-model/v1", "scope": COST_CANDIDATE_SCOPE,
                "measured": ["tool_calls", "llm_tokens", "output_tokens"],
                "window": {"started_at": decision.ended_at, "ended_at": end,
                           "complete": True, "end_event": "finish_task"},
                "call_details": calls,
                "call_details_complete": ["tool_calls", "llm_tokens",
                                          "output_tokens"],
                "provenance": {"tool_calls": "provider_usage",
                               "llm_tokens": "provider_usage",
                               "output_tokens": "provider_usage"}})
        result = self.h.close_episode("factory", "ep1", min_calibration_samples=1)
        evaluation = next(e for e in result["evaluations"]
                          if e["prediction_id"] == prediction.prediction_id)
        fact = evaluation["cost"]["observed_fact"]
        self.assertEqual(fact["window"]["end_basis"], "next_plan_start")
        self.assertEqual(fact["execution_ids"], [])
        self.assertEqual(self.h.bank.count(), 0)
        self.assertEqual(fact["values"]["tool_calls"], 1)
        self.assertEqual(fact["values"]["output_tokens"], 40)
        self.assertEqual(fact["values"]["retries"], 1)
        self.assertGreater(fact["values"]["remaining_latency_s"], 0)
        self.assertTrue({"remaining_latency_s", "output_tokens",
                         "tool_calls", "retries"} <= set(fact["values"]))
        coverage = result["calibration_summary"]["conditional_cost"]["coverage"]
        for dim in ("remaining_latency_s", "output_tokens", "tool_calls", "retries"):
            self.assertEqual(coverage[dim]["n_actual"], 1, dim)
        # No G/R truth is invented for a candidate that never executed.
        self.assertEqual(evaluation["benefit"]["eligibility"], "unobserved")
        self.assertEqual(evaluation["risk"]["observed_units"], {})


class TestHostObservationCompleteness(CandidateWindowCase):
    """A complete dimension needs a trusted declaration, never an inference."""

    def settle_with_ledger(self, calls, *, declared, episode="ep1"):
        self.provider.payload["cost"] = {"tool_calls": 1, "output_tokens": 5}
        prediction = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": REUSE}, episode)
        self.execute(prediction, "ledger-" + episode, episode=episode)
        end = time.time()
        anchor = self.decision(prediction).ended_at
        report = {"schema": "or-host-usage/1", "host": "test-host",
                  "model": "executor-model/v1", "scope": COST_CANDIDATE_SCOPE,
                  "measured": ["tool_calls", "output_tokens"],
                  "window": {"started_at": anchor, "ended_at": end,
                             "complete": True, "end_event": "finish_task"},
                  "call_details": calls(anchor, end)}
        if declared is not None:
            report["call_details_complete"] = declared
            report["provenance"] = {dim: "provider_usage" for dim in declared}
        self.h.report_action("finish_task", self.task, episode, started_at=end,
                             ended_at=end, host_usage=report)
        result = self.h.close_episode("factory", episode,
                                      min_calibration_samples=1)
        return result["evaluations"][0]["cost"]

    @staticmethod
    def calls(anchor, end):
        def at(fraction):
            return anchor + (end - anchor) * fraction
        return [
            {"id": "m1", "kind": "model", "started_at": at(.10),
             "ended_at": at(.20), "prompt_tokens": 100, "completion_tokens": 40},
            {"id": "t1", "kind": "tool", "started_at": at(.30), "ended_at": at(.40)},
            {"id": "t2", "kind": "tool", "started_at": at(.50), "ended_at": at(.60)},
        ]

    def test_undeclared_ledger_keeps_only_lower_bounds(self):
        cost = self.settle_with_ledger(self.calls, declared=None)
        values = cost["observed_fact"]["values"]
        self.assertNotIn("tool_calls", values)
        self.assertNotIn("output_tokens", values)
        bounds = cost["observed_fact"]["work_facts"]["call_lower_bounds"]
        self.assertEqual(bounds["tool_calls"], 2)
        self.assertEqual(bounds["output_tokens"], 40)
        self.assertTrue(any("completeness declaration" in reason
                            for reason in cost["observed_fact"]["boundary_exclusions"]))
        self.assertNotIn("tool_calls", cost.get("per_dim") or {})

    def test_declared_ledger_is_a_complete_observation(self):
        cost = self.settle_with_ledger(
            self.calls, declared=["tool_calls", "output_tokens"])
        self.assertEqual(cost["observed_fact"]["values"]["tool_calls"], 2)
        self.assertEqual(cost["observed_fact"]["values"]["output_tokens"], 40)

    def test_different_length_ledgers_serve_the_same_window(self):
        # Two trusted complete ledgers of different spans still describe the
        # SAME candidate window; their in-window calls agree, so this is one
        # observation, not a conflict.
        self.provider.payload["cost"] = {"tool_calls": 1}
        prediction = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": REUSE}, "ep1")
        self.execute(prediction, "two-ledgers")
        anchor = self.decision(prediction).ended_at
        end = time.time()
        inside = {"id": "t-in", "kind": "tool",
                  "started_at": anchor + (end - anchor) * .3,
                  "ended_at": anchor + (end - anchor) * .4}
        outside = {"id": "t-out", "kind": "tool",
                   "started_at": anchor - 1.0, "ended_at": anchor - 0.5}
        for offset, calls, report_id in (
                (1.0, [outside, inside], "long"),
                (0.0, [inside], "short")):
            self.h.report_action("verify", self.task, "ep1",
                started_at=anchor, ended_at=end, outcome={"host_usage": {
                    "schema": "or-host-usage/1", "host": "test-host",
                    "model": "executor-model/v1",
                    "scope": COST_CANDIDATE_SCOPE, "report_id": report_id,
                    "measured": ["tool_calls"],
                    "window": {"started_at": anchor - offset, "ended_at": end,
                               "complete": True, "end_event": "finish_task"},
                    "call_details": calls,
                    "call_details_complete": ["tool_calls"],
                    "provenance": {"tool_calls": "provider_usage"}}})
        self.h.report_action("finish_task", self.task, "ep1",
                             started_at=end, ended_at=end)
        result = self.h.close_episode("factory", "ep1", min_calibration_samples=1)
        fact = result["evaluations"][0]["cost"]["observed_fact"]
        self.assertEqual(fact["values"]["tool_calls"], 1)
        self.assertFalse(any("conflicting" in reason
                             for reason in fact["boundary_exclusions"]))

    def test_declared_empty_ledger_is_a_true_zero(self):
        self.provider.payload["cost"] = {"output_tokens": 1}
        cost = self.settle_with_ledger(
            lambda anchor, end: [], declared=["output_tokens"], episode="ep2")
        self.assertEqual(cost["observed_fact"]["values"]["output_tokens"], 0)
        self.assertEqual(cost["per_dim"]["output_tokens"]["actual"], 0)


class TestCandidateTermination(CandidateWindowCase):
    def settle(self, reports):
        self.provider.payload["cost"] = {"tool_calls": 1}
        prediction = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": REUSE}, "ep1")
        self.execute(prediction, "termination-run")
        anchor = self.decision(prediction).ended_at
        now = time.time()
        for index, (fraction, tools) in enumerate(reports):
            stop = anchor + (now - anchor) * fraction
            self.h.report_action("verify", self.task, "ep1",
                started_at=anchor, ended_at=stop, outcome={"host_usage": {
                    "schema": "or-host-usage/1", "host": "test-host",
                    "model": "executor-model/v1", "scope": COST_CANDIDATE_SCOPE,
                    "report_id": "termination-" + str(index),
                    "measured": ["tool_calls"], "tool_calls": tools,
                    "provenance": {"tool_calls": "provider_usage"},
                    "window": {"started_at": anchor, "ended_at": stop,
                               "complete": True, "end_event": "finish_task"}}})
        result = self.h.close_episode(self.task["task_id"], "ep1",
                                      terminal_state="failed",
                                      min_calibration_samples=1)
        return result["evaluations"][0]["cost"]

    def test_conflicting_host_termination_is_not_stitched(self):
        cost = self.settle([(0.5, 3), (0.9, 20)])
        self.assertEqual(cost["observed_fact"]["values"], {})
        conflict = cost["observed_fact"]["work_facts"]["host_termination_conflict"]
        self.assertEqual(len(conflict), 2)
        self.assertTrue(any("conflicting trusted host termination" in reason
                            for reason in cost["observed_fact"]["boundary_exclusions"]))

    def test_single_host_termination_establishes_the_window(self):
        cost = self.settle([(0.5, 3)])
        fact = cost["observed_fact"]
        self.assertEqual(fact["window"]["end_basis"], "complete_host_span")
        self.assertEqual(fact["values"]["tool_calls"], 3)


class TestAnchorCompatibility(CandidateWindowCase):
    def raw_decision(self, kind):
        action = self.h.actions.begin_action(
            "select_strategy", self.task["task_id"], "ep1",
            params={"kind": kind} if kind else {})
        self.h.actions.end_action(action.action_id, status="completed")
        return self.h.actions.get(action.action_id)

    def test_archived_decision_anchor_keeps_its_original_rule(self):
        from tests.harness.test_c_aggregation_weights import synthetic_prediction
        from or_harness.world_model.episode_closeout import _decision_anchor
        from or_harness.world_model.contracts import COST_CANDIDATE_SCOPE

        decision = self.raw_decision("choose_next")  # not a plan-next action
        archived = synthetic_prediction("anchor-archived", {"output_tokens": 10})
        archived.cost.scope = "remaining_to_task_end"
        archived.cost.prediction_contract = "wm-c-predict/5"
        archived.trace.model_info["cost_window_observation_version"] = "wm-c-window/2"
        archived.trace.model_info["decision_action_id"] = decision.action_id
        anchor, basis = _decision_anchor(self.h, archived, None)
        self.assertEqual((anchor, basis),
                         (decision.ended_at, "decision_action_completion"))

        current = synthetic_prediction("anchor-current", {"output_tokens": 10})
        self.assertEqual(current.cost.scope, COST_CANDIDATE_SCOPE)
        current.trace.model_info["decision_action_id"] = decision.action_id
        self.assertEqual(_decision_anchor(self.h, current, None),
                         (None, "missing_decision_completion"))

    def test_archived_running_decision_is_still_refused(self):
        from tests.harness.test_c_aggregation_weights import synthetic_prediction
        from or_harness.world_model.episode_closeout import _decision_anchor
        action = self.h.actions.begin_action(
            "select_strategy", self.task["task_id"], "ep1",
            params={"kind": "plan_next"})
        archived = synthetic_prediction("anchor-running", {"output_tokens": 10})
        archived.cost.scope = "remaining_to_task_end"
        archived.cost.prediction_contract = "wm-c-predict/5"
        archived.trace.model_info["cost_window_observation_version"] = "wm-c-window/2"
        archived.trace.model_info["decision_action_id"] = action.action_id
        self.assertEqual(_decision_anchor(self.h, archived, None),
                         (None, "missing_decision_completion"))


class TestCostOnlyEvaluationDoesNotChangeR(CandidateWindowCase):
    def test_cost_only_evaluation_is_not_an_r_sample(self):
        from tests.harness.test_c_aggregation_weights import synthetic_prediction
        from or_harness.world_model.contracts import R_OBSERVATION_VERSION
        from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation
        from or_harness.world_model.r_signal import technical_r_statistics

        self.provider.payload["risk"] = {"events": [
            {"event": "implementation_failure", "probability": 0.2}]}
        prediction = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": REUSE}, "ep1")
        self.execute(prediction, "r-sample")
        decision = self.decision(prediction)
        choice = self.h.actions.get(
            decision.outcome["implementation_selection_action_id"])
        stop = time.time()
        self.h.report_action("model", self.task, "ep1", started_at=stop,
            ended_at=stop, params={"phase": "implementation"}, outcome={
                "implementation_coverage": {
                    "prediction_id": prediction.prediction_id,
                    "from": choice.started_at, "through": stop,
                    "implemented": True, "complete": True,
                    "candidate_complete": True, "observer": "agent transcript",
                    "evidence_refs": ["artifact://solve.py"]}})
        planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S05",
            "solver": "highs", "method": REUSE}, "ep1")
        end = time.time()
        self.h.report_action("finish_task", self.task, "ep1", started_at=end,
                             ended_at=end)
        result = self.h.close_episode("factory", "ep1", min_calibration_samples=1)
        technical = result["calibration_summary"]["technical_r"]
        # The executed candidate is the ONE R sample; the cost-only
        # evaluation of the never-executed... here the executed prediction is
        # the bound sample, so the denominators count it once.
        self.assertEqual(technical["events"]["implementation_failure"]["n_asked"], 1)
        # A C-only evaluation added to the same window would leave that count
        # unchanged: R only counts predictions with a bound execution or an
        # observed implementation.
        unbound = synthetic_prediction("c-only", {"tool_calls": 1})
        unbound.trace.model_info["risk_convention"] = {
            "observation_rule_version": R_OBSERVATION_VERSION}
        evaluation = StrategyPredictionEvaluation(
            prediction_id=unbound.prediction_id, task_id="factory",
            episode_id="ep1", risk={"eligibility": "unobserved",
                                    "observed_units": {}})
        stats = technical_r_statistics({}, [(evaluation, unbound)])
        self.assertEqual(stats["events"]["implementation_failure"]["n_asked"], 0)


class TestCloseoutShortCircuit(CandidateWindowCase):
    def test_unselected_predictions_do_not_scan_implementation_facts(self):
        from unittest.mock import patch
        from or_harness.world_model import implementation_facts as facts_module
        from or_harness.world_model.contracts import ActionSpec

        self.provider.payload["cost"] = {"tool_calls": 1}
        self.h.plan_next(self.task, "ep1", candidates=[
            ActionSpec("execute_strategy", self.task["task_id"],
                       strategy_id="S04", solver="highs", method=REUSE),
            ActionSpec("execute_strategy", self.task["task_id"],
                       strategy_id="S05", solver="highs", method=REUSE),
            ActionSpec("execute_strategy", self.task["task_id"],
                       strategy_id="S06", solver="highs", method=REUSE)])
        end = time.time()
        self.h.report_action("finish_task", self.task, "ep1",
                             started_at=end, ended_at=end)
        calls = []
        real = facts_module.implementation_window
        with patch.object(facts_module, "implementation_window",
                          side_effect=lambda *a, **k: calls.append(a) or real(*a, **k)):
            self.h.close_episode("factory", "ep1", min_calibration_samples=1)
        # One decision, three predictions, ONE real selection: only the
        # selected candidate and the R window scan may read implementation
        # facts. A per-prediction scan would show at least three calls.
        self.assertLessEqual(len(calls), 2)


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
