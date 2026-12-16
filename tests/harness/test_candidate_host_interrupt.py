"""Confirmed host stops, candidate permission and versioned risk; no real WM."""
import copy
import io
import json
import time
from contextlib import redirect_stdout
from unittest.mock import patch

from test_candidate_execution import CandidateCase, METHOD
from test_joint_json_schema import MockHttp
from or_harness.api import ORHarness
from or_harness.cli import main
from or_harness.world_model.contracts import ActionSpec, CandidateRef, R_OBSERVATION_VERSION
from or_harness.world_model.execution_policy import execution_actions, selected_attempts, selection
from or_harness.world_model.host_interrupts import wall_clock_condition
from or_harness.world_model.implementation_facts import implementation_window, episode_actions
from or_harness.world_model.r_signal import bound_r_observation, technical_r_statistics
from or_harness.world_model.episode_closeout import summarize_real_outcome, evaluate_strategy_prediction
from or_harness.world_model.hplus import jobs, schedule_episode


class InterruptCase(CandidateCase):
    def report(self, *, phase="pre_execute", cause="wall_clock_timeout", **extra):
        now = time.time()
        return {"process_stopped": True, "cause": cause, "phase": phase, "host_round": 1,
            "occurred_at": now, "stopped_at": now, "elapsed_s": 8., "wall_budget_s": 8.,
            "budget_scope": "host_solve_round",
            "remaining_task_wall_s": 80., "observer": "synthetic host clock",
            "evidence_refs": ["fixture:host-process-stop"], **extra}

    def stop(self, *, report=None, interrupt_id="stop-1", **kwargs):
        return self.h.record_session(self.task["task_id"], "E", reason="host_solve_wall_timeout",
            scope="candidate", interrupt_id=interrupt_id, interrupt=report or self.report(), **kwargs)

    def window(self, prediction):
        return implementation_window(prediction, episode_actions(self.h, self.task["task_id"], "E"))

    def running(self, prediction, *, dispatched):
        started = self.h.begin_action("execute_strategy", self.task, "E", params={
            "strategy_id": prediction.candidate.strategy_id, "solver": prediction.candidate.solver,
            "method_planned": copy.deepcopy(METHOD)})
        self.h._claim_prediction_for_action(prediction.prediction_id, started["action_id"])
        if dispatched:
            self.h.actions.amend_action_params(started["action_id"], formal_execution_started_at=time.time())
        return self.h.actions.get(started["action_id"])


class TestCandidateHostStop(InterruptCase):
    def test_pre_execute_stop_ends_permission_without_execution_or_episode_termination(self):
        prediction = self.plan()
        original = prediction.to_dict()
        report = self.report()
        stopped = self.stop(report=report)
        self.assertTrue(stopped["requires_replan"])
        self.assertIsNone(self.h._episode_termination(self.task["task_id"], "E"))
        self.assertTrue(self.h._budget_gate(self.task["task_id"], "E")["allowed"])
        self.assertEqual(execution_actions(self.h, prediction), [])
        self.assertEqual(self.h.bank.pending(), [])
        self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 1)
        self.assertEqual(self.window(prediction)["end"], report["stopped_at"])
        self.assertEqual(self.h.strategy_predictions.get(prediction.prediction_id).to_dict(), original)
        for kwargs in ({}, {"repair_note": "try resuming", "method": METHOD}):
            with self.assertRaisesRegex(ValueError, "window has ended"):
                self.h.execute(self.task, episode_id="E", prediction_id=prediction.prediction_id,
                    code_path=str(self.code), workspace=str(self.work), **kwargs)
        with self.assertRaisesRegex(ValueError, "terminated by the host"):
            self.h.choose_next(prediction.trace.model_info["decision_action_id"], prediction_id=prediction.prediction_id)
        summary = summarize_real_outcome(self.h, prediction)
        evaluation = evaluate_strategy_prediction(prediction, summary)
        self.assertEqual(evaluation.risk["r_events_observation"]["events"]["timeout"]["label"], 1)
        self.assertNotEqual(evaluation.benefit.get("observed"), 0)
        self.assertEqual(schedule_episode(self.h, self.task["task_id"], "E")["jobs"], [])

    def test_dispatched_execute_settles_real_unknown_result_and_keeps_formal_slot(self):
        prediction = self.plan()
        action = self.running(prediction, dispatched=True)
        self.h.actions.amend_action_cost(action.action_id, tool_calls=1)
        report = self.report(phase="execution")
        stopped = self.stop(report=report)
        ended = self.h.actions.get(action.action_id)
        self.assertEqual(ended.status, "timeout")
        self.assertEqual(ended.ended_at, report["stopped_at"])
        record = self.h.bank.get_pending(ended.linked_execution_id)
        self.assertIsNotNone(record)
        self.assertIsNone(record.quality["feasible"])
        self.assertNotIn("objective", record.quality)
        self.assertIsNone(record.method_actual)
        self.assertEqual(record.failures, [])
        self.assertEqual(len(execution_actions(self.h, prediction)), 1)
        fact = bound_r_observation(self.h, prediction, ended)
        self.assertEqual(fact["r_events"]["timeout"]["label"], 1)
        self.assertIsNone(fact["r_events"]["implementation_failure"]["label"])
        self.assertIsNone(fact["r_events"]["environment_failure"]["label"])
        evaluation = evaluate_strategy_prediction(prediction, summarize_real_outcome(self.h, prediction))
        self.assertIsNone(evaluation.benefit.get("observed"))
        first = schedule_episode(self.h, self.task["task_id"], "E")
        second = schedule_episode(self.h, self.task["task_id"], "E")
        self.assertEqual(len(first["jobs"]), 1)
        self.assertEqual(first["jobs"][0]["induction_id"], second["jobs"][0]["induction_id"])
        self.assertEqual(first["jobs"][0]["execution_ids"], [record.execution_id])
        self.assertEqual(len(jobs(self.h)), 1)
        self.assertEqual(stopped["interrupt"]["phase"], "execution")

    def test_undispatched_reservation_is_released_but_candidate_stays_ended(self):
        prediction = self.plan()
        action = self.running(prediction, dispatched=False)
        self.stop()
        ended = self.h.actions.get(action.action_id)
        self.assertNotEqual(ended.status, "running")
        self.assertTrue(ended.params["execution_not_started"])
        self.assertEqual(execution_actions(self.h, prediction), [])
        self.assertEqual(self.h.bank.pending(), [])
        self.assertEqual(schedule_episode(self.h, self.task["task_id"], "E")["jobs"], [])
        with self.assertRaisesRegex(ValueError, "window has ended"):
            self.execute(prediction)

    def test_staged_success_is_not_rewritten_when_later_verification_is_stopped(self):
        prediction = self.plan()
        record = self.h.execute(self.task, episode_id="E", prediction_id=prediction.prediction_id,
            code_path=str(self.code), workspace=str(self.work))
        self.checked(record)
        before = self.h.bank.get_pending(record.execution_id).to_dict()
        stopped = self.stop(report=self.report(phase="technical_verification"), attempted_execution_id=record.execution_id)
        self.assertEqual(self.h.bank.get_pending(record.execution_id).to_dict(), before)
        self.assertEqual(self.h.actions.get(record.action_id).status, "completed")
        self.assertEqual(stopped["interrupt"]["executions"][0]["result_status"], "optimal")
        self.h.record(self.h.bank.get_pending(record.execution_id))
        summary = summarize_real_outcome(self.h, self.h.strategy_predictions.get(prediction.prediction_id))
        evaluation = evaluate_strategy_prediction(prediction, summary)
        self.assertEqual(evaluation.benefit["observed"], 1)
        self.assertEqual(evaluation.risk["r_events_observation"]["events"]["timeout"]["label"], 1)
        self.assertEqual(len(execution_actions(self.h, prediction)), 1)

    def test_no_selection_produces_only_host_fact_and_cannot_be_a_strategy_action(self):
        stopped = self.stop(report=self.report(phase="planning"))
        self.assertFalse(stopped["candidate_terminated"])
        self.assertIsNone(stopped["interrupt"]["prediction_id"])
        self.assertEqual(selected_attempts(self.h, self.task["task_id"]), [])
        self.assertEqual(self.h.strategy_predictions.query(task_id=self.task["task_id"]), [])
        self.assertEqual(len(self.h.actions.query(action_type="host_interrupt")), 1)
        self.assertEqual(self.h.bank.pending(), [])
        with self.assertRaises(ValueError):
            ActionSpec(action_type="host_interrupt", task_id=self.task["task_id"])

    def test_stage_before_action_link_is_recovered_by_frozen_preconditions_not_latest_record(self):
        prediction = self.plan()
        record = self.h.execute(self.task, episode_id="E", prediction_id=prediction.prediction_id,
            code_path=str(self.code), workspace=str(self.work))
        before = self.h.bank.get_pending(record.execution_id).to_dict()
        # Recreate a stop between stage_pending and end_action/link publication.
        action = self.h.actions.get(record.action_id)
        action.status, action.ended_at, action.linked_execution_id = "running", None, None
        self.h.actions._update(action)
        self.stop(report=self.report(phase="execution"))
        ended = self.h.actions.get(action.action_id)
        self.assertEqual(ended.status, "completed")
        self.assertEqual(ended.linked_execution_id, record.execution_id)
        self.assertEqual(self.h.bank.get_pending(record.execution_id).to_dict(), before)
        self.assertEqual(len(self.h.bank.pending()), 1)
        self.assertEqual(len(execution_actions(self.h, prediction)), 1)

    def test_interrupted_inflight_planning_is_ended_without_inventing_a_selection(self):
        action = self.h.begin_action("select_strategy", self.task, "E", params={"kind": "plan_next"})
        stopped = self.stop(report=self.report(phase="planning", planning_action_id=action["action_id"]))
        self.assertFalse(stopped["candidate_terminated"])
        self.assertTrue(stopped["requires_replan"])
        self.assertEqual(self.h.actions.get(action["action_id"]).status, "timeout")
        self.assertEqual(self.h.actions.running(task_id=self.task["task_id"]), [])
        self.assertEqual(selected_attempts(self.h, self.task["task_id"]), [])
        self.assertEqual(self.h.strategy_predictions.query(task_id=self.task["task_id"]), [])

    def test_already_completed_candidate_is_not_blamed_for_later_host_timeout(self):
        prediction = self.plan()
        record = self.execute(prediction)
        choice = selection(self.h, prediction)
        through = time.time()
        self.h.report_action("verify", self.task, "E", outcome={"implementation_coverage": {
            "selection_action_id": choice.action_id, "from": choice.started_at, "through": through,
            "complete": True, "implemented": True, "candidate_complete": True,
            "observer": "fixture auditor", "evidence_refs": [record.execution_id]}})
        stopped = self.stop(report=self.report(phase="technical_verification", prediction_id=prediction.prediction_id))
        self.assertFalse(stopped["candidate_terminated"])
        self.assertEqual(self.window(prediction)["end"], through)
        self.assertEqual(self.window(prediction)["timeout"]["label"], 0)

    def test_labels_cannot_reselect_a_timed_out_method_but_material_changes_can(self):
        prediction = self.plan()
        self.stop()
        renamed = {"name": "renamed method", "steps": METHOD["steps"], "why": "rephrased",
                   "description": "cosmetic text"}
        result = self.h.plan_next(self.task, "E", candidates=[
            {"strategy_id": "new-label", "solver": "ortools", "method": renamed},
            {"strategy_id": "another-label", "solver": "ortools", "method": {"name": "label only"}},
            {"strategy_id": "empty-description", "solver": "ortools"}])
        self.assertIsNone(result["selected_prediction_id"])
        self.assertIn("terminated by host", result["candidate_rejections"][0])
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 1)
        alternatives = [{"strategy_id": "same", "solver": "highs", "method": METHOD},
                        {"strategy_id": "same", "solver": "ortools", "method": METHOD, "config": {"time_limit_s": 9}},
                        {"strategy_id": "same", "solver": "ortools", "method": {"steps": ["Use a different formulation"]}}]
        result = self.h.plan_next(self.task, "E", candidates=alternatives)
        self.assertEqual(len(result["candidates"]), 3)
        changed = self.h.strategy_predictions.get(result["selected_prediction_id"])
        self.execute(changed)
        self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 2)
        self.assertEqual(execution_actions(self.h, prediction), [])

    def test_duplicate_report_is_atomic_idempotent_and_cost_is_reference_only(self):
        self.plan()
        self.h.report_action("model", self.task, "E", cost={"output_tokens": 9, "tool_calls": 4},
                             outcome={"host_call_id": "already-accounted"})
        report = self.report(cost_source="existing host call ledger")
        original = copy.deepcopy(report)
        before = self.h.budget.consumption(self.task["task_id"], "E")["total_cost"]
        first = self.stop(report=report, cost={"tool_calls": 4, "output_tokens": 9})
        after = self.h.budget.consumption(self.task["task_id"], "E")["total_cost"]
        second = self.stop(report=report, cost={"tool_calls": 4, "output_tokens": 9})
        self.assertTrue(second["already_recorded"])
        self.assertEqual(first["interrupt_action_id"], second["interrupt_action_id"])
        self.assertEqual(len(self.h.actions.query(action_type="host_interrupt")), 1)
        self.assertEqual(report, original)
        self.assertEqual(before, after)
        with self.assertRaisesRegex(ValueError, "different host facts"):
            self.stop(report={**report, "host_round": 2}, cost={"tool_calls": 4, "output_tokens": 9})

    def test_non_wall_causes_and_exit_code_alone_do_not_create_timeout_positive(self):
        for cause in ("oom", "cancelled", "environment_failure", "unknown"):
            with self.subTest(cause=cause):
                self.task["task_id"] = cause
                prediction = self.plan()
                self.stop(report=self.report(cause=cause, exit_code=137), interrupt_id=cause)
                fact = bound_r_observation(self.h, prediction, None)
                self.assertIsNone(fact["r_events"]["timeout"]["label"])
                self.assertIsNone(fact["r_events"]["implementation_failure"]["label"])
                self.assertIsNone(fact["r_events"]["environment_failure"]["label"])

    def test_bad_host_receipts_are_rejected_without_consuming_execution(self):
        prediction = self.plan()
        report = self.report()
        for change in ({"process_stopped": False}, {"cause": None, "exit_code": 137},
                       {"stopped_at": report["occurred_at"] - 1}, {"host_round": True},
                       {"wall_budget_s": None}, {"evidence_refs": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.stop(report={**report, **change})
        self.assertEqual(self.h.actions.query(action_type="host_interrupt"), [])
        self.assertEqual(execution_actions(self.h, prediction), [])

    def test_current_timeout_scores_do_not_pool_previous_formal_timeout_labels(self):
        # A scorable timeout probability requires a supplied host_wall_clock condition.
        prediction = self.plan(
            wall_clock={"candidate_deadline_at": time.time() + 120, "scope": "candidate", "source": "fixture clock"}
        )
        self.stop()
        evaluation = evaluate_strategy_prediction(prediction, summarize_real_outcome(self.h, prediction))
        old_prediction, old_evaluation = copy.deepcopy(prediction), copy.deepcopy(evaluation)
        old_prediction.prediction_id += "-old"
        old_prediction.trace.model_info["risk_convention"]["observation_rule_version"] = "wm-r-implementation-window/1"
        old_evaluation.prediction_id = old_prediction.prediction_id
        old_evaluation.risk["r_events_observation"]["events"]["timeout"]["observation_rule_version"] = "wm-events/4"
        stats = technical_r_statistics({}, [(evaluation, prediction), (old_evaluation, old_prediction)], min_samples=1)
        self.assertEqual(stats["observation_rule_version"], R_OBSERVATION_VERSION)
        self.assertEqual(stats["events"]["timeout"]["n_asked"], 1)
        self.assertEqual(stats["events"]["timeout"]["n_known_labels"], 1)
        self.assertEqual(stats["events"]["timeout"]["n_scorable"], 1)

    def test_c_uses_the_actual_stop_and_one_call_ledger_not_next_planning_or_full_work(self):
        prediction = self.plan()
        choice = selection(self.h, prediction)
        anchor = self.h.actions.get(choice.parent_action_id).ended_at
        report = self.report()
        stop = report["stopped_at"]
        report["host_usage"] = {"schema": "or-host-usage/1", "host": "fixture", "model": "fixture-agent",
            "scope": "remaining_to_candidate_end", "report_id": "interrupted-window",
            "window": {"started_at": anchor, "ended_at": stop, "complete": True, "end_event": "host_interrupt"},
            "call_details": [{"id": "host-model-call", "kind": "model", "started_at": anchor,
                "ended_at": stop, "prompt_tokens": 3, "completion_tokens": 7},
                {"id": "host-tool-call", "kind": "tool", "started_at": anchor, "ended_at": stop}],
            "call_details_complete": ["output_tokens", "llm_tokens", "tool_calls"],
            "provenance": {d: "provider_usage" for d in ("output_tokens", "llm_tokens", "tool_calls")},
            "measured": ["output_tokens", "llm_tokens", "tool_calls"]}
        report["correction_coverage"] = {"from": anchor, "through": stop, "complete": True,
            "observer": "fixture host", "evidence_refs": ["fixture:full-window-log"]}
        receipt = self.stop(report=report)
        self.stop(report=report)
        self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        summary = summarize_real_outcome(self.h, prediction)
        evaluation = evaluate_strategy_prediction(prediction, summary)
        cost = evaluation.cost["observed_fact"]
        self.assertEqual(cost["window"]["end"], stop)
        self.assertEqual(cost["window"]["end_basis"], "host_interrupt")
        self.assertEqual(cost["values"]["output_tokens"], 7)
        self.assertEqual(cost["values"]["tool_calls"], 1)
        self.assertEqual(cost["values"]["retries"], 0)
        self.assertAlmostEqual(cost["values"]["remaining_latency_s"], stop - anchor)
        self.assertEqual(cost["window"]["termination"]["uninterrupted_full_implementation_cost"], "unobserved counterfactual")
        self.assertEqual(self.h.bank.pending(), [])
        self.assertEqual(execution_actions(self.h, prediction), [])
        self.assertEqual(len(self.h.actions.query(action_type="host_interrupt")), 1)
        self.assertEqual(receipt["interrupt"]["observed_cost"], None)

    def test_late_delivery_attributes_the_candidate_open_at_stop_not_the_latest_one(self):
        first = self.plan()
        report = self.report()
        result = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        second = self.h.strategy_predictions.get(result["selected_prediction_id"])
        stopped = self.stop(report=report)
        self.assertEqual(stopped["interrupt"]["prediction_id"], first.prediction_id)
        self.assertEqual(self.window(first)["end"], report["stopped_at"])
        self.assertIsNone(self.window(second)["end"])
        self.execute(second)

    def test_changed_problem_input_is_not_blocked_by_old_timeout_identity(self):
        self.plan()
        self.stop()
        self.task["text"] = "Different input: allocate one integer unit with an additional bound, x<=2."
        result = self.h.plan_next(self.task, "E", candidates=[{"solver": "ortools", "method": METHOD}])
        self.assertIsNotNone(result["selected_prediction_id"])

    def test_late_stop_also_revokes_a_renamed_preexisting_selection(self):
        self.plan()
        report = self.report()
        result = self.h.plan_next(self.task, "E", candidates=[{"strategy_id": "renamed", "solver": "ortools", "method": METHOD}])
        second = self.h.strategy_predictions.get(result["selected_prediction_id"])
        self.stop(report=report)
        with self.assertRaisesRegex(ValueError, "candidate identity was terminated"):
            self.execute(second)
        self.assertEqual(execution_actions(self.h, second), [])

    def test_terminal_budget_and_expired_host_deadline_refuse_new_planning_calls(self):
        self.plan()
        self.h.record_session(self.task["task_id"], "E", reason="task wall budget exhausted", cancelled=True)
        result = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        self.assertEqual(result["status"], "fallback")
        self.assertIsNone(result["selected_prediction_id"])
        self.assertEqual(len(self.provider.requests), 1)
        self.task["task_id"] = "expired-clock"
        result = self.h.plan_next(self.task, "E", candidates=[{"solver": "ortools", "method": METHOD}],
            wall_clock={"candidate_deadline_at": time.time() - 1, "scope": "host_solve_round", "source": "host clock"})
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(len(self.provider.requests), 1)

    def test_deadlines_reach_both_joint_wire_modes_without_becoming_provider_timeouts(self):
        for mode in ("json_object", "json_schema"):
            with self.subTest(mode=mode), patch.dict("os.environ", {
                    "OR_WM_RESPONSE_FORMAT": mode, "OR_WM_NO_RESPONSE_FORMAT": ""}):
                provider = MockHttp()
                self.h.world_model = self.h.strategy_predictions.provider = provider
                self.task["task_id"] = mode
                now = time.time()
                clock = {"candidate_deadline_at": now + 20, "task_deadline_at": now + 80,
                         "close_reserve_s": 5, "scope": "host_solve_round", "source": "fixture clock", "host_round": 2}
                plan = self.h.plan_next(self.task, "E", candidates=[{"solver": "ortools", "method": METHOD}], wall_clock=clock)
                self.assertIsNotNone(plan["selected_prediction_id"])
                request = json.loads(provider.bodies[0]["messages"][1]["content"])
                wall = request["prediction_context"]["execution_constraints"]["host_wall_clock"]
                prompt = " ".join(provider.bodies[0]["messages"][0]["content"].split())
                self.assertIn("Estimate only forced wall-clock termination", prompt)
                self.assertIn("execution_constraints.host_wall_clock", prompt)
                self.assertNotIn("Timeout/environment target the FIRST formal Execute", prompt)
                self.assertNotIn("Agent analysis, probing, code writing and repeated tool calls are not timeout labels", prompt)
                self.assertGreater(wall["candidate_wall_s"], 0)
                self.assertLessEqual(wall["candidate_wall_s"], 20)
                self.assertEqual(wall["candidate_deadline_at"], clock["candidate_deadline_at"])
                self.assertEqual(wall["scope"], "host_solve_round")
                self.assertEqual(provider.bodies[0]["max_tokens"], 12288)
                self.assertEqual(provider.timeout_s, 360)
        self.assertIsNone(wall_clock_condition(None))

    def test_unknown_host_budget_and_unknown_timeout_probability_remain_legal(self):
        for mode in ("json_object", "json_schema"):
            with self.subTest(mode=mode), patch.dict("os.environ", {"OR_WM_RESPONSE_FORMAT": mode, "OR_WM_NO_RESPONSE_FORMAT": ""}):
                provider = MockHttp()
                def mutate(payload):
                    rows = payload["predictions"]
                    for row in rows.values() if isinstance(rows, dict) else rows:
                        row["risk"] = {"events": [
                            {"event": "timeout", "probability": None, "basis": "No applicable host wall-clock bound is supplied."},
                            {"event": "implementation_failure", "probability": 0.05, "basis": "fixture"},
                            {"event": "environment_failure", "probability": 0.02, "basis": "fixture"},
                        ]}
                provider.mutate = mutate
                self.h.world_model = self.h.strategy_predictions.provider = provider
                self.task["task_id"] = "unknown-clock-" + mode
                result = self.h.plan_next(self.task, "E", candidates=[{"solver": "ortools", "method": METHOD}])
                prediction = self.h.strategy_predictions.get(result["selected_prediction_id"])
                self.assertEqual(prediction.status, "valid")
                self.assertIsNone(prediction.risk.events[0].probability)
                request = provider.requests[0]
                self.assertNotIn("host_wall_clock", request["prediction_context"]["execution_constraints"])

    def test_next_wm_sees_current_stop_without_waiting_for_closeout(self):
        prediction = self.plan()
        self.stop()
        result = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        self.assertIsNotNone(result["selected_prediction_id"])
        request = self.provider.requests[-1]
        feedback = request["prediction_context"]["solving_context"]["host_interruptions"]
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0]["prediction_id"], prediction.prediction_id)
        self.assertEqual(feedback[0]["candidate"]["method"], prediction.candidate.method)
        self.assertEqual(feedback[0]["cause"], "wall_clock_timeout")
        self.assertIsNone(self.h.store.get_closeout_registry(self.task["task_id"], "E"))

    def test_no_execute_timeout_enters_closed_calibration_without_fabricated_history_execution(self):
        prediction = self.plan()
        self.stop()
        self.h.report_action("finish_task", self.task, "E", outcome={"reason": "no alternative remained"})
        closed = self.h.close_episode(self.task["task_id"], "E", terminal_state="failed", min_calibration_samples=1)
        evaluation = next(e for e in closed["evaluations"] if e["prediction_id"] == prediction.prediction_id)
        self.assertEqual(evaluation["risk"]["r_events_observation"]["events"]["timeout"]["label"], 1)
        self.assertEqual(self.h.bank.count(), 0)
        self.assertEqual(jobs(self.h), [])
        task = {**self.task, "task_id": "history-after-timeout"}
        candidate = CandidateRef(action_type="execute_strategy", task_id=task["task_id"], solver="highs", method=METHOD)
        context = self.h.build_prediction_context(task, "NEXT", candidates=[candidate])
        self.assertEqual(context.history_retrieval["pool"], [])
        self.assertEqual(context.history_retrieval["global"]["r"]["events"]["timeout"]["occurred"], 1)

    def test_cli_candidate_stop_and_old_terminal_session_are_distinct(self):
        prediction = self.plan()
        output = io.StringIO()
        with redirect_stdout(output):
            rc = main(["--home", self.home, "record", "--session", "--task", json.dumps(self.task),
                "--episode", "E", "--scope", "candidate", "--reason", "host_solve_wall_timeout",
                "--interrupt-id", "cli-stop", "--interrupt", json.dumps(self.report())])
        self.assertEqual(rc, 0, output.getvalue())
        self.assertTrue(json.loads(output.getvalue())["result"]["requires_replan"])
        self.assertTrue(self.h._budget_gate(self.task["task_id"], "E")["allowed"])
        self.h.record_session(self.task["task_id"], "E", reason="task budget exhausted", cancelled=True)
        self.assertFalse(self.h._budget_gate(self.task["task_id"], "E")["allowed"])
