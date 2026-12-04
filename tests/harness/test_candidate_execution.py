"""Candidate permission, execution facts and one window evaluation, no WM service."""
import copy
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.world_model.provider import WorldModelProvider, ProviderError
from or_harness.world_model.execution_policy import (
    CONTRACT, configured_policy, execution_actions, selected_attempts, selection,
)
from or_harness.world_model.contracts import COST_CANDIDATE_SCOPE
from or_harness.world_model.implementation_facts import episode_actions, implementation_window


METHOD = {"name": "CP-SAT allocation", "steps": [
    "Create coupled integer allocation variables", "Solve and verify the original constraints"]}


class CandidateProvider(WorldModelProvider):
    def __init__(self):
        self.requests = []
        self.fail = False

    def predict(self, request, timeout_s=None):
        self.requests.append(copy.deepcopy(request))
        if self.fail:
            raise ProviderError("synthetic network failure")
        def item(row):
            return {"benefit": {**{k: row["benefit_convention"][k] for k in ("kind", "metric", "unit")},
                        "value": .8, "baseline": {"kind": "unknown"}},
                    "cost": {"output_tokens": 100, "remaining_latency_s": 5, "tool_calls": 3, "retries": .4},
                    "risk": {"events": [{"event": k, "probability": v} for k, v in
                        (("implementation_failure", .3), ("timeout", .1), ("environment_failure", .1))]},
                    "capability_gain": {"decision": 1, "claim": "A reusable API repair under coupled integer allocation"}}
        if "candidates" in request:
            payload = {"predictions": [{"candidate_id": r["candidate_id"], "candidate_digest": r["candidate_digest"], **item(r)}
                                        for r in request["candidates"]]}
        else:
            payload = item(request)
        return {"payload": payload, "usage": {"prompt_tokens": 100, "completion_tokens": 50}, "latency_s": .01}


class CandidateCase(HarnessTestCase):
    def setUp(self):
        super().setUp()
        env = patch.dict("os.environ", {"OR_HARNESS_WM_PREDICTION_MODE": "joint",
            "OR_HARNESS_WM_INDEPENDENT_FALLBACK": "0", "OR_EMBEDDING_BACKEND": "none",
            "OR_HARNESS_MAX_EXECUTION_RETRIES": "2"})
        env.start()
        self.addCleanup(env.stop)
        self.provider = CandidateProvider()
        self.h = ORHarness(self.home, world_model=self.provider)
        self.addCleanup(self.h.close)
        self.task = {"task_id": "candidate", "family": "allocation", "text": "Allocate one integer unit, x=1."}
        self.work = Path(self.home) / "work"
        self.work.mkdir()
        self.code = self.work / "solve.py"
        self.write()

    def write(self, error=None):
        body = "raise AttributeError(%r)\n" % error if error else (
            "import json, os\nresult = " + repr({"status": "optimal", "objective_value": 1,
                "objective_bound": 1, "runtime_seconds": .01, "variables": {"x": 1},
                "method_performed": METHOD}) + "\n"
            "result['method_performed']['action_id'] = os.environ['OR_ACTION_ID']\n"
            "json.dump(result, open('result.json', 'w'))\n")
        self.code.write_text(body)

    def plan(self, **kwargs):
        result = self.h.plan_next(self.task, "E", candidates=[{"strategy_id": "cp", "solver": "ortools",
            "method": copy.deepcopy(METHOD)}], **kwargs)
        return self.h.strategy_predictions.get(result["selected_prediction_id"]) if result.get("selected_prediction_id") else result

    def execute(self, prediction, *, repair=None, **kwargs):
        record = self.h.execute(self.task, prediction_id=prediction.prediction_id, episode_id="E",
            code_path=str(self.code), workspace=str(self.work), repair_note=repair, **kwargs)
        self.h.record(record)
        return record

    def finish(self, prediction, records, *, coverage=True):
        choice = selection(self.h, prediction)
        decision = self.h.actions.get(choice.parent_action_id)
        start, end = decision.ended_at, time.time()
        outcome = {}
        if coverage:
            outcome = {"implementation_coverage": {"selection_action_id": choice.action_id,
                "from": start, "through": end, "complete": True, "implemented": bool(records),
                "candidate_complete": True, "observer": "fixture auditor", "evidence_refs": ["fixture:full-log"]},
                "correction_coverage": {"from": start, "through": end, "complete": True,
                    "observer": "fixture auditor", "evidence_refs": ["fixture:full-log"]}}
        calls = [{"id": "model-" + str(i), "kind": "model", "started_at": a.started_at,
                  "ended_at": a.ended_at, "prompt_tokens": 10, "completion_tokens": 100 + i}
                 for i, a in enumerate(execution_actions(self.h, self.h.strategy_predictions.get(prediction.prediction_id)))]
        calls += [{"id": r.execution_id, "kind": "tool", "started_at": self.h.actions.get(r.action_id).started_at,
                   "ended_at": self.h.actions.get(r.action_id).ended_at} for r in records]
        self.h.report_action("finish_task", self.task, "E", started_at=end, ended_at=end, outcome=outcome,
            host_usage={"schema": "or-host-usage/1", "host": "fixture", "model": "fixture-agent",
                "scope": COST_CANDIDATE_SCOPE, "report_id": "whole-window",
                "window": {"started_at": start, "ended_at": end, "complete": True, "end_event": "finish_task"},
                "call_details": calls, "call_details_complete": ["output_tokens", "llm_tokens", "tool_calls"],
                "provenance": {d: "provider_usage" for d in ("output_tokens", "llm_tokens", "tool_calls")},
                "measured": ["output_tokens", "llm_tokens", "tool_calls"]})
        return self.h.close_episode(self.task["task_id"], "E", min_calibration_samples=1)

    def checked(self, record):
        self.h.check_task_result(record.execution_id, {"semantic_probe": [{
            "path": "execution_features.solution_variables.x", "equals": 1}], "g_attribution": {
            "method_fidelity": "faithful", "failure_source": "unknown", "acceptance_scope": "original_task",
            "acceptance_id": "unit-allocation/v1", "source": "fixture auditor", "evidence_refs": [
                "artifacts.submitted_script", "artifacts.workspace_result"],
            "assessment": "The captured method preserves integer allocation x=1; the result and original task agree."}})


class TestCandidateExecution(CandidateCase):
    def test_failure_failure_success_one_prediction_complete_window(self):
        p = self.plan()
        records = []
        for index, error in enumerate(("CpModel has no BadApi", "IntVar has no BadIndex", None)):
            self.write(error)
            records.append(self.execute(p, repair="Correct the CP-SAT API call" if index else None))
        self.checked(records[-1])
        p = self.h.strategy_predictions.get(p.prediction_id)
        acts = execution_actions(self.h, p)
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(len(acts), 3)
        self.assertEqual(p.trace.model_info["bound_action_id"], records[0].action_id)
        self.assertEqual(len(p.trace.model_info["execution_bindings"]), 3)
        self.assertEqual([a.params["formal_execution_index"] for a in acts], [1, 2, 3])
        self.assertEqual(acts[2].params["retry_of"], acts[1].action_id)
        self.assertEqual(sum(bool(a.params.get("scored_adoption")) for a in acts), 1)
        with self.assertRaisesRegex(ValueError, "limit exhausted"):
            self.execute(p, repair="another repair")
        result = self.finish(p, records)
        self.assertEqual(len(result["evaluations"]), 1)
        evaluation = result["evaluations"][0]
        self.assertEqual(evaluation["benefit"]["observed"], 1, evaluation["benefit"])
        self.assertEqual(evaluation["benefit"]["terminal_execution_id"], records[-1].execution_id)
        cost = evaluation["cost"]["observed_fact"]
        self.assertEqual(cost["values"]["output_tokens"], 303, cost)
        self.assertEqual(cost["values"]["tool_calls"], 3)
        self.assertEqual(cost["values"]["retries"], 2)
        self.assertEqual(set(cost["execution_ids"]), {r.execution_id for r in records})
        risk = evaluation["risk"]
        self.assertEqual(risk["r_events_observation"]["events"]["implementation_failure"]["label"], 1, risk)
        facts = risk["implementation_observation"]["facts"]
        self.assertEqual(sum(f.get("classification") == "implementation" for f in facts), 2)
        self.assertEqual(len({f["event_id"] for f in facts}), len(facts))
        from or_harness.world_model.hplus import jobs
        scheduled = jobs(self.h, task_id=self.task["task_id"])
        self.assertEqual(len(scheduled), 1)
        self.assertEqual(set(scheduled[0]["execution_ids"]), {r.execution_id for r in records})
        again = self.h.close_episode(self.task["task_id"], "E")
        self.assertTrue(again["already_closed"])
        self.assertEqual(again["closeout"]["evaluation_ids"], [evaluation["evaluation_id"]])

    def test_one_success_and_failure_repair_success(self):
        p = self.plan()
        self.execute(p)
        self.assertEqual(len(execution_actions(self.h, p)), 1)
        p = self.plan()
        self.write("wrong argument")
        first = self.execute(p)
        self.write()
        second = self.execute(p, repair="Fix API argument only")
        self.assertEqual(len(execution_actions(self.h, p)), 2)
        self.assertEqual(len(self.provider.requests), 2)
        self.assertNotEqual(first.execution_id, second.execution_id)
        ctx = self.h.build_prediction_context(self.task, "E")
        progress = ctx.solving_context["candidate_progress"]
        self.assertEqual(progress["formal_execute_count"], 2)
        self.assertEqual(progress["remaining_formal_executes"], 1)
        self.assertEqual(progress["formal_executes"][1]["repair_note"], "Fix API argument only")

    def test_validation_no_spend_structural_change_and_closed_window(self):
        from or_harness.world_model.execution_policy import same_method
        self.assertTrue(same_method("cosmetic label only", METHOD))
        self.assertTrue(same_method({"name": "cosmetic", "why": "reworded"}, METHOD))
        p = self.plan()
        for kwargs in ({"solver": "highs"}, {"method": {"name": "changed", "steps": ["different algorithm"]}},
                       {"config": {"new_limit": 2}}):
            with self.assertRaises(ValueError):
                self.execute(p, **kwargs)
        self.code.unlink()
        with self.assertRaises(ValueError):
            self.execute(p)
        self.assertEqual(execution_actions(self.h, p), [])
        self.write()
        self.execute(p, method={**METHOD, "name": "cosmetic label", "why": "reworded"})
        with self.assertRaisesRegex(ValueError, "repair_note"):
            self.execute(p)
        newer = self.plan()
        with self.assertRaisesRegex(ValueError, "window has ended"):
            self.execute(p, repair="late")
        self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 2)
        self.execute(newer)

    def test_attempt_limits_failed_wm_idempotent_choice_and_replan_after_three_failures(self):
        self.provider.fail = True
        for _ in range(2):
            self.assertIsInstance(self.plan(), dict)
        self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 0)
        self.provider.fail = False
        p = self.plan()
        for i in range(3):
            self.write("bad API")
            self.execute(p, repair="repair API" if i else None)
        self.h.choose_next(p.trace.model_info["decision_action_id"], prediction_id=p.prediction_id)
        self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 1)
        self.plan()
        self.plan()
        with self.assertRaisesRegex(ValueError, "candidate.*limit"):
            self.plan()
        self.assertEqual(len(self.provider.requests), 5)

    def test_frozen_config_validation_and_independent_mode(self):
        for invalid in ("-1", "3", "1.5", "oops", ""):
            with patch.dict("os.environ", {"OR_HARNESS_MAX_EXECUTION_RETRIES": invalid}):
                with self.assertRaises(ValueError):
                    configured_policy()
        with patch.dict("os.environ", {"OR_HARNESS_MAX_EXECUTION_RETRIES": "0", "OR_HARNESS_WM_PREDICTION_MODE": "independent"}):
            p = self.plan()
        self.assertEqual(p.trace.model_info["execution_policy"]["max_formal_executions"], 1)
        self.execute(p)
        with self.assertRaisesRegex(ValueError, "limit exhausted"):
            self.execute(p, repair="cannot expand a frozen allowance")

    def test_atomic_claim_concurrency_idempotence_and_crash_recovery(self):
        p = self.plan()
        barrier = threading.Barrier(2)
        def claim(_):
            h = ORHarness(self.home, world_model=self.provider)
            try:
                a = h.actions.begin_action("execute_strategy", self.task["task_id"], "E", params={"solver": "ortools"})
                barrier.wait(timeout=10)
                try:
                    h._claim_prediction_for_action(p.prediction_id, a.action_id)
                    return (True, a.action_id)
                except ValueError:
                    h.actions.end_action(a.action_id, status="failed", outcome={"phase": "association"})
                    return (False, a.action_id)
            finally:
                h.close()
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(claim, range(2)))
        winners = [aid for ok, aid in results if ok]
        self.assertEqual(len(winners), 1, results)
        self.h._claim_prediction_for_action(p.prediction_id, winners[0])
        self.assertEqual(len(execution_actions(self.h, p)), 1)
        fresh = ORHarness(self.home, world_model=self.provider)
        try:
            with self.assertRaisesRegex(ValueError, "unfinished"):
                fresh.execute(self.task, prediction_id=p.prediction_id, episode_id="E",
                    code_path=str(self.code), workspace=str(self.work), repair_note="no overlap after restart")
            fresh.actions.amend_action_params(winners[0], formal_execution_started_at=time.time())
            fresh.actions.end_action(winners[0], status="failed", outcome={"phase": "executor", "interrupted": True})
            fresh._release_prediction_claim(p.prediction_id, winners[0], reason="crash was a real start")
            self.assertEqual(len(execution_actions(fresh, p)), 1)
        finally:
            fresh.close()

    def test_predispatch_exception_releases_slot_without_fake_execution(self):
        p = self.plan()
        with patch("or_harness.core.artifacts.capture", side_effect=OSError("disk unavailable")):
            with self.assertRaises(OSError):
                self.execute(p)
        current = self.h.strategy_predictions.get(p.prediction_id)
        self.assertEqual(execution_actions(self.h, current), [])
        self.assertNotIn("bound_action_id", current.trace.model_info)
        self.execute(current)

    def test_open_and_always_failed_window_keep_unknown_g(self):
        from or_harness.world_model.episode_closeout import summarize_real_outcome
        p = self.plan()
        self.write("API failure")
        record = self.execute(p)
        p = self.h.strategy_predictions.get(p.prediction_id)
        summary = summarize_real_outcome(self.h, p)
        self.assertEqual(summary.scope_status, "running")
        result = self.finish(p, [record], coverage=False)
        self.assertIsNone(result["evaluations"][0]["benefit"].get("observed"))

    def test_confirmed_completion_and_foreign_identity_refuse_retry(self):
        p = self.plan()
        record = self.execute(p)
        with self.assertRaises(ValueError):
            self.h.execute({**self.task, "task_id": "foreign"}, prediction_id=p.prediction_id, episode_id="E",
                code_path=str(self.code), workspace=str(self.work), repair_note="wrong task")
        choice = selection(self.h, p)
        end = time.time()
        self.h.report_action("verify", self.task, "E", ended_at=end, outcome={"implementation_coverage": {
            "selection_action_id": choice.action_id, "from": choice.started_at, "through": end,
            "complete": True, "implemented": True, "candidate_complete": True, "observer": "auditor",
            "evidence_refs": ["fixture:verified-completion"]}})
        with self.assertRaisesRegex(ValueError, "window has ended"):
            self.execute(p, repair="cannot reopen confirmed completion")

    def test_formal_timeout_stays_diagnostic_and_environment_keeps_first_attempt_scope(self):
        p = self.plan()
        first = self.execute(p)
        self.code.write_text("import missing_candidate_test_dependency_123\n")
        second = self.execute(p, repair="test unavailable interface dependency")
        self.code.write_text("import time\ntime.sleep(10)\n")
        with patch.object(self.h.executor, "timeout_seconds", 1):
            third = self.execute(p, repair="test the unchanged method deadline")
        from or_harness.world_model.r_signal import timeout_event_label, environment_event_label
        self.assertEqual(environment_event_label(second)[0], 1)
        self.assertEqual(timeout_event_label(third)[0], 1)
        result = self.finish(p, [first, second, third])
        events = result["evaluations"][0]["risk"]["r_events_observation"]["events"]
        self.assertEqual(events["timeout"]["label"], 0)
        self.assertEqual(events["environment_failure"]["label"], 0)
        self.assertEqual(events["timeout"]["scope"], "selected_candidate_implementation_window")
        self.assertEqual(events["timeout"]["observation_rule_version"], "wm-r-implementation-window/2")
        self.assertEqual(events["environment_failure"]["scope"], "first_formal_execution")

    def test_missing_terminal_receipt_never_substitutes_earlier_success(self):
        from or_harness.world_model.episode_closeout import summarize_real_outcome
        p = self.plan()
        first = self.execute(p)
        self.checked(first)
        a = self.h.actions.begin_action("execute_strategy", self.task["task_id"], "E",
            params={"solver": "ortools", "repair_note": "missing final receipt"})
        self.h._claim_prediction_for_action(p.prediction_id, a.action_id)
        self.h.actions.amend_action_params(a.action_id, formal_execution_started_at=time.time())
        self.h.actions.end_action(a.action_id, status="failed", outcome={"interrupted": True, "phase": "executor"})
        p = self.h.strategy_predictions.get(p.prediction_id)
        summary = summarize_real_outcome(self.h, p)
        self.assertNotIn("observed", summary.benefit)
        self.assertEqual(len(execution_actions(self.h, p)), 2)

    def test_archived_one_execute_permission_stays_one_execute(self):
        from or_harness.world_model.execution_policy import prediction_policy
        p = self.plan()
        p.trace.model_info.pop("execution_policy")
        self.h.strategy_predictions._save(p)
        decision = self.h.actions.get(p.trace.model_info["decision_action_id"])
        decision.outcome["execution_contract"] = "wm-u-decision/1"
        self.h.actions._update(decision)
        self.assertEqual(prediction_policy(p)["max_formal_executions"], 1)
        self.execute(p)
        with self.assertRaises(ValueError):
            self.execute(p, repair="old permission cannot gain retries")

    def test_real_executor_exception_retains_failed_fact_and_slot(self):
        p = self.plan()
        with patch.object(self.h, "_run_executor", side_effect=RuntimeError("synthetic executor interruption")):
            with self.assertRaises(RuntimeError):
                self.execute(p)
        p = self.h.strategy_predictions.get(p.prediction_id)
        actions = execution_actions(self.h, p)
        self.assertEqual(len(actions), 1)
        self.assertIsNotNone(self.h.bank.get_pending(actions[0].linked_execution_id))
        self.execute(p, repair="repair after real dispatch exception")
        self.assertEqual(len(execution_actions(self.h, p)), 2)

    def test_corrective_rounds_are_not_capped_by_formal_retry_permission(self):
        p = self.plan()
        choice = selection(self.h, p)
        for i in range(3):
            at = time.time()
            self.h.report_action("model", self.task, "E", outcome={"implementation_facts": [{
                "selection_action_id": choice.action_id, "event_id": "pre-api-" + str(i),
                "occurred_at": at, "phase": "pre_execute", "classification": "implementation",
                "confirmed": True, "requires_correction": True, "observer": "fixture auditor",
                "summary": "Verified local implementation defect in expression construction.",
                "evidence_refs": ["fixture:failure-" + str(i)], "correction": {
                    "round_id": "correction-" + str(i), "started_at": at,
                    "method": "Repair expression construction without changing the frozen formulation.",
                    "result": "Targeted check passed", "evidence_refs": ["fixture:repair-" + str(i)]}}]})
        record = self.execute(p)
        result = self.finish(p, [record])
        cost = result["evaluations"][0]["cost"]["observed_fact"]
        self.assertEqual(cost["values"]["retries"], 3, cost)
        self.assertEqual(len(execution_actions(self.h, p)), 1)

    def test_three_candidate_windows_allow_nine_bounded_executes(self):
        all_ids = []
        for _ in range(3):
            p = self.plan()
            for index in range(3):
                record = self.execute(p, repair="Local output/check repair" if index else None)
                all_ids.append(record.execution_id)
        self.assertEqual(len(set(all_ids)), 9)
        self.assertEqual(len(self.provider.requests), 3)
        with self.assertRaises(ValueError):
            self.plan()

    def test_unknown_first_formal_events_do_not_use_later_success(self):
        from or_harness.core.schema import FailureRecord
        from or_harness.world_model.r_signal import timeout_event_label, environment_event_label
        p = self.plan()
        partial = self.make_record(task_id=self.task["task_id"], strategy_id="cp", status="timeout", feasible=False,
            solver={"name": "ortools"}, failures=[FailureRecord(attempt=1, error="receipt unavailable")])
        partial.failures[0].error_class = "unknown"
        partial.execution_features["executed"] = True
        self.assertIsNone(timeout_event_label(partial)[0])
        self.assertIsNone(environment_event_label(partial)[0])
        with patch.object(self.h, "_run_executor", return_value=partial):
            first = self.execute(p)
        second = self.execute(p, repair="Repair with the same method after incomplete external receipt")
        result = self.finish(p, [first, second], coverage=False)
        events = result["evaluations"][0]["risk"]["r_events_observation"]["events"]
        self.assertIsNone(events["timeout"]["label"])
        self.assertIsNone(events["environment_failure"]["label"])

    def test_original_task_budget_still_blocks_a_permitted_retry(self):
        from or_harness.core.storage import BudgetExhausted
        p = self.plan()
        self.execute(p)
        self.h.declare_budget(self.task["task_id"], {"llm_tokens": 149}, "E")
        with patch.object(self.h, "_run_executor") as run, self.assertRaises(BudgetExhausted):
            self.execute(p, repair="quota remains but task budget is exhausted")
        run.assert_not_called()
        self.assertEqual(len(execution_actions(self.h, p)), 1)

    def test_closeout_revokes_permission_without_inventing_measurement_end(self):
        from or_harness.world_model.episode_closeout import summarize_real_outcome
        p = self.plan()
        self.execute(p)
        self.h.close_episode(self.task["task_id"], "E", terminal_state="aborted")
        with self.assertRaisesRegex(ValueError, "closed"):
            self.execute(p, repair="cannot revive an archived candidate")
        p = self.h.strategy_predictions.get(p.prediction_id)
        summary = summarize_real_outcome(self.h, p)
        self.assertEqual(summary.scope_status, "running")
        self.assertNotIn("remaining_latency_s", (summary.cost.get("observed_fact") or {}).get("values", {}))

    def test_session_recovery_releases_only_an_undispatched_reservation(self):
        p = self.plan()
        action = self.h.actions.begin_action("execute_strategy", self.task["task_id"], "E", params={"solver": "ortools"})
        self.h._claim_prediction_for_action(p.prediction_id, action.action_id)
        self.h.record_session(self.task["task_id"], "E", reason="host cancelled during preparation", cancelled=True)
        p = self.h.strategy_predictions.get(p.prediction_id)
        self.assertEqual(execution_actions(self.h, p), [])
        self.assertIsNone(self.h.actions.get(action.action_id).linked_execution_id)
        self.assertNotIn("bound_action_id", p.trace.model_info)

    def test_cli_retry_reopens_saved_permission_without_calling_wm(self):
        import io
        from contextlib import redirect_stdout
        from or_harness.cli import main
        p = self.plan()
        self.write("initial API failure")
        self.execute(p)
        self.write()
        output = io.StringIO()
        with redirect_stdout(output):
            rc = main(["--home", self.home, "execute", "--task", json.dumps(self.task),
                "--episode", "E", "--prediction", p.prediction_id, "--code", str(self.code),
                "--workspace", str(self.work), "--repair-note", "Fix the unchanged CP-SAT API invocation"])
        self.assertEqual(rc, 0, output.getvalue())
        acts = execution_actions(self.h, self.h.strategy_predictions.get(p.prediction_id))
        self.assertEqual(len(acts), 2)
        self.assertEqual(acts[-1].params["formal_execution_index"], 2)
        self.assertEqual(acts[-1].params["repair_note"], "Fix the unchanged CP-SAT API invocation")
        self.assertEqual(len(self.provider.requests), 1)
