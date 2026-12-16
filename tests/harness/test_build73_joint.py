"""Joint WM identity, atomic failures, real-call accounting and selection."""
import copy
import json
import time
from pathlib import Path
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.world_model.provider import WorldModelProvider, ProviderError
from or_harness.world_model.strategy_prediction import JOINT_STRATEGY_OUTCOME_PROTOCOL_VERSION


def content(convention, value=.8):
    return {"benefit": {**{k: convention[k] for k in ("kind", "metric", "unit")},
                        "value": value, "baseline": {"kind": "unknown"}},
            "cost": {"output_tokens": 100, "tool_calls": 2, "remaining_latency_s": 1, "retries": 0},
            "risk": {"events": [
                {"event": "implementation_failure", "probability": 0.05, "basis": "contract fixture"},
                {"event": "environment_failure", "probability": 0.02, "basis": "contract fixture"},
                {"event": "timeout", "basis": "No applicable host wall-clock bound is supplied."},
            ]},
            "capability_gain": {"decision": 0, "basis": ["contract fixture"]}}


class JointProvider(WorldModelProvider):
    def __init__(self, mutate=None, usage=True):
        self.requests = []
        self.mutate = mutate
        self.usage = {"prompt_tokens": 100, "completion_tokens": 50} if usage else None

    def predict(self, request, timeout_s=None):
        self.requests.append(copy.deepcopy(request))
        if "candidates" in request:
            rows = [{"candidate_id": r["candidate_id"], "candidate_digest": r["candidate_digest"],
                     **content(r["benefit_convention"], .7 + .05 * i)}
                    for i, r in enumerate(request["candidates"])]
            if self.mutate:
                self.mutate(rows)
            payload = {"predictions": rows}
        else:
            payload = content(request["benefit_convention"])
        return {"payload": payload, "usage": self.usage, "latency_s": .02}


class TestBuild73Joint(HarnessTestCase):
    def setUp(self):
        super().setUp()
        self.env = patch.dict("os.environ", {"OR_HARNESS_WM_PREDICTION_MODE": "joint",
            "OR_HARNESS_WM_INDEPENDENT_FALLBACK": "0", "OR_EMBEDDING_BACKEND": "none"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.provider = JointProvider()
        self.h = ORHarness(self.home, world_model=self.provider)
        self.addCleanup(self.h.close)
        self.task = {"task_id": "joint", "family": "allocation", "text": "Allocate one unit."}
        self.candidates = [{"strategy_id": "same", "name": "allocate", "steps": ["model", "solve", "verify"],
                            "solver": solver, "config": {"time_limit_s": limit}}
                           for solver, limit in (("highs", 1), ("pulp", 2), ("highs", 3))]

    def plan(self, **limits):
        return self.h.plan_next(self.task, "E", candidates=self.candidates, limits=limits)

    def test_multi_candidate_one_call_unique_predictions_one_receipt(self):
        plan = self.plan(max_model_calls=1)
        self.assertEqual(plan["model_calls_made"], 1)
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(plan["prediction_protocol_version"], JOINT_STRATEGY_OUTCOME_PROTOCOL_VERSION)
        rows = plan["candidates"]
        predictions = [self.h.get_strategy_outcome_prediction(r["prediction_id"]) for r in rows]
        self.assertEqual(len({p.prediction_id for p in predictions}), 3)
        self.assertEqual(len({p.trace.model_info["wm_call_id"] for p in predictions}), 1)
        self.assertEqual(sum(p.trace.call_cost is not None for p in predictions), 1)
        self.assertEqual(sum("call_usage" in p.trace.model_info for p in predictions), 1)
        self.assertEqual(plan["planning_cost"]["cost"]["llm_tokens"], 150)
        decision = self.h.actions.get(plan["decision_action_id"])
        self.assertEqual(decision.cost.llm_tokens, 150)
        self.assertEqual(decision.outcome["wm_output_tokens"], 50)
        ledger = self.h.budget.consumption("joint", "E")
        self.assertEqual(ledger["total_cost"]["llm_tokens"], 150)
        self.assertFalse(any(p.trace.comparable for p in predictions))

    def test_single_and_response_reordering(self):
        self.provider.mutate = lambda rows: rows.reverse()
        plan = self.plan()
        predictions = [self.h.get_strategy_outcome_prediction(r["prediction_id"]) for r in plan["candidates"]]
        self.assertEqual([p.candidate.config["time_limit_s"] for p in predictions], [1, 2, 3])
        for prediction, expected in zip(predictions, [.7, .75, .8]):
            self.assertAlmostEqual(prediction.benefit.value, expected)
        self.candidates = self.candidates[:1]
        self.assertEqual(self.plan()["model_calls_made"], 1)

    def test_same_strategy_different_method_and_scope_keep_complete_identity(self):
        self.candidates[1]["steps"] = ["derive bound", "solve", "verify bound"]
        self.candidates[1]["scope"] = "strategy_window"
        plan = self.plan()
        rows = self.provider.requests[0]["candidates"]
        self.assertEqual(len({row["candidate_digest"] for row in rows}), 3)
        self.assertEqual(rows[1]["candidate"]["scope"], "strategy_window")
        prediction = self.h.get_strategy_outcome_prediction(plan["candidates"][1]["prediction_id"])
        self.assertEqual(prediction.candidate.method["steps"][0], "derive bound")
        self.assertEqual(prediction.candidate.scope, "strategy_window")

    def test_over_budget_and_construction_failure_are_auditable_without_call(self):
        with patch.dict("os.environ", {"OR_HARNESS_INPUT_BUDGET_TOKENS": "200"}):
            plan = self.plan()
        self.assertEqual(plan["model_calls_made"], 0)
        self.assertEqual(len(self.provider.requests), 0)
        self.assertIsNone(plan["selected_prediction_id"])
        self.task["task_id"] = "construction-error"
        with patch("or_harness.world_model.strategy_prediction.build_joint_strategy_outcome_request",
                   side_effect=ValueError("fixture build failure")):
            plan = self.plan()
        self.assertEqual(plan["model_calls_made"], 0)
        prediction = self.h.get_strategy_outcome_prediction(plan["candidates"][0]["prediction_id"])
        self.assertEqual(prediction.trace.model_info["failure"]["kind"], "joint_request_construction")

    def test_missing_duplicate_unknown_mismatch_and_invalid_fields_fail_atomically(self):
        mutations = [lambda rows: rows.pop(), lambda rows: rows.append(copy.deepcopy(rows[0])),
            lambda rows: rows[0].update(candidate_id="other"),
            lambda rows: rows[0].update(candidate_digest="wrong"),
            lambda rows: rows[0].update(cost={"tool_calls": -2})]
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                self.task["task_id"] = "bad-" + str(index)
                self.provider.mutate = mutate
                plan = self.plan()
                self.assertIsNone(plan["selected_prediction_id"])
                self.assertEqual(plan["model_calls_made"], 1)
                self.assertTrue(all(r["prediction_status"] == "invalid" for r in plan["candidates"]))
                self.assertEqual(plan["planning_cost"]["cost"]["llm_tokens"], 150)

    def test_provider_failure_keeps_actual_partial_usage(self):
        def failed(request, timeout_s=None):
            raise ProviderError("timeout", usage={"prompt_tokens": 15, "completion_tokens": 4}, latency_s=.01)
        self.provider.predict = failed
        plan = self.plan()
        self.assertIsNone(plan["selected_prediction_id"])
        self.assertEqual(plan["model_calls_made"], 1)
        self.assertEqual(plan["planning_cost"]["cost"]["llm_tokens"], 19)

    def test_missing_usage_is_unknown_and_call_limit_prevents_send(self):
        self.provider.usage = None
        plan = self.plan()
        self.assertNotIn("llm_tokens", plan["planning_cost"]["cost"])
        self.assertIsNone(self.h.actions.get(plan["decision_action_id"]).outcome["wm_output_tokens"])
        self.assertIn("llm_tokens", self.h.budget.consumption("joint", "E")["unknown_dims"])
        self.task["task_id"] = "no-call"
        self.assertEqual(self.plan(max_model_calls=0)["model_calls_made"], 0)
        self.assertEqual(len(self.provider.requests), 1)

    def test_partial_usage_across_calls_remains_a_lower_bound(self):
        original = self.provider.predict
        def partial(request, timeout_s=None):
            response = original(request, timeout_s)
            if len(self.provider.requests) == 2:
                response["usage"] = None
            return response
        self.provider.predict = partial
        with patch.dict("os.environ", {"OR_HARNESS_WM_PREDICTION_MODE": "independent"}):
            plan = self.plan()
        self.assertEqual(plan["planning_cost"]["cost"]["llm_tokens"], 300)
        ledger = self.h.budget.consumption("joint", "E")
        self.assertEqual(ledger["total_cost"]["llm_tokens"], 300)
        self.assertIn("llm_tokens", ledger["unknown_dims"])
        self.assertEqual(self.h.budget.view("joint", "E", budget={"llm_tokens": 250})["status"], "exceeded")
        self.assertEqual(self.h.budget.view("joint", "E", budget={"llm_tokens": 400})["status"], "unconfirmed")

    def test_explicit_independent_and_complete_budgeted_fallback(self):
        with patch.dict("os.environ", {"OR_HARNESS_WM_PREDICTION_MODE": "independent"}):
            plan = self.plan()
        self.assertEqual(plan["model_calls_made"], 3)
        self.assertEqual(plan["planning_cost"]["cost"]["llm_tokens"], 450)
        self.task["task_id"] = "fallback"
        self.provider.mutate = lambda rows: rows.pop()
        with patch.dict("os.environ", {"OR_HARNESS_WM_INDEPENDENT_FALLBACK": "1"}):
            plan = self.plan(max_model_calls=4)
        self.assertEqual(plan["model_calls_made"], 4)
        self.assertEqual(plan["prediction_mode"], "independent_fallback")
        self.assertTrue(plan["prediction_fallback"]["completed"])
        self.assertEqual(plan["planning_cost"]["cost"]["llm_tokens"], 600)
        self.assertEqual(len(plan["candidates"]), 3)
        self.task["task_id"] = "fallback-no-budget"
        with patch.dict("os.environ", {"OR_HARNESS_WM_INDEPENDENT_FALLBACK": "1"}):
            plan = self.plan(max_model_calls=3)
        self.assertIsNone(plan["selected_prediction_id"])
        self.assertFalse(plan["prediction_fallback"]["performed"])
        self.assertEqual(plan["model_calls_made"], 1)

    def test_execute_selected_prediction_and_unselected_stays_unobserved(self):
        from or_harness.world_model.contracts import COST_CANDIDATE_SCOPE
        plan = self.plan()
        selected = self.h.get_strategy_outcome_prediction(plan["selected_prediction_id"])
        workspace = Path(self.home) / "solve"
        workspace.mkdir()
        script = workspace / "solve.py"
        script.write_text("import json\nwith open('result.json','w') as f:\n"
                          "    json.dump({'status':'optimal','objective_value':1,'runtime_seconds':.01},f)\n")
        record = self.h.execute(self.task, prediction_id=selected.prediction_id,
                                code_path=str(script), workspace=str(workspace), episode_id="E")
        self.assertEqual(record.strategy_id, selected.candidate.strategy_id)
        self.h.record(record)
        decision = self.h.actions.get(plan["decision_action_id"])
        execution = self.h.actions.get(record.action_id)
        end = time.time()
        self.h.report_action("finish_task", self.task, "E", started_at=end, ended_at=end, host_usage={
            "schema": "or-host-usage/1", "host": "test-host", "model": "scripted-host",
            "scope": COST_CANDIDATE_SCOPE, "report_id": "joint-c-window",
            "window": {"started_at": decision.ended_at, "ended_at": end,
                       "complete": True, "end_event": "finish_task"},
            "call_details": [{"id": "model-work", "kind": "model", "started_at": decision.ended_at + .0001,
                "ended_at": decision.ended_at + .0002, "prompt_tokens": 10, "completion_tokens": 11},
                {"id": "execute-work", "kind": "tool", "started_at": execution.started_at, "ended_at": execution.ended_at}],
            "call_details_complete": ["tool_calls", "llm_tokens", "output_tokens"],
            "provenance": {d: "provider_usage" for d in ("tool_calls", "llm_tokens", "output_tokens")},
            "measured": ["tool_calls", "llm_tokens", "output_tokens"]})
        result = self.h.close_episode("joint", "E")
        for row in result["evaluations"]:
            if row["prediction_id"] != selected.prediction_id:
                self.assertNotEqual(row["state"], "evaluated")
        selected_evaluation = next(row for row in result["evaluations"] if row["prediction_id"] == selected.prediction_id)
        observed = selected_evaluation["cost"]["observed_fact"]
        self.assertEqual(observed["values"]["output_tokens"], 11)  # excludes shared planning's 50
        self.assertGreaterEqual(observed["window"]["anchor"], decision.ended_at)
        self.assertEqual(self.h.get_strategy_outcome_prediction(selected.prediction_id).trace.model_info[
            "decision_action_id"], plan["decision_action_id"])

    def test_positive_unselected_hplus_stays_unobserved_and_failed_positive_schedules(self):
        from or_harness.world_model.hplus import jobs
        def positive(rows):
            for row in (rows[0], rows[-1]):
                row["capability_gain"] = {"decision": 1, "claim": "test a reusable mechanism"}
        self.provider.mutate = positive
        plan = self.plan()
        workspace = Path(self.home) / "failed"
        workspace.mkdir()
        script = workspace / "solve.py"
        script.write_text("raise RuntimeError('scripted technical failure')\n")
        record = self.h.execute(self.task, prediction_id=plan["selected_prediction_id"],
                                code_path=str(script), workspace=str(workspace), episode_id="E")
        self.h.record(record)
        self.h.report_action("finish_task", self.task, "E", outcome={"reason": "failed candidate abandoned"})
        closed = self.h.close_episode("joint", "E", terminal_state="failed")
        pending = [job for job in jobs(self.h) if job["state"] == "pending"]
        self.assertEqual([job["prediction_id"] for job in pending], [plan["selected_prediction_id"]])
        self.assertIn(plan["candidates"][0]["prediction_id"], closed["induction_schedule"]["unobserved_prediction_ids"])

    def test_cli_joint_http_wire_and_prompt(self):
        import contextlib
        import io
        from or_harness.cli import main
        seen = []
        def response(http_request, **transport):
            body = json.loads(http_request.data)
            request = json.loads(body["messages"][1]["content"])
            seen.append((body, request))
            result = self.provider.predict(request)
            return json.dumps({"choices": [{"message": {"content": json.dumps(result["payload"])},
                "finish_reason": "stop"}], "usage": result["usage"]}).encode()
        out = io.StringIO()
        with patch("or_harness.deadline_http.read_url", side_effect=response), patch.dict("os.environ", {"OR_WM_API_KEY": "test-key"}), contextlib.redirect_stdout(out):
            code = main(["--home", str(Path(self.home) / "cli-home"), "--world-model", "https://scripted.invalid/v1::fixture",
                "plan-next", "--task", json.dumps(self.task), "--episode", "CLI",
                "--candidates", json.dumps(self.candidates)])
        self.assertEqual(code, 0)
        self.assertIsNotNone(json.loads(out.getvalue())["result"]["selected_prediction_id"])
        self.assertEqual(len(seen), 1)
        body, request = seen[0]
        self.assertEqual(request["prediction_protocol"], JOINT_STRATEGY_OUTCOME_PROTOCOL_VERSION)
        self.assertIn("START WITH THE NEXT OBSERVATION", body["messages"][0]["content"])
        self.assertNotIn("request_size", request)
        self.assertNotIn("request_diagnostics", request)

    def test_builtin_synthetic_provider_supports_joint_without_extra_usage(self):
        from or_harness.experiments.runner import SimulationDecisionProvider
        self.h.strategy_predictions.provider = SimulationDecisionProvider()
        plan = self.plan()
        self.assertIsNotNone(plan["selected_prediction_id"])
        self.assertEqual(plan["model_calls_made"], 1)
        self.assertNotIn("llm_tokens", plan["planning_cost"]["cost"])
