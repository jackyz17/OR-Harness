"""Audit shared storage methods through joint planning, execution and history.

HTTP is mocked; the solve script only writes a synthetic allocation receipt.
Storage references and request-local history references are tested separately.
"""
import copy
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from helpers import HarnessTestCase
from test_candidate_execution import CandidateCase, METHOD
from test_joint_json_schema import MockHttp
from or_harness.api import ORHarness
from or_harness.cli import main
from or_harness.core.schema import normalize_method
from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
from or_harness.world_model.conditions import digest
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.execution_policy import execution_actions, selected_attempts, selection
from or_harness.world_model.request_budget import deduplicate_joint_material, resolve_joint_material
from or_harness.world_model.strategy_prediction import candidate_request_projection


class TestSharedMethodBinding(HarnessTestCase):
    def setUp(self):
        super().setUp()
        env = patch.dict(os.environ, {
            "OR_HARNESS_WM_PREDICTION_MODE": "joint", "OR_HARNESS_WM_INDEPENDENT_FALLBACK": "0",
            "OR_HARNESS_MAX_EXECUTION_RETRIES": "2", "OR_EMBEDDING_BACKEND": "local-hashing",
            "OR_WM_NO_RESPONSE_FORMAT": "", "OR_WM_ENABLE_THINKING": "0",
            "OR_WM_THINKING_TOKEN_BUDGET": "", "OR_WM_DUMP_FAILED_RESPONSE": "0",
        })
        env.start()
        self.addCleanup(env.stop)
        self.h = ORHarness(self.home, embedding=LocalHashEmbeddingBackend())
        self.addCleanup(self.h.close)
        self.method = {**copy.deepcopy(METHOD), "why": "Preserve the original coupled allocation",
            "fallback": "Report an implementation failure without changing the formulation",
            "extra": {"formulation": {"variables": ["x"], "integrality": True}}}
        self.work = Path(self.home) / "work"
        self.work.mkdir()
        self.code = self.work / "solve.py"
        self.write()

    def write(self, error=None):
        CandidateCase.write(self, error)
        if not error:
            self.code.write_text(self.code.read_text().replace(repr(METHOD), repr(self.method)))

    execute = CandidateCase.execute
    checked = CandidateCase.checked
    finish = CandidateCase.finish

    def plan_shared(self, mode):
        with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": mode}):
            self.provider = MockHttp()
        self.h.world_model = self.h.strategy_predictions.provider = self.provider
        self.task = {"task_id": "shared-" + mode, "family": "allocation",
                     "text": "Allocate one integer unit, x=1."}
        # Deliberately share the input object to expose any in-place mutation.
        candidates = [{"strategy_id": "shared", "solver": solver, "method": self.method}
                      for solver in ("highs", "pulp", "ortools")]
        before = copy.deepcopy(candidates)
        plan = self.h.plan_next(self.task, "E", candidates=candidates)
        self.assertEqual(candidates, before)
        self.assertEqual(plan["model_calls_made"], 1)
        self.assertEqual(len(self.provider.bodies), 1)
        self.assertIsNotNone(plan["selected_prediction_id"])
        return plan, self.h.strategy_predictions.get(plan["selected_prediction_id"])

    def test_shared_storage_roundtrip_keeps_full_candidate_and_selection_in_both_modes(self):
        for mode in ("json_object", "json_schema"):
            with self.subTest(mode=mode):
                plan, selected = self.plan_shared(mode)
                request = self.provider.requests[0]
                wire = json.loads(self.provider.bodies[0]["messages"][1]["content"])
                shared_refs = set()
                reopened = ORHarness(self.home, embedding=LocalHashEmbeddingBackend())
                try:
                    for planned, sent, transmitted in zip(plan["candidates"], request["candidates"], wire["candidates"]):
                        pid = planned["prediction_id"]
                        raw = self.h.store.loads(self.h.store.get_contract_prediction(pid))
                        shared_refs.add(raw["candidate"]["method"]["$shared"])
                        prediction = reopened.strategy_predictions.get(pid)
                        self.assertEqual(prediction.candidate.method, normalize_method(self.method))
                        self.assertEqual(sent["candidate"]["method"], normalize_method(self.method))
                        self.assertEqual(transmitted["candidate"], sent["candidate"])
                        self.assertEqual(planned["candidate_ref"], prediction.candidate.to_dict())
                        self.assertEqual(sent["candidate_digest"], digest(prediction.candidate.to_dict()))
                        inspected = reopened.inspect(bank="predictions", prediction_id=pid)
                        self.assertEqual(inspected["prediction"]["prediction"]["candidate"], prediction.candidate.to_dict())
                    self.assertEqual(len(shared_refs), 1)
                    self.assertEqual(len(reopened.strategy_predictions.query(task_id=self.task["task_id"])), 3)
                    choice = selection(reopened, selected)
                    self.assertEqual(choice.outcome["selected"]["method"], normalize_method(self.method))
                    decision = reopened.actions.get(plan["decision_action_id"])
                    self.assertEqual(decision.outcome["candidates"], plan["candidates"])
                finally:
                    reopened.close()

    def test_request_history_dedup_is_separate_and_keeps_candidates_intact(self):
        fact = {"evaluation_id": "synthetic-evaluation", "window": {"scope": "candidate"},
                "note": "synthetic immutable evidence " * 20}
        request = {"prediction_protocol": "wm-so-joint/1", "prediction_context": {}, "candidates": [
            {"candidate_id": "c" + str(i), "candidate_digest": digest(candidate), "candidate": candidate,
             "benefit_convention": {}, "prediction_context": {"cost_evidence": {
                 "cases": [{**copy.deepcopy(fact), "similarity": i / 10}]}}}
            for i, candidate in enumerate([CandidateRef(action_type="execute_strategy", solver=solver,
                method=self.method).to_dict() for solver in ("highs", "pulp", "ortools")])]}
        before = copy.deepcopy(request)
        deduplicate_joint_material(request)
        self.assertEqual(len(request["shared_history"]), 1)
        for row, original in zip(request["candidates"], before["candidates"]):
            self.assertEqual(row["candidate"], original["candidate"])
            self.assertEqual(row["candidate_digest"], digest(original["candidate"]))
            self.assertIn("history_ref", row["prediction_context"]["cost_evidence"]["cases"][0])
            projection = candidate_request_projection(request, row["candidate_id"])
            self.assertEqual(projection["candidate"], original["candidate"])
            self.assertEqual(projection["prediction_context"], original["prediction_context"])
        resolved = resolve_joint_material(request["candidates"], request["shared_history"])
        self.assertEqual(resolved, before["candidates"])

    def test_explicit_omitted_and_different_methods_retry_evaluation_and_history(self):
        for mode in ("json_object", "json_schema"):
            with self.subTest(mode=mode):
                plan, prediction = self.plan_shared(mode)
                choice = selection(self.h, prediction)
                different = {**copy.deepcopy(self.method), "steps": ["Use a different formulation"]}
                for kwargs, message in (({"method": different}, "explicit method contradicts"),
                                        ({"solver": "highs"}, "explicit arguments contradict"),
                                        ({"config": {"seed": 7}}, "explicit config contradicts")):
                    with self.assertRaisesRegex(ValueError, message):
                        self.execute(prediction, **kwargs)
                self.assertEqual(execution_actions(self.h, prediction), [])
                self.write("synthetic local API misuse")
                first = self.execute(prediction, method=copy.deepcopy(self.method))
                self.assertIsNone(first.method_actual)  # A failed plan is not a performed method.
                self.write()
                second = self.execute(prediction, repair="Fix the API call without changing the method")
                self.checked(second)
                frozen = self.h.strategy_predictions.get(prediction.prediction_id)
                actions = execution_actions(self.h, frozen)
                self.assertEqual(len(actions), 2)
                self.assertEqual(len(selected_attempts(self.h, self.task["task_id"])), 1)
                self.assertEqual(selection(self.h, frozen).action_id, choice.action_id)
                self.assertEqual([a.params["formal_execution_index"] for a in actions], [1, 2])
                self.assertEqual(actions[1].params["retry_of"], first.action_id)
                for action in actions:
                    self.assertEqual(action.params["prediction_id"], prediction.prediction_id)
                    self.assertEqual(action.params["method_planned"]["steps"], self.method["steps"])
                stored = self.h.bank.get(second.execution_id)
                self.assertEqual(stored.method_actual, normalize_method(self.method))
                self.assertEqual(stored.method_planned["extra"], self.method["extra"])
                self.assertEqual(self.h.bank.get(first.execution_id).method_actual, None)
                closed = self.finish(prediction, [first, second])
                evaluation = next(e for e in closed["evaluations"] if e["prediction_id"] == prediction.prediction_id)
                self.assertEqual(evaluation["method_actual"], stored.method_actual)
                self.assertEqual(evaluation["benefit"]["observed"], 1)
                cost = evaluation["cost"]["observed_fact"]
                self.assertEqual(cost["values"]["output_tokens"], 201)
                self.assertEqual(set(cost["execution_ids"]), {first.execution_id, second.execution_id})
                self.assertEqual(evaluation["risk"]["r_events_observation"]["events"]["implementation_failure"]["label"], 1)
                self.assertEqual(len(self.provider.bodies), 1)
                next_task = {**self.task, "task_id": "next-" + mode}
                candidate = CandidateRef(action_type="execute_strategy", strategy_id="shared",
                    solver="ortools", method=copy.deepcopy(self.method), task_id=next_task["task_id"], episode_id="NEXT")
                context = self.h.build_prediction_context(next_task, "NEXT", candidates=[candidate])
                pool = context.history_retrieval["pool"]
                row = next(r for r in pool if r["execution_id"] == second.execution_id)
                self.assertEqual(row["method"]["planned"]["steps"], self.method["steps"])
                self.assertEqual(row["method"]["actual"]["steps"], self.method["steps"])
                from or_harness.world_model.history_retrieval import _method_scores
                self.assertIsNotNone(_method_scores(row, context.history_retrieval, candidate)["method"])

    def test_cli_inspect_then_explicit_execute_reads_the_full_method(self):
        def cli(args):
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["--home", self.home, *args])
            self.assertEqual(rc, 0, out.getvalue())
            return json.loads(out.getvalue())["result"]

        for mode in ("json_object", "json_schema"):
            with self.subTest(mode=mode):
                _, prediction = self.plan_shared(mode)
                inspected = cli(["inspect", "--bank", "predictions", "--prediction", prediction.prediction_id])
                method = inspected["prediction"]["prediction"]["candidate"]["method"]
                self.assertEqual(method, normalize_method(self.method))
                result = cli(["execute", "--task", json.dumps(self.task), "--episode", "E",
                    "--prediction", prediction.prediction_id, "--code", str(self.code),
                    "--workspace", str(self.work), "--method", json.dumps(method)])
                self.assertEqual(result["execution"]["method_planned"]["steps"], self.method["steps"])
                self.assertEqual(result["execution"]["method_actual"], normalize_method(self.method))
                self.assertEqual(len(self.provider.bodies), 1)
