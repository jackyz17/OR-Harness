"""Single-attempt technical R and common-term strategy comparison."""

from decision_fixtures import bind_legacy, execute_scored, planned_prediction

import copy
import json
import time
from pathlib import Path

from or_harness.api import ORHarness
from or_harness.execution.executor import SafePythonExecutor
from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
from or_harness.world_model.contracts import R_OBSERVATION_VERSION
from or_harness.world_model.contracts import ActionSpec
from tests.harness.g_fixtures import GCase, GProvider, G_PAYLOAD, COUPLED


def payload(probability=.2, *, cost=None, diagnostics=None):
    out = copy.deepcopy(G_PAYLOAD)
    out["benefit"]["value"] = .5
    out["cost"] = {"output_tokens": 0} if cost is None else cost
    out["risk"] = {"events": ([] if probability is None else [
        {"event": "implementation_failure", "probability": probability}]) + (diagnostics or [])}
    return out


#: Short names -> the event names the framework observes. An event passed as
#: an explicit ``None`` is OMITTED (unknown), never written as a zero.
_EVENT_NAMES = {"implementation_failure": "implementation_failure",
                "timeout": "timeout",
                "environment_failure": "environment_failure"}


def events_payload(**events):
    """A well-formed payload whose risk events are exactly the given ones."""
    out = copy.deepcopy(G_PAYLOAD)
    out["benefit"]["value"] = .5
    out["cost"] = {"output_tokens": 0}
    out["risk"] = {"events": [
        {"event": _EVENT_NAMES[name], "probability": probability}
        for name, probability in events.items() if probability is not None]}
    return out


class CandidateProvider(GProvider):
    def __init__(self):
        super().__init__()
        self.by_candidate = {}

    def predict(self, request, timeout_s=None):
        if self.by_candidate:
            self.payload = copy.deepcopy(self.by_candidate[request["candidate"]["strategy_id"]])
        return super().predict(request, timeout_s)


class RCase(GCase):
    def setUp(self):
        super().setUp()
        self.provider = CandidateProvider()
        self.provider.payload = payload()
        self.h = ORHarness(home=self.home, world_model=self.provider,
            embedding=LocalHashEmbeddingBackend(), execution_context={
                "solver_interface": "highs", "phase": "initial_modelling"})
        self.addCleanup(self.h.close)

    def predict_r(self, *, episode="ep1", probability=.2, omit_r=False, scope="attempt",
                  events=None):
        self.provider.payload = payload(probability) if events is None else events_payload(**events)
        if omit_r:
            self.provider.payload.pop("risk")
        candidate = {"action_type": "execute_strategy", "strategy_id": "S04", "solver": "highs", "method": COUPLED, "scope": scope}
        if scope == "strategy_window":
            candidate["window_id"] = "win::" + self.task["task_id"] + "::" + episode + "::S04"
        return planned_prediction(self.h,self.task, candidate, episode)

    def body(self, prediction=None, *, text=None, episode="ep1", candidate_complete=True, coverage_complete=None):
        if prediction:
            episode = prediction.candidate.episode_id
        root = Path(self.home) / (prediction.prediction_id if prediction else "unpredicted-" + episode)
        root.mkdir(exist_ok=True)
        (root / "solve.py").write_text(text or "import json\njson.dump({'status':'optimal','objective_value':1},open('result.json','w'))\n")
        r = execute_scored(self.h,self.task, "S04", str(root / "solve.py"), str(root), solver="highs", episode_id=episode,
                           prediction_id=prediction.prediction_id if prediction else None)
        self.h.record(r)
        # New window negatives require an explicit complete implementation
        # observation; a successful formal receipt alone is insufficient.
        action = self.h.actions.get(r.action_id)
        choice = self.h.actions.get(action.params['decision_choice_action_id'])
        stop = time.time()
        self.h.report_action('verify', self.task, episode, ended_at=stop, outcome={
            'implementation_coverage': {'selection_action_id': choice.action_id,
                'from': choice.started_at, 'through': stop,
                'complete': r.execution_features['technical_outcome']['label'] is not None if coverage_complete is None else coverage_complete,
                'implemented': True, 'candidate_complete': candidate_complete, 'observer': 'fixture-auditor',
                'evidence_refs': ['fixture:script-and-complete-execution-span']}})
        return r

    def host_timeout(self, prediction):
        now = time.time()
        return self.h.record_session(self.task["task_id"], prediction.candidate.episode_id,
            scope="candidate", reason="host_solve_wall_timeout", interrupt_id="fixture-" + prediction.prediction_id,
            interrupt={"process_stopped": True, "cause": "wall_clock_timeout", "phase": "technical_verification",
                "host_round": 1, "occurred_at": now, "stopped_at": now, "elapsed_s": 1., "wall_budget_s": 1.,
                "budget_scope": "host_solve_round", "remaining_task_wall_s": 10., "observer": "fixture host",
                "evidence_refs": ["fixture:confirmed-wall-stop"]})

    def fact(self, evaluation):
        return evaluation["risk"]["implementation_observation"]


class TestTechnicalRLabels(RCase):
    def test_value_error_network_flow_is_code_failure(self):
        p = self.predict_r()
        r = self.body(p, text="raise ValueError('invalid network flow indices')\n")
        self.assertEqual(self.h.bank.get(r.execution_id).failures[0].error_class, "model")
        e = self.close_g()["evaluations"][0]
        self.assertEqual(self.fact(e)["label"], 1)
        self.assertEqual(self.fact(e)["exception_type"], "ValueError")
        scored = next(s for s in e["risk"]["scored"] if s["event"] == "implementation_failure")
        self.assertEqual(scored["observation_rule_version"], R_OBSERVATION_VERSION)
        self.assertAlmostEqual(scored["brier"], .64)

    def test_optimal_without_objective_is_protocol_failure(self):
        p = self.predict_r()
        r = self.body(p, text="import json\njson.dump({'status':'optimal'},open('result.json','w'))\n")
        e = self.close_g()["evaluations"][0]
        self.assertEqual(self.fact(e)["label"], 1)
        self.assertIn("feasible status without objective_value", self.fact(e)["protocol_problems"])
        self.assertEqual(r.quality["status"], "optimal")

    def test_malformed_result_and_syntax_are_technical_failures(self):
        for i, text in enumerate(("open('result.json','w').write('[]')\n", "if True print('bad')\n")):
            with self.subTest(text=text):
                p = self.predict_r(episode="malformed-" + str(i))
                self.body(p, text=text)
                e = self.close_g(episode=p.candidate.episode_id)["evaluations"][0]
                self.assertEqual(self.fact(e)["label"], 1)

    def test_legal_infeasible_is_technical_success(self):
        p = self.predict_r()
        self.body(p, text="import json\njson.dump({'status':'infeasible'},open('result.json','w'))\n")
        e = self.close_g()["evaluations"][0]
        self.assertEqual(self.fact(e)["label"], 0)
        self.assertEqual(e["risk"]["observed_units"]["solver_reported_infeasible"]["label"], "occurred")

    def test_valid_delivery_after_a_caught_exception_is_technical_success(self):
        p = self.predict_r()
        self.body(p, text="import json, sys\ntry:\n    raise ValueError('bad network flow indices')\nexcept ValueError as exc:\n    print('ValueError: ' + str(exc), file=sys.stderr)\njson.dump({'status':'optimal','objective_value':1},open('result.json','w'))\n")
        e = self.close_g()["evaluations"][0]
        self.assertEqual(self.fact(e)["label"], 0)
        self.assertEqual(self.fact(e)["exit_code"], 0)

    def test_explicit_contract_violation_is_implementation_failure(self):
        p = self.predict_r()
        self.body(p, text="import os\nos.system('echo blocked')\n")
        e = self.close_g()["evaluations"][0]
        self.assertEqual(self.fact(e)["label"], 1)
        c = self.h.calibration_summary()["technical_r"]["coverage"]
        self.assertEqual(c, {"n_selected_windows": 1, "n_actual_attempts": 1, "n_known_labels": 1,
                             "n_reported_probabilities": 1, "n_scorable": 1})

    def test_normal_timeout_is_unknown(self):
        self.h.executor = SafePythonExecutor(timeout_seconds=1)
        p = self.predict_r()
        self.body(p, text="import time\ntime.sleep(2)\n")
        e = self.close_g()["evaluations"][0]
        self.assertIsNone(self.fact(e)["label"])
        self.assertIsNone(e["risk"]["observed_units"]["timeout"]["label"])
        self.assertEqual(self.fact(e)["formal_technical_outcome"]["r_events"]["timeout"]["label"], 1)

    def test_only_a_sourced_code_timeout_assessment_makes_a_positive(self):
        self.h.executor = SafePythonExecutor(timeout_seconds=1)
        p = self.predict_r()
        r = self.body(p, text="import sys\nprint('unexpected busy loop',file=sys.stderr,flush=True)\nwhile True: pass\n")
        self.h.bank.annotate_features(r.execution_id, {"technical_failure_evidence": {
            "kind": "code_caused_timeout", "source": "test source/trace inspection",
            "assessment": "The captured submitted script enters an unconditional busy loop after the captured trace.",
            "evidence_refs": ["artifacts.submitted_script", "artifacts.stderr_clip"]}})
        self.assertEqual(self.fact(self.close_g()["evaluations"][0])["label"], 1)

    def test_failure_and_repair_have_separate_labels_even_for_window_predictions(self):
        a = self.predict_r(scope="strategy_window")
        first = self.body(a, text="raise TypeError('bad API argument')\n")
        b = self.predict_r(scope="strategy_window")
        second = self.body(b)
        result = self.close_g()
        by_id = {self.fact(e)["execution_id"]: self.fact(e)["label"] for e in result["evaluations"]}
        self.assertEqual(by_id, {first.execution_id: 1, second.execution_id: 0})
        coverage = self.h.calibration_summary()["technical_r"]["coverage"]
        self.assertEqual(coverage, {"n_selected_windows": 2, "n_actual_attempts": 2, "n_known_labels": 2,
                                    "n_reported_probabilities": 2, "n_scorable": 2})
        self.close_g()
        self.assertEqual(self.h.calibration_summary()["technical_r"]["coverage"], coverage)

    def test_business_failure_keeps_semantic_evidence_and_technical_success(self):
        p = self.predict_r()
        r = self.run_g(p, split=True)
        self.check_g(r, fidelity="deviated", failure="implementation")
        e = self.close_g()["evaluations"][0]
        self.assertIsNone(self.fact(e)["label"])
        self.assertEqual(self.fact(e)["formal_technical_outcome"]["label"], 0)
        self.assertNotEqual(e["benefit"].get("label_eligibility"), "attributable")

    def test_legacy_prediction_errors_keep_the_legacy_rule(self):
        p = self.predict_r()
        p.trace.model_info.pop("risk_convention")
        self.h.strategy_predictions._save(p)  # simulate an archived pre-rule prediction
        self.body(p, text="import json\njson.dump({'status':'optimal'},open('result.json','w'))\n")
        e = self.close_g()["evaluations"][0]
        self.assertNotIn("implementation_observation", e["risk"])
        old = next(s for s in e["risk"]["scored"] if s["event"] == "implementation_failure")
        self.assertEqual(old["label"], "not_occurred")
        self.assertIsNone(old["observation_rule_version"])
        self.assertEqual(self.h.calibration_summary()["technical_r"]["coverage"]["n_scorable"], 0)


class TestRFeedback(RCase):
    def test_execution_labels_deduplicate_and_raw_probabilities_are_retained(self):
        a = self.predict_r(probability=.123456789)
        r = self.body(a)
        # An inspection-only forecast does not start another candidate window.
        b = self.h.predict_strategy_outcome(self.task, {"action_type": "execute_strategy",
            "strategy_id": "S04", "solver": "highs", "method": COUPLED}, "ep1")
        # Historical multi-binding is readable, but the unselected forecast
        # has no implementation window and receives no counterfactual label.
        bind_legacy(self.h,b.prediction_id, r.action_id)
        result = self.close_g()
        e = next(e for e in result["evaluations"] if e["prediction_id"] == a.prediction_id)
        scored = next(s for s in e["risk"]["scored"] if s["event"] == "implementation_failure")
        self.assertEqual(scored["predicted_probability"], .123456789)
        stats = self.h.calibration_summary()["technical_r"]
        self.assertEqual(stats["coverage"], {"n_selected_windows": 1, "n_actual_attempts": 1, "n_known_labels": 1,
            "n_reported_probabilities": 1, "n_scorable": 1})
        self.assertEqual(stats["groups"][0]["n_scored_distinct_episodes"], 1)
        self.assertAlmostEqual(stats["groups"][0]["mean_brier"], .123456789 ** 2)

    def test_later_offline_execution_is_outside_the_published_episode(self):
        self.body(episode="past")
        self.close_g("past")
        self.body(episode="past", text="raise ValueError('later network flow failure')\n")
        stats = self.h.calibration_summary()["technical_r"]
        self.assertEqual(stats["coverage"]["n_actual_attempts"], 1)
        self.assertEqual(stats["groups"][0]["implementation_clear_windows"], 1)

    def test_frozen_context_keeps_only_history_visible_at_its_decision(self):
        past = self.body(episode="past")
        self.close_g("past")
        ctx = self.h.build_prediction_context(self.task, "frozen")
        later = self.body(episode="later",
                          text="raise ValueError('network flow failure')\n")
        self.close_g("later")
        self.h.predict_strategy_outcome(self.task, {"action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": COUPLED}, "frozen", context=ctx)
        evidence = self.provider.requests[-1]["prediction_context"]["implementation_r_evidence"]
        # The frozen context's local cases were selected BEFORE the later
        # execution existed: only the past attempt can appear.
        execution_ids = {case["execution_id"] for case in evidence["cases"]}
        self.assertIn(past.execution_id, execution_ids)
        self.assertNotIn(later.execution_id, execution_ids)

    def test_unpredicted_execution_supplies_first_request_history_and_reusable_script(self):
        r = self.body(episode="unpredicted")
        self.close_g("unpredicted")
        stats = self.h.calibration_summary()["technical_r"]
        self.assertEqual(stats["coverage"], {"n_selected_windows": 1, "n_actual_attempts": 1, "n_known_labels": 1,
            "n_reported_probabilities": 0, "n_scorable": 0})
        self.task = dict(self.task, task_id="new-task")
        self.predict_r(episode="first")
        evidence = self.provider.requests[-1]["prediction_context"]["implementation_r_evidence"]
        self.assertEqual(len(evidence["cases"]), 1)
        case = evidence["cases"][0]
        self.assertEqual(case["execution_id"], r.execution_id)
        self.assertEqual(case["events"]["implementation_failure"]["label"], 0)
        self.assertTrue(case.get("reusable_script"))
        self.assertNotIn("technical_r", self.provider.requests[-1]["prediction_context"]["strategy_outcome_calibration"])

    def test_omitted_r_still_counts_labels_and_future_open_attempts_do_not_leak(self):
        p = self.predict_r(omit_r=True)
        self.body(p)
        self.close_g()
        p2 = self.predict_r(episode="open")
        self.body(p2, text="raise ValueError('bad network flow')\n")
        self.predict_r(episode="next")
        evidence = self.provider.requests[-1]["prediction_context"]["implementation_r_evidence"]
        # The closed attempt is a calibration case; the still-open attempt is
        # visible as an EXECUTION-ONLY technical fact (it happened before
        # this decision) but it never becomes a calibration label.
        by_status = {}
        for case in evidence["cases"]:
            by_status.setdefault(case.get("evidence_status"), []).append(case)
        self.assertEqual(len(by_status.get("closed_pair") or []), 1)
        self.assertTrue(by_status.get("execution_only"))
        for case in by_status.get("execution_only") or []:
            self.assertNotIn("evaluation_id", case)
            self.assertNotIn("brier", case["events"]["implementation_failure"])
        # The GLOBAL base rates still count the closed window only.
        rates = evidence["global_event_base_rates"]
        self.assertEqual(rates["implementation_failure"]["n_known_labels"], 1)
        self.assertEqual(self.h.calibration_summary()["technical_r"]["coverage"]["n_reported_probabilities"], 0)

    def test_missing_agent_identity_uses_history_but_other_interface_is_not_same_interface(self):
        self.body(episode="history")
        self.close_g("history")
        self.provider.payload = payload()
        planned_prediction(self.h,self.task, {"action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "pulp", "method": COUPLED}, "other-interface")
        other = self.provider.requests[-1]["prediction_context"]["implementation_r_evidence"]
        # A different solver interface is NOT labelled as same-interface
        # evidence. It may still be a weaker technical case when the method
        # itself is similar, but its relevance code says so.
        self.assertFalse(any(case["relevance"] == "same_solver_interface"
                             for case in other["cases"]))
        self.h.execution_context = {}
        self.predict_r(episode="missing")
        evidence = self.provider.requests[-1]["prediction_context"]["implementation_r_evidence"]
        self.assertGreaterEqual(len(evidence["cases"]), 1)
        self.assertEqual(evidence["missing"], [])
        self.assertNotIn("execution_agent", evidence)
        for case in evidence["cases"]:
            self.assertNotIn("execution_agent", case.get("conditions") or {})

    def test_usage_report_identity_does_not_split_technical_history(self):
        for episode, model in (("first", "model-a"), ("second", "model-b")):
            r = self.body(episode=episode)
            self.h.bank.annotate_features(r.execution_id, {
                "host_usage": {"host": "test-host", "model": model}})
            self.close_g(episode)
        stats = self.h.calibration_summary()["technical_r"]
        self.assertEqual(len(stats["groups"]), 1)
        self.assertEqual(stats["groups"][0]["implementation_clear_windows"], 2)
        self.assertEqual(stats["groups"][0]["n_distinct_episodes"], 2)


class TestCommonCRScoring(RCase):
    def plan(self, a, b, **limits):
        self.provider.by_candidate = {"S04": a, "S06": b}
        result = self.h.plan_next(self.task, "ep1", candidates=[
            ActionSpec("execute_strategy", self.task["task_id"], strategy_id=s, solver="highs", method=COUPLED)
            for s in ("S04", "S06")], limits={"horizon": 1, "alpha": 1, "beta": 1, "gamma": 1,
                "cost_weights": {"output_tokens": 1, "remaining_latency_s": 1, "tool_calls": 1, "retries": 1},
                "cost_scales":{"output_tokens":700000,"remaining_latency_s":240,"tool_calls":10,"retries":3}, **limits})
        return [row["score"] for row in result["candidates"]]

    def test_timeout_is_dropped_when_a_peer_cannot_supply_it(self):
        # timeout IS an R event now, but the common-set rule drops it for the
        # whole comparison when the peer left it unknown: R falls back to the
        # implementation probability, never to the peer's implicit zero.
        scores = self.plan(payload(.2, diagnostics=[{"event": "timeout", "probability": .8}]), payload(.2))
        self.assertEqual([s["risk_effective"] for s in scores], [.2, .2])
        self.assertEqual([s["utility"] for s in scores], [.3, .3])

    def test_missing_r_is_omitted_for_everyone(self):
        scores = self.plan(payload(.2), payload(None))
        self.assertEqual([s["utility"] for s in scores], [.5, .5])
        self.assertEqual([s["risk_probability"] for s in scores], [.2, None])
        self.assertTrue(all(s["risk_effective"] is None and "R" not in s["scoring_basis"]["terms"] for s in scores))

    def test_common_tokens_do_not_charge_unknown_time(self):
        a = payload(None, cost={"output_tokens": 500000, "remaining_latency_s": 120})
        b = payload(None, cost={"output_tokens": 700000})
        scores = self.plan(a, b)
        self.assertTrue(all(s["scoring_basis"]["cost_dimensions"] == ["output_tokens"] for s in scores))
        self.assertAlmostEqual(scores[0]["cost_normalized"], 500000/(500000+700000), places=6)
        self.assertEqual(scores[1]["cost_normalized"], .5)
        self.assertIsNone(scores[1]["cost_reported"]["values"].get("remaining_latency_s"))

    def test_explicit_zero_in_all_candidates_is_valid(self):
        scores = self.plan(payload(0), payload(0))
        self.assertEqual([s["utility"] for s in scores], [.5, .5])
        self.assertTrue(all(s["scoring_basis"]["terms"] == ["G", "C", "R"] for s in scores))
        self.assertEqual([s["risk_effective"] for s in scores], [0, 0])

    def test_no_common_cost_dimension_is_explicitly_incomparable(self):
        scores = self.plan(payload(None, cost={"tool_calls": 2}),
                           payload(None, cost={"remaining_latency_s": 120}))
        self.assertTrue(all(s["cost_normalized"] is None and "cost" in s["incomparable"] for s in scores))
        self.assertEqual([s["utility"] for s in scores], [.5, .5])
        self.assertTrue(all(s["scoring_basis"]["terms"] == ["G"] for s in scores))

    def test_old_component_is_not_a_common_scale(self):
        # solver_runtime_s is an execution observation; it cannot become a
        # shared U dimension or a component of the remaining-task total.
        scores = self.plan(payload(None, cost={"remaining_latency_s": 120, "solver_runtime_s": 2}),
                           payload(None, cost={"solver_runtime_s": 3}))
        self.assertTrue(all("solver_runtime_s" not in s["scoring_basis"]["cost_dimensions"]
                            for s in scores))
        self.assertTrue(all(s["cost_normalized"] is None for s in scores))

    def test_all_valid_data_uses_common_container_and_keeps_components_visible(self):
        scores = self.plan(payload(.2, cost={"output_tokens": 50, "remaining_latency_s": 120}),
                           payload(.3, cost={"output_tokens": 70, "remaining_latency_s": 240}))
        self.assertTrue(all(s["scoring_basis"]["cost_dimensions"] == ["output_tokens", "remaining_latency_s"] for s in scores))
        self.assertTrue(all(s["scoring_basis"]["terms"] == ["G", "C", "R"] for s in scores))
        self.assertTrue(all(not s["scoring_basis"]["partial"] for s in scores))
        self.assertNotIn("solver_runtime_s", scores[0]["cost_reported"]["values"])

    def test_off_yardstick_candidate_does_not_change_the_common_basis(self):
        a, b = payload(.2, cost={"output_tokens": 10}), payload(None, cost={"output_tokens": 1000000})
        b["benefit"].update(kind="solution_quality", metric="normalized_objective_gap", unit="1-gap")
        scores = self.plan(a, b)
        self.assertIsNone(scores[1]["utility"])
        self.assertEqual(scores[0]["scoring_basis"]["cost_scales"]["output_tokens"], 700000)
        self.assertEqual(scores[0]["scoring_basis"]["terms"], ["G", "C", "R"])
        self.assertEqual(len(scores[0]["scoring_basis"]["participant_prediction_ids"]), 1)

    def test_explicit_legacy_cost_scope_is_not_relabelled_as_remaining(self):
        from or_harness.world_model.planner import score_strategy_outcome_predictions, PlanLimits
        a, b = self.predict_r(), self.predict_r(episode="second")
        a.cost.scope = "attempt"  # replay a legacy explicit narrow declaration
        scores = score_strategy_outcome_predictions([a, b], PlanLimits())
        self.assertTrue(all(s.cost_normalized is None for s in scores))
        self.assertTrue(all(s.scoring_basis["omitted_cost_dimensions"]["output_tokens"]["reason"] ==
                            "different or unknown measurement scopes" for s in scores))

    def test_non_json_r_values_become_unknown_without_losing_g_or_c(self):
        for index, invalid in enumerate((True, "0.2", -1, 1.2, float("nan"), float("inf"), 10 ** 400)):
            with self.subTest(invalid=invalid):
                self.task = {**self.task, 'task_id': 'invalid-risk-' + str(index)}
                p = self.predict_r(episode="invalid" + str(index), probability=invalid)
                self.assertEqual(p.status, "valid")
                self.assertIsNone(p.risk.events[0].probability)
                self.assertIsNotNone(p.benefit.value)
                self.assertIsNotNone(p.cost)
                self.assertIn("risk.implementation_failure", p.trace.unsupported_fields)


class TestMultiEventRParsing(RCase):
    """The three R events are parsed under ONE strict rule each."""

    def test_request_supplies_the_authoritative_event_definitions(self):
        from or_harness.world_model.strategy_prediction import (
            STRATEGY_OUTCOME_SYSTEM_PROMPT)
        from or_harness.world_model.contracts import (
            R_EVENT_DEFINITIONS, R_EVENTS)
        self.predict_r()
        definitions = self.provider.requests[-1]['risk_convention']['event_definitions']
        self.assertEqual(definitions, R_EVENT_DEFINITIONS)
        for name in R_EVENTS:
            self.assertIn(name, STRATEGY_OUTCOME_SYSTEM_PROMPT)
            self.assertNotIn(definitions[name], STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertIn('request.risk_convention.event_definitions', STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertIn("MAXIMUM single-event probability",
                      STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertIn("NOT a joint failure probability",
                      STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertIn("Consider ALL THREE explicitly",
                      STRATEGY_OUTCOME_SYSTEM_PROMPT)

    def test_request_declares_the_three_events_and_the_max_rule(self):
        self.predict_r()
        convention = self.provider.requests[-1]["risk_convention"]
        self.assertEqual(convention["scoring_rule_version"],
                         "wm-r-max-event/2")
        self.assertEqual(convention["observation_rule_version"],
                         R_OBSERVATION_VERSION)
        self.assertEqual(tuple(convention["events"]),
                         ("implementation_failure", "timeout",
                          "environment_failure"))
        self.assertEqual(convention["aggregation"], "max_common_event")
        self.assertIn("NOT a joint failure probability",
                      convention["interpretation"])
        self.assertIn("timeout", convention["event_definitions"])
        self.assertIn("environment_failure",
                      convention["event_definitions"])

    def test_duplicate_timeout_proves_nothing_and_is_marked_unusable(self):
        self.provider.payload = events_payload(implementation_failure=.2)
        self.provider.payload["risk"]["events"] += [
            {"event": "timeout", "probability": .8},
            {"event": "timeout", "probability": .3}]
        p = planned_prediction(self.h, self.task, {
            "action_type": "execute_strategy", "strategy_id": "S04",
            "solver": "highs", "method": COUPLED}, "ep1")
        self.assertEqual(p.status, "valid")
        timeouts = [e for e in p.risk.events if e.event == "timeout"]
        self.assertEqual(len(timeouts), 2)
        self.assertTrue(all(e.probability is None for e in timeouts))
        self.assertIn("duplicate timeout", p.trace.unsupported_fields["risk.timeout"])
        # The valid implementation probability is untouched.
        impl = [e for e in p.risk.events
                if e.event == "implementation_failure"]
        self.assertEqual(impl[0].probability, .2)
        self.assertNotIn("risk.implementation_failure",
                         p.trace.unsupported_fields)

    def test_illegal_probability_is_unusable_and_never_converted(self):
        for index, invalid in enumerate((True, "0.8", -0.1, 1.1,
                                         float("nan"), float("inf"))):
            with self.subTest(invalid=invalid):
                self.task = {**self.task, 'task_id': 'invalid-risk-' + str(index)}
                self.provider.payload = events_payload(
                    implementation_failure=.2, timeout=invalid)
                p = planned_prediction(self.h, self.task, {
                    "action_type": "execute_strategy", "strategy_id": "S04",
                    "solver": "highs", "method": COUPLED},
                    "ep" + str(index))
                self.assertEqual(p.status, "valid")
                by_name = {e.event: e.probability for e in p.risk.events}
                self.assertIsNone(by_name["timeout"])
                self.assertEqual(by_name["implementation_failure"], .2)
                self.assertIn("risk.timeout", p.trace.unsupported_fields)

    def test_explicit_zero_is_a_supplied_probability(self):
        p = self.predict_r(events={"implementation_failure": 0,
                                   "timeout": 0,
                                   "environment_failure": 0})
        self.assertEqual(p.status, "valid")
        by_name = {e.event: e.probability for e in p.risk.events}
        self.assertEqual(by_name, {"implementation_failure": 0,
                                   "timeout": 0,
                                   "environment_failure": 0})
        self.assertFalse(any(key.startswith("risk.")
                             for key in p.trace.unsupported_fields))


class TestCommonMaxRScoring(TestCommonCRScoring):
    """E is the COMMON valid event set; R = max(p(event)) over E."""

    def test_timeout_that_every_candidate_supplies_enters_r(self):
        scores = self.plan(events_payload(implementation_failure=.2,
                                          timeout=.8),
                           events_payload(implementation_failure=.4,
                                          timeout=.1))
        self.assertEqual([s["risk_effective"] for s in scores], [.8, .4])
        self.assertAlmostEqual(scores[0]["utility"], .5 - .8)
        self.assertAlmostEqual(scores[1]["utility"], .5 - .4)
        self.assertTrue(all(s["scoring_basis"]["terms"] == ["G", "C", "R"]
                            for s in scores))
        self.assertTrue(all(
            s["scoring_basis"]["risk_events"]
            == ["implementation_failure", "timeout"] for s in scores))
        self.assertEqual(scores[0]["scoring_basis"]["risk_max_source"],
                         {"event": "timeout", "probability": .8})
        self.assertEqual(scores[1]["scoring_basis"]["risk_max_source"],
                         {"event": "implementation_failure",
                          "probability": .4})
        self.assertIn("environment_failure",
                      scores[0]["scoring_basis"]["omitted_risk_events"])
        self.assertIn("NOT a joint failure probability",
                      scores[0]["scoring_basis"]["risk_interpretation"])

    def test_timeout_only_is_r_when_every_candidate_supplies_it(self):
        scores = self.plan(events_payload(timeout=.6),
                           events_payload(timeout=.3))
        self.assertEqual([s["risk_effective"] for s in scores], [.6, .3])
        self.assertEqual(scores[0]["scoring_basis"]["risk_event"], "timeout")
        self.assertEqual(scores[0]["scoring_basis"]["risk_events"],
                         ["timeout"])

    def test_missing_event_is_removed_for_everyone_not_imputed_as_zero(self):
        scores = self.plan(events_payload(implementation_failure=.2,
                                          timeout=.8),
                           events_payload(implementation_failure=.2))
        self.assertEqual([s["risk_effective"] for s in scores], [.2, .2])
        omitted = scores[0]["scoring_basis"]["omitted_risk_events"]["timeout"]
        self.assertEqual(omitted["prediction_ids"],
                         [scores[1]["prediction_id"]])
        self.assertIn("unknown, never imputed as 0",
                      omitted["reasons"][scores[1]["prediction_id"]])

    def test_duplicate_event_drops_the_event_for_the_whole_comparison(self):
        peer = events_payload(implementation_failure=.2)
        peer["risk"]["events"] += [
            {"event": "timeout", "probability": .8},
            {"event": "timeout", "probability": .3}]
        self.provider.by_candidate = {
            "S04": events_payload(implementation_failure=.2, timeout=.8),
            "S06": peer}
        result = self.h.plan_next(self.task, "ep1", candidates=[
            ActionSpec("execute_strategy", self.task["task_id"],
                       strategy_id=s, solver="highs", method=COUPLED)
            for s in ("S04", "S06")], limits={"horizon": 1, "alpha": 1,
                                              "beta": 1, "gamma": 1})
        scores = [row["score"] for row in result["candidates"]]
        self.assertEqual([s["risk_effective"] for s in scores], [.2, .2])
        omitted = scores[0]["scoring_basis"]["omitted_risk_events"]["timeout"]
        self.assertTrue(any("duplicate" in reason
                            for reason in omitted["reasons"].values()))

    def test_explicit_zero_common_to_all_is_charged_as_zero(self):
        zero = {"implementation_failure": 0, "timeout": 0,
                "environment_failure": 0}
        scores = self.plan(events_payload(**zero), events_payload(**zero))
        self.assertEqual([s["risk_effective"] for s in scores], [0, 0])
        self.assertEqual([s["utility"] for s in scores], [.5, .5])
        self.assertEqual(scores[0]["scoring_basis"]["risk_events"],
                         ["implementation_failure", "timeout",
                          "environment_failure"])

    def test_mixed_old_and_new_conventions_omit_r_for_everyone(self):
        a = self.predict_r(events={"implementation_failure": .2,
                                   "timeout": .8})
        b = self.predict_r(episode="second",
                           events={"implementation_failure": .2,
                                   "timeout": .8})
        # Replay an archived pre-multi-event prediction: it declares no
        # scoring rule, so it keeps the ORIGINAL single-event meaning.
        b.trace.model_info["risk_convention"].pop("scoring_rule_version")
        self.h.strategy_predictions._save(b)
        from or_harness.world_model.planner import (
            PlanLimits, score_strategy_outcome_predictions)
        scores = score_strategy_outcome_predictions(
            [a, b], PlanLimits(alpha=1.0, beta=1.0, gamma=1.0))
        self.assertTrue(all(s.risk_effective is None for s in scores))
        self.assertIn("different or unknown R scoring conventions",
                      scores[0].scoring_basis["omitted_risk_reason"])
        self.assertNotIn("R", scores[0].scoring_basis["terms"])

    def test_legacy_prediction_keeps_the_single_event_r(self):
        a = self.predict_r(events={"implementation_failure": .2,
                                   "timeout": .8})
        b = self.predict_r(episode="second",
                           events={"implementation_failure": .3,
                                   "timeout": .1})
        for p in (a, b):
            p.trace.model_info["risk_convention"].pop(
                "scoring_rule_version")
            self.h.strategy_predictions._save(p)
        from or_harness.world_model.planner import (
            PlanLimits, score_strategy_outcome_predictions)
        scores = score_strategy_outcome_predictions(
            [a, b], PlanLimits(alpha=1.0, beta=1.0, gamma=1.0))
        # The archived convention still reads the implementation probability
        # ONLY; the timeout diagnostics never become R retroactively.
        self.assertEqual([s.risk_effective for s in scores], [.2, .3])
        self.assertTrue(all(s.scoring_basis["risk_scoring_rule"]
                            == "wm-r-technical/1" for s in scores))
        self.assertTrue(all(s.scoring_basis["risk_events"]
                            == ["implementation_failure"] for s in scores))


class TestMultiEventRCalibration(RCase):
    """Each event is scored on the ONE bound attempt, with its own coverage."""

    def test_host_candidate_timeout_is_scored_per_event(self):
        self.h.executor = SafePythonExecutor(timeout_seconds=1)
        p = self.predict_r(events={"implementation_failure": .2,
                                   "timeout": .8})
        self.body(p, text="import time\ntime.sleep(2)\n", candidate_complete=False)
        self.host_timeout(p)
        e = self.close_g()["evaluations"][0]
        events = e["risk"]["r_events_observation"]["events"]
        self.assertEqual(events["timeout"]["label"], 1)
        self.assertEqual(events["timeout"]["observation_rule_version"],
                         R_OBSERVATION_VERSION)
        self.assertIsNone(events["implementation_failure"]["label"])
        stats = self.h.calibration_summary()["technical_r"]
        self.assertEqual(
            stats["coverage_by_event"]["timeout"],
            {"n_asked": 1, "n_actual_attempts": 1, "n_known_labels": 1,
             "n_reported_probabilities": 1, "n_scorable": 1})
        self.assertAlmostEqual(
            stats["events"]["timeout"]["mean_brier"], .04)
        self.assertEqual(
            stats["coverage_by_event"]["environment_failure"]
            ["n_reported_probabilities"], 0)
        self.assertIn("not a joint event", stats["aggregation"]["note"])
        self.assertEqual(e["risk"]["observed_units"]["timeout"]["label"],
                         "occurred")

    def test_solver_time_limit_result_is_not_the_timeout_event(self):
        p = self.predict_r(events={"implementation_failure": .2,
                                   "timeout": .8})
        self.body(p, text=("import json\njson.dump({'status':'timeout',"
                           "'objective_value':0},open('result.json','w'))\n"), coverage_complete=True)
        e = self.close_g()["evaluations"][0]
        self.assertEqual(
            e["risk"]["r_events_observation"]["events"]["timeout"]["label"],
            0)
        self.assertEqual(e["risk"]["observed_units"]["timeout"]["label"],
                         "not_occurred")
        stats = self.h.calibration_summary()["technical_r"]
        self.assertEqual(stats["events"]["timeout"]["n_scorable"], 1)
        # The solver returned normally at its own limit: no R timeout.
        self.assertEqual(stats["events"]["timeout"]["not_occurred"], 1)
        self.assertEqual(stats["events"]["timeout"]["occurred"], 0)

    def test_environment_blockage_is_its_own_event_not_implementation(self):
        p = self.predict_r(events={"implementation_failure": .2,
                                   "environment_failure": .8})
        self.body(p, text="import module_that_does_not_exist_xyz\n")
        e = self.close_g()["evaluations"][0]
        events = e["risk"]["r_events_observation"]["events"]
        self.assertEqual(events["environment_failure"]["label"], 1)
        self.assertIsNone(events["implementation_failure"]["label"])
        stats = self.h.calibration_summary()["technical_r"]
        self.assertEqual(
            stats["coverage_by_event"]["environment_failure"]
            ["n_reported_probabilities"], 1)
        self.assertEqual(
            stats["coverage_by_event"]["environment_failure"]["n_scorable"],
            1)
        self.assertAlmostEqual(
            stats["events"]["environment_failure"]["mean_brier"], .04)

    def test_window_prediction_keeps_independent_execute_timeout_separate(self):
        self.h.executor = SafePythonExecutor(timeout_seconds=1)
        first = self.predict_r(scope="strategy_window",
                               events={"implementation_failure": .2,
                                       "timeout": .8},
                               episode="ep1")
        self.body(first, text="import time\ntime.sleep(2)\n", candidate_complete=False)
        second = self.predict_r(scope="strategy_window",
                                events={"implementation_failure": .2,
                                        "timeout": .8},
                                episode="ep1")
        self.body(second)
        result = self.close_g()
        by_pid = {e["prediction_id"]: e for e in result["evaluations"]}
        self.assertIsNone(
            by_pid[first.prediction_id]["risk"]["r_events_observation"]
            ["events"]["timeout"]["label"])
        self.assertEqual(by_pid[first.prediction_id]["risk"]["implementation_observation"]
            ["formal_technical_outcome"]["r_events"]["timeout"]["label"], 1)
        self.assertEqual(
            by_pid[second.prediction_id]["risk"]["r_events_observation"]
            ["events"]["timeout"]["label"], 0)
        stats = self.h.calibration_summary()["technical_r"]
        self.assertEqual(stats["coverage_by_event"]["timeout"]["n_scorable"],
                         1)

    def test_evidence_block_carries_timeout_and_environment_facts(self):
        self.h.executor = SafePythonExecutor(timeout_seconds=1)
        timed = self.predict_r(episode="timed",
                               events={"timeout": .8})
        self.body(timed, episode="timed",
                  text="import time\ntime.sleep(2)\n", candidate_complete=False)
        self.host_timeout(timed)
        self.close_g("timed")
        self.task["task_id"] = "environment-history-task"
        blocked = self.predict_r(episode="blocked",
                                 events={"environment_failure": .8})
        self.body(blocked, episode="blocked",
                  text="import module_that_does_not_exist_xyz\n")
        self.close_g("blocked")
        self.task["task_id"] = "next-history-task"
        self.predict_r(events={"implementation_failure": .2,
                               "timeout": .5,
                               "environment_failure": .5},
                       episode="next")
        evidence = self.provider.requests[-1][
            "prediction_context"]["implementation_r_evidence"]
        rates = evidence["global_event_base_rates"]
        self.assertEqual(set(rates), {"implementation_failure", "timeout",
                                      "environment_failure"})
        self.assertEqual(rates["timeout"]["occurred"], 1)
        self.assertEqual(rates["environment_failure"]["occurred"], 1)
        # Local cases describe the observed labels of the bound attempts;
        # the model's OWN prediction diagnostics stay separate, in the
        # global_prediction_performance block (never mixed into an observed
        # label).
        case_events = [case["events"] for case in evidence["cases"]]
        self.assertTrue(case_events)
        for events in case_events:
            self.assertEqual(set(events), {"implementation_failure",
                                           "timeout",
                                           "environment_failure"})
        self.assertIn("global_prediction_performance", evidence)
        self.assertIn("timeout", evidence["event_definitions"])
