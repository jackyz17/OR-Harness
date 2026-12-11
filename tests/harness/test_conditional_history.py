"""Conditional history arithmetic and delivery; synthetic facts, no models."""
import copy
import json
import math
import os
from pathlib import Path
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.world_model import conditional_history as ch
from or_harness.world_model import observation_points as points
from or_harness.world_model import request_budget as budget
from or_harness.world_model.contracts import (
    CandidateRef, FAITHFUL_G_CONVENTION, COST_SYSTEM_WINDOW_VERSION,
    RETRIES_FUTURE_VERSION, R_OBSERVATION_VERSION, R_FORMAL_OBSERVATION_VERSION,
)
from or_harness.world_model.execution_policy import configured_policy
from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model.strategy_prediction import (
    build_joint_strategy_outcome_request, build_strategy_outcome_request, system_prompt_for_request,
)
from or_harness.world_model.episode_closeout import (
    StrategyPredictionEvaluation, build_calibration_summary, build_paired_feedback,
    publish_calibration_summary, publish_paired_feedback, calibration_summary_for_context,
    paired_feedback_for_context,
)
from tests.harness.test_c_aggregation_weights import synthetic_prediction


def fact(index, *, episode=None, family="allocation", problem_class="lp", solver=None):
    costs = {"output_tokens": (index + 1) * 100., "remaining_latency_s": (index + 1) * 10.,
             "tool_calls": float(index), "retries": float(index % 2)}
    predicted = {d: a / 2 for d, a in costs.items()}
    predicted["retries"] = .5
    events = [("implementation_failure", int(index % 4 == 0), .1, R_OBSERVATION_VERSION),
              ("timeout", 0, .05, R_OBSERVATION_VERSION),
              ("environment_failure", 0, .02, R_FORMAL_OBSERVATION_VERSION)]
    return {"evaluation_id": "ev" + str(index), "prediction_id": "p" + str(index),
        "task_id": "t" + str(index), "episode_id": str(index if episode is None else episode),
        "model_identity": "fixture@1", "state": "evaluated", "available_at": 100. + index,
        "execution_policy": configured_policy(), "execution_ids": ["ex" + str(index)],
        "benefit": {**FAITHFUL_G_CONVENTION, "observed": index % 2, "predicted": .25,
                    "eligibility": "evaluable", "label_eligibility": "attributable"},
        "cost_observed_fact": {"observation_rule_version": COST_SYSTEM_WINDOW_VERSION,
            "execution_ids": ["ex" + str(index)],
            "values": costs, "conditions": {"family": family, "scope": "remaining_to_candidate_end",
                "structure": {"problem_class": problem_class}, "window_coverage": "complete",
                "solver_conditions": {"solver": solver or ("highs" if index % 2 else "ortools.glop")},
                "actual_solving_conditions": [{"solver": "actually-different-interface"}],
                "retry_observation_rule_version": RETRIES_FUTURE_VERSION},
            "dimension_observation_rule_versions": {"retries": RETRIES_FUTURE_VERSION}},
        "cost_measured": {d: {"predicted": predicted[d], "actual": a} for d, a in costs.items()},
        "risk_predicted": [{"event": name, "probability": p} for name, _, p, _ in events],
        "risk_actual": [{"event": name, "label": a, "brier": (a - p)**2,
                         "observation_rule_version": rule} for name, a, p, rule in events]}


def publication(rows=None):
    rows = rows if rows is not None else [fact(i) for i in range(20)]
    return {"feedback_version": "wm-paired-feedback/1", "published_at": 900.,
        "observation_facts": {"version": "wm-observation-facts/1", "available_at": 900., "rows": rows},
        "pairs": copy.deepcopy(rows[:12]), "model_identity": "fixture@1"}


def aggregate(rows=None):
    return ch.build_conditional_history(rows or [fact(i) for i in range(20)], as_of=1000.,
        source="synthetic_closed_window", publication_time=900., window={"kind": "last_closed_episodes", "limit": 50})


def global_profile(block):
    return next(p for p in block["profiles"] if p["condition_level"] == "global")


def evaluation_prediction(index):
    row = fact(index)
    p = synthetic_prediction(str(index), {d: v["predicted"] for d, v in row["cost_measured"].items()})
    p.candidate.task_id = row["task_id"]
    p.candidate.episode_id = row["episode_id"]
    p.candidate.solver = row["cost_observed_fact"]["conditions"]["solver_conditions"]["solver"]
    p.trace.created_at = 50.
    p.trace.model_info.update(bound_action_id="ac" + str(index),
        provider_model="fixture", provider_version="1",
        execution_policy=configured_policy(),
        cost_conditions=copy.deepcopy(row["cost_observed_fact"]["conditions"]),
        cost_observation_rule_versions={"retries": RETRIES_FUTURE_VERSION})
    p.benefit.value = .25
    # The current risk observation rule is needed by the real pair builder.
    from or_harness.world_model.contracts import RiskStatement, RiskEvent
    p.risk = RiskStatement(events=[RiskEvent(event=e["event"], probability=e["probability"]) for e in row["risk_predicted"]])
    e = StrategyPredictionEvaluation(prediction_id=p.prediction_id, task_id=row["task_id"],
        episode_id=row["episode_id"], model_identity=row["model_identity"], state="evaluated", created_at=80.,
        benefit=copy.deepcopy(row["benefit"]), cost={"observed_fact": copy.deepcopy(row["cost_observed_fact"]),
            "per_dim": copy.deepcopy(row["cost_measured"])}, risk={"scored": copy.deepcopy(row["risk_actual"]),
            "observed_units": {"environment_failure": {"unit": "execution", "unit_ids": row["execution_ids"]}}})
    return e, p


class TestDistributions(unittest.TestCase):
    def test_episode_identity_includes_task_for_existing_global_statistics_too(self):
        from or_harness.world_model.history_retrieval import global_g_statistics, global_c_statistics
        rows = [fact(i, episode="E") for i in range(20)]
        self.assertEqual(global_g_statistics(rows)["n_distinct_episodes"], 20)
        self.assertEqual(global_c_statistics(rows)["n_distinct_episodes"], 20)
        self.assertEqual(global_profile(aggregate(rows))["support"]["G"]["n_distinct_episodes"], 20)

    def test_invalid_cutoff_and_full_calibration_population_never_silently_enter_a_request(self):
        from or_harness.world_model.conditions import calibration_projection
        for invalid in (float("nan"), float("inf"), -1., True):
            with self.assertRaises(ValueError):
                ch.build_conditional_history([fact(0)], as_of=invalid, source="fixture")
        original = {"conditional_history": aggregate(), "conditional_g": []}
        frozen = copy.deepcopy(original)
        self.assertNotIn("conditional_history", calibration_projection(original))
        self.assertEqual(original, frozen)

    def test_exact_population_sharing_is_not_inferred_from_equal_means(self):
        b = aggregate()
        view = ch.select_profiles(b, profile={"family": "allocation", "problem_class": "lp"}, solver="highs")
        self.assertIn("task_state", view["same_population_as_global"])
        self.assertEqual(len(view["profiles"]), 2)
        self.assertNotIn("_population_key", json.dumps(view))
        rows = [fact(i, family="f" + str(i // 10), solver="same") for i in range(20)]
        view = ch.select_profiles(aggregate(rows), profile={"family": "f0", "problem_class": "lp"}, solver="same")
        self.assertNotIn("task_state", view["same_population_as_global"])
        self.assertTrue(any(p["condition_level"] == "family+problem_class" for p in view["profiles"]))

    def test_unknown_episode_is_distinct_from_the_legal_no_episode_value(self):
        rows = [fact(0), fact(1)]
        rows[0]["episode_id"] = None
        rows[1].pop("episode_id")
        p = global_profile(aggregate(rows))
        self.assertEqual(p["n_observations"], 1)

    def test_probability_bounds_and_unscored_risk_do_not_create_matched_predictions(self):
        row = fact(0)
        row["benefit"]["predicted"] = 2.
        row["risk_actual"][0].pop("brier")
        p = global_profile(aggregate([row]))
        self.assertEqual(p["support"]["G"]["n_matched"], 0)
        self.assertEqual(p["support"]["R.implementation_failure"]["n_observations"], 1)
        self.assertEqual(p["support"]["R.implementation_failure"]["n_matched"], 0)

    def test_exact_G_C_R_outcomes_predictions_and_residuals(self):
        p = global_profile(aggregate())
        self.assertEqual(p["outcome_distribution"]["G"], {"positive": 10, "negative": 10, "rate": .5})
        self.assertEqual(p["prediction_distribution"]["G"]["mean"], .25)
        self.assertEqual(p["residual_distribution"]["G"], {"mean_signed_error": .25, "brier": .3125})
        cost = p["outcome_distribution"]["C.output_tokens"]
        self.assertEqual(cost, {"mean": 1050., "p50": 1050., "p90": 1810.})
        self.assertEqual(p["prediction_distribution"]["C.output_tokens"]["p50"], 525.)
        residual = p["residual_distribution"]["C.output_tokens"]
        self.assertEqual(residual["mean_signed_error"], 525.)
        self.assertEqual(residual["mae"], 525.)
        self.assertAlmostEqual(residual["log_actual_over_predicted"]["p50"], math.log(2), places=6)
        self.assertEqual(p["outcome_distribution"]["R.implementation_failure"]["rate"], .25)
        self.assertEqual(p["residual_distribution"]["R.implementation_failure"], {"mean_signed_error": .15, "brier": .21})

    def test_zero_costs_and_retries_never_become_log_pairs(self):
        p = global_profile(aggregate())
        log = p["residual_distribution"]["C.tool_calls"]["log_actual_over_predicted"]
        self.assertEqual((log["n"], log["excluded_zero_pairs"], log["coverage"]), (19, 1, .95))
        retry = p["outcome_distribution"]["C.retries"]
        self.assertEqual((retry["zero_rate"], retry["with_retry_rate"], retry["nonzero"]["n"]), (.5, .5, 10))
        self.assertEqual(p["residual_distribution"]["C.retries"], {"mean_signed_error": 0., "mae": .5})

    def test_matched_population_differs_from_all_outcomes_without_pairing_unknowns(self):
        rows = [fact(i) for i in range(20)]
        for row in rows[:10]:
            row["benefit"].pop("predicted")
        p = global_profile(aggregate(rows))
        self.assertEqual(p["support"]["G"]["n_observations"], 20)
        self.assertEqual(p["support"]["G"]["n_matched"], 10)
        self.assertEqual(p["prediction_distribution"]["G"]["matched_outcome_mean"], .5)

    def test_duplicate_candidate_many_executes_and_same_episode_are_not_independent(self):
        rows = [fact(i, episode="same") for i in range(20)]
        for row in rows:
            row["task_id"] = "one-task"
            row["execution_ids"] += ["repair1", "repair2"]
        rows += copy.deepcopy(rows)
        p = global_profile(aggregate(rows))
        self.assertEqual((p["support"]["G"]["n_observations"], p["support"]["G"]["n_distinct_episodes"]), (20, 1))
        view = ch.select_profiles(aggregate(rows), profile={"family": "allocation", "problem_class": "lp"}, solver="highs")
        self.assertEqual((view["task_state_level"], view["action_level"]), ("global", "global"))

    def test_pending_future_unexecuted_unknown_and_identity_mismatch(self):
        rows = [fact(i) for i in range(6)]
        rows[0]["state"] = "pending"
        rows[1]["available_at"] = 2000.
        rows[2].pop("available_at")
        rows[3]["identity_matches"] = False
        rows[4]["executed"] = False
        rows[5]["benefit"]["label_eligibility"] = "insufficient_evidence"
        p = global_profile(aggregate(rows))
        self.assertNotIn("G", p["outcome_distribution"])
        self.assertEqual(p["support"]["C.output_tokens"]["n_observations"], 1)

    def test_known_future_execution_end_is_rejected_despite_earlier_publication(self):
        rows = [fact(i) for i in range(3)]
        rows[0]["cost_observed_fact"]["window"] = {"end": 1001.}
        rows[1]["implementation_observation"] = {"end": 1001.}
        b = aggregate(rows)
        self.assertEqual(global_profile(b)["n_observations"], 1)
        self.assertEqual(b["diagnostics"]["excluded"]["unproven_or_future_outcome_end"], 2)

    def test_provider_support_grouping_preserves_every_metric_count_and_eligibility(self):
        rows = [fact(i) for i in range(20)]
        rows[0]["cost_measured"]["output_tokens"].pop("predicted")
        block = ch.select_profiles(aggregate(rows), profile={}, solver="highs")
        original = copy.deepcopy(block)
        ch.compact_profile_support(block)
        self.assertLess(len(json.dumps(block)), len(json.dumps(original)))
        for before, after in zip(original["profiles"], block["profiles"]):
            expanded = {m: {k: v for k, v in group.items() if k != "metrics"}
                        for group in after["support"] for m in group["metrics"]}
            self.assertEqual(expanded, before["support"])
            self.assertEqual(after["outcome_distribution"], before["outcome_distribution"])
        once = copy.deepcopy(block)
        ch.compact_profile_support(block)
        self.assertEqual(block, once)

    def test_censored_and_legacy_windows_are_not_complete_current_cost(self):
        rows = [fact(0), fact(1), fact(2)]
        rows[0]["cost_observed_fact"]["conditions"]["scope"] = "remaining_to_task_end"
        rows[1]["cost_observed_fact"]["observation_rule_version"] = "wm-c-window/1"
        rows[2]["cost_observed_fact"]["values"].pop("output_tokens")
        rows[2]["cost_observed_fact"]["lower_bounds"] = {"output_tokens": {"value": 100}}
        p = global_profile(aggregate(rows))
        self.assertNotIn("C.output_tokens", p["outcome_distribution"])
        self.assertEqual(p["support"]["C.tool_calls"]["n_observations"], 1)

    def test_invalid_predictions_keep_real_facts_but_have_no_matched_forecasts(self):
        rows = [fact(0)]
        rows[0]["valid_prediction"] = False
        p = global_profile(aggregate(rows))
        self.assertEqual(p["support"]["G"]["n_matched"], 0)
        self.assertNotIn("G", p["prediction_distribution"])

    def test_task_backoff_solver_axis_and_unknown_conditions(self):
        rows = [fact(i, family="f" + str(i % 4), solver="highspy" if i < 10 else "scip") for i in range(20)]
        b = aggregate(rows)
        view = ch.select_profiles(b, profile={"family": "f0", "problem_class": "lp"}, solver="highs")
        self.assertEqual(view["task_state_level"], "problem_class")
        self.assertEqual(view["action_level"], "solver")
        self.assertTrue(any(p["conditions"] == {"solver": "highs"} for p in view["profiles"]))
        unknown = ch.select_profiles(b, profile={}, solver=None)
        self.assertEqual((unknown["task_state_level"], unknown["action_level"]), ("global", "global"))
        self.assertNotIn("actually-different-interface", json.dumps(view))
        # Rare events stay at global, independent of large conditional totals.
        for p in view["profiles"]:
            if p["condition_level"] != "global":
                self.assertNotIn("R.timeout", p["outcome_distribution"])

    def test_metric_support_is_independent_and_sparse_matched_uses_global(self):
        rows = [fact(i, family="allocation" if i < 10 else "routing") for i in range(20)]
        for row in rows[:7]:
            row["cost_measured"]["output_tokens"].pop("predicted")
        view = ch.select_profiles(aggregate(rows), profile={"family": "allocation", "problem_class": "lp"}, solver="highs")
        state = next(p for p in view["profiles"] if p["condition_level"] == "family+problem_class")
        self.assertIn("C.output_tokens", state["outcome_distribution"])
        self.assertNotIn("C.output_tokens", state["prediction_distribution"])
        self.assertEqual(state["fallback_to_global"]["C.output_tokens"], "sparse_matched_predictions")

    def test_old_log_direction_is_not_reused_and_unknown_risk_is_not_zero(self):
        row = fact(0)
        row["cost_log_ratio"] = {"output_tokens": -12345.}
        row["risk_actual"][0]["label"] = None
        row["risk_actual"][1]["observation_rule_version"] = R_FORMAL_OBSERVATION_VERSION
        p = global_profile(aggregate([row]))
        self.assertAlmostEqual(p["residual_distribution"]["C.output_tokens"]["log_actual_over_predicted"]["p50"], math.log(2), places=6)
        self.assertNotIn("R.implementation_failure", p["outcome_distribution"])
        self.assertNotIn("R.timeout", p["outcome_distribution"])
        self.assertEqual(p["outcome_distribution"]["R.environment_failure"]["negative"], 1)


class TestNormalDelivery(HarnessTestCase):
    def _store_sample(self, h, index, *, pending=False):
        from or_harness.world_model.episode_closeout import _put_evaluation
        e, p = evaluation_prediction(index % 50)
        p.prediction_id, p.candidate.task_id, p.candidate.episode_id = "rolling-p" + str(index), "rolling-t" + str(index), "E"
        e.prediction_id, e.task_id, e.episode_id, e.evaluation_id = p.prediction_id, p.candidate.task_id, "E", "rolling-ev" + str(index)
        e.state = "pending" if pending else "evaluated"
        e.cost["observed_fact"]["execution_ids"] = ["rolling-ex" + str(index)]
        e.risk["observed_units"]["environment_failure"]["unit_ids"] = ["rolling-ex" + str(index)]
        e.cost["observed_fact"]["method_actual"] = None
        h.strategy_predictions._save(p)
        _put_evaluation(h.store, e)
        h.store.put_closeout_registry(e.task_id, e.episode_id, closed_at=90. + index,
            terminal_state="completed", evaluation_ids=[e.evaluation_id], published=True)
        return e, p

    def test_settled_cross_task_feedback_updates_without_changing_frozen_inputs_or_other_copies(self):
        from or_harness.world_model.episode_closeout import republish_calibration, _put_evaluation
        h = ORHarness(Path(self.home) / "a", induction_mode="frozen")
        other = ORHarness(Path(self.home) / "b", induction_mode="frozen")
        self.addCleanup(h.close)
        self.addCleanup(other.close)
        for target in (h, other):
            target.strategy_predictions.model_identity = {"provider_model": "fixture", "provider_version": "1"}
            for i in range(20):
                self._store_sample(target, i)
            republish_calibration(target)
        task = {"task_id": "later", "family": "allocation", "text": "Keep the complete original task."}
        frozen = h.build_prediction_context(task, "E")
        original = copy.deepcopy(frozen.to_dict())
        self.assertEqual(global_profile(frozen.history_retrieval["conditional_history"])["support"]["G"]["n_observations"], 20)
        pending, prediction = self._store_sample(h, 20, pending=True)
        republish_calibration(h)
        self.assertNotIn("conditional_history", calibration_summary_for_context(h))
        self.assertEqual(global_profile(points.published_for_context(h, as_of=time.time(), model_identity="fixture@1"))["support"]["G"]["n_observations"], 20)
        pending.state = "evaluated"
        _put_evaluation(h.store, pending)
        # A stored but not yet published result is unavailable to another task.
        before_publication = h.build_prediction_context(task, "next")
        self.assertEqual(global_profile(before_publication.history_retrieval["conditional_history"])["support"]["G"]["n_observations"], 20)
        republish_calibration(h)
        updated = h.build_prediction_context(task, "after")
        self.assertEqual(global_profile(updated.history_retrieval["conditional_history"])["support"]["G"]["n_observations"], 21)
        isolated = other.build_prediction_context(task, "isolated")
        self.assertEqual(global_profile(isolated.history_retrieval["conditional_history"])["support"]["G"]["n_observations"], 20)
        self.assertEqual(frozen.to_dict(), original)
        self.assertEqual(h.bank.count(), 0)
        self.assertEqual(other.bank.count(), 0)
        self.assertEqual(h.store.conn.execute("SELECT COUNT(*) FROM strategic_entries").fetchone()[0], 0)
        # No new task-specific method/trace is smuggled through the summary.
        projected = updated.provider_view(g_candidate=CandidateRef(action_type="execute_strategy", solver="highs"))
        serialized = json.dumps(projected["conditional_history"])
        self.assertNotIn("rolling-p20", serialized)
        self.assertNotIn("rolling-t20", serialized)
        self.assertNotIn("rolling-ex20", serialized)

    def test_recent_250_window_and_cumulative_provider_size_through_one_thousand(self):
        from or_harness.world_model.episode_closeout import republish_calibration
        h = ORHarness(self.home, induction_mode="frozen")
        self.addCleanup(h.close)
        previous, sizes, observations = 0, [], []
        for total in (50, 100, 200, 400, 600, 800, 1000):
            with h.store.transaction():
                for i in range(previous, total):
                    self._store_sample(h, i)
            previous = total
            summary = republish_calibration(h)
            block = points.published_for_context(h, as_of=time.time(), model_identity="fixture@1")
            self.assertEqual(summary["n_window_episodes"], min(total, 250))
            p = global_profile(block)
            self.assertEqual(p["support"]["G"]["n_observations"], total)
            self.assertEqual(p["support"]["G"]["n_distinct_episodes"], total)
            selected = ch.select_profiles(block, profile={"family": "allocation", "problem_class": "lp"}, solver="highs")
            sizes.append(len(json.dumps(selected)))
            observations.append(copy.deepcopy(p["outcome_distribution"]))
        self.assertLess(max(sizes), min(sizes) * 1.1)
        for values in observations:
            self.assertEqual(values["G"]["rate"], .5)
            self.assertEqual(values["C.output_tokens"]["mean"], 2550.)
            self.assertEqual(values["C.output_tokens"]["p50"], 2550.)
            self.assertEqual(values["C.retries"]["zero_rate"], .5)
        before = copy.deepcopy(global_profile(block))
        republish_calibration(h)
        after = global_profile(points.published_for_context(h, as_of=time.time(), model_identity="fixture@1"))
        self.assertEqual(before, after)
        self.assertEqual(h.bank.count(), 0)

    def test_evaluation_identity_and_available_time_are_checked_before_aggregation(self):
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        e, p = evaluation_prediction(0)
        window = [{"task_id": e.task_id, "episode_id": e.episode_id, "closed_at": 90.}]
        for change in ("identity", "model_identity", "future_evaluation", "future_prediction", "future_close", "missing_close"):
            evaluation, prediction, w = copy.deepcopy(e), copy.deepcopy(p), copy.deepcopy(window)
            if change == "identity": evaluation.prediction_id = "other-candidate"
            elif change == "model_identity": evaluation.model_identity = "other-predictor"
            elif change == "future_evaluation": evaluation.created_at = 1100.
            elif change == "future_prediction": prediction.trace.created_at = 1100.
            elif change == "future_close": w[0]["closed_at"] = 1100.
            else: w = []
            result = ch.from_evaluations(h, [(evaluation, prediction)], window=w, as_of=1000.)
            self.assertEqual(result["profiles"], [], change)

    def test_context_cutoff_refuses_future_or_unproven_summaries(self):
        b = aggregate()
        self.assertEqual(ch.select_profiles(b, profile={}, solver="highs", as_of=800.)["profiles"], [])
        b.pop("published_at")
        self.assertEqual(ch.select_profiles(b, profile={}, solver="highs", as_of=2000.)["profiles"], [])

    def test_summary_budget_does_not_displace_a_feasible_full_knowledge_rule(self):
        r = {"candidate": {"method": {"steps": ["work"]}}, "prediction_context": {
            "joint_problem": {"text": "complete original problem"},
            "conditional_history": ch.select_profiles(aggregate(), profile={"family": "allocation", "problem_class": "lp"}, solver="highs"),
            "retrieval_evidence": {"hits": [{"identity": "strategic_knowledge:rule", "content": {"body": "complete rule " * 50}}]}}}
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": "1000"}):
            result = budget.enforce_full_request_budget(r, "")
        self.assertTrue(result["sendable"])
        self.assertEqual(result["material_delivery"]["shared:strategic_knowledge"]["complete_semantic_delivered_count"], 1)
        self.assertEqual(result["material_delivery"]["shared:conditional_history"]["delivered_count"], 0)
        self.assertEqual(result["material_delivery"]["shared:conditional_history"]["state"], "budget_trimmed")

    def test_trimming_the_summary_keeps_existing_G_statistics_and_C_anchor_currency(self):
        v = {"conditional_history": ch.select_profiles(aggregate(), profile={}, solver=None),
             "g_candidate_evidence": {"global_history": {"n_scored": 20, "n_observed": 20,
                 "observed_mean": .5, "predicted_mean": .25, "brier": .3125, "auc": .7}},
             "cost_evidence": {"global_cost": {"dimensions": {"output_tokens": {"n": 20, "p50": 1050., "p90": 1810.}}}}}
        original = copy.deepcopy(v)
        request = {"prediction_context": v}
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": "1000"}):
            result = budget.enforce_full_request_budget(request, "")
        self.assertTrue(result["sendable"])
        self.assertNotIn("conditional_history", v)
        self.assertEqual(v["g_candidate_evidence"]["global_history"], original["g_candidate_evidence"]["global_history"])
        self.assertEqual(v["cost_evidence"]["global_cost"], original["cost_evidence"]["global_cost"])

    def test_normalization_uses_one_indexed_read_of_original_decisions_and_never_changes_U(self):
        from or_harness.world_model.planner import PlanLimits, score_strategy_outcome_predictions
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        samples = [evaluation_prediction(i) for i in range(20)]
        window = [{"task_id": e.task_id, "episode_id": e.episode_id, "closed_at": 90.} for e, _ in samples]
        originals, expected = [], []
        with h.store.transaction() as conn:
            for i, (e, p) in enumerate(samples):
                scale = 100. if i % 2 else 200.
                limits = PlanLimits(cost_weights={"output_tokens": 1}, cost_scales={"output_tokens": scale})
                score = score_strategy_outcome_predictions([p], limits)[0].to_dict()
                p.trace.model_info["decision_action_id"] = "decision" + str(i)
                action = {"action_id": "decision" + str(i), "task_id": e.task_id, "episode_id": e.episode_id,
                    "action_type": "select_strategy", "source": "executed", "status": "completed", "ended_at": 70.,
                    "outcome": {"candidates": [{"prediction_id": p.prediction_id, "candidate_ref": p.candidate.to_dict(), "score": score}]}}
                conn.execute("INSERT INTO action_records(action_id,action_type,task_id,episode_id,source,status,started_at,ended_at,payload) VALUES (?,?,?,?,?,?,?,?,?)",
                    (action["action_id"], "select_strategy", e.task_id, e.episode_id, "executed", "completed", 50., 70., h.store.dumps(action)))
                originals.append((e.to_dict(), p.to_dict(), score))
                a = (i + 1) * 100.
                expected.append(a / (a + scale) - (a / 2) / (a / 2 + scale))
        queries = []
        h.store.conn.set_trace_callback(queries.append)
        result = ch.from_evaluations(h, samples, window=window, as_of=1000.)
        h.store.conn.set_trace_callback(None)
        metric = global_profile(result)
        self.assertEqual(sum("SELECT payload FROM action_records" in q for q in queries), 1)
        self.assertEqual(metric["support"]["C.normalized"]["n_matched"], 20)
        self.assertEqual(metric["support"]["C.normalized"]["n_frozen_scale_weight_sets"], 2)
        self.assertAlmostEqual(metric["residual_distribution"]["C.normalized"]["mean_signed_error"], sum(expected) / 20, places=6)
        for i, (e, p) in enumerate(samples):
            score = score_strategy_outcome_predictions([p], PlanLimits(cost_weights={"output_tokens": 1}, cost_scales={"output_tokens": 100. if i % 2 else 200.}))[0].to_dict()
            self.assertEqual((e.to_dict(), p.to_dict(), score), originals[i])

    def test_single_two_three_candidates_actual_body_shares_profiles_without_mutation(self):
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        ctx = h.build_prediction_context({"task_id": "new", "family": "allocation", "text": "Complete original task."}, "E")
        ctx.joint.profile.update(family="allocation", problem_class="lp")
        ctx.history_retrieval["conditional_history"] = aggregate()
        original = copy.deepcopy(ctx.to_dict())
        for mode in ("json_object", "json_schema"):
            for n in (1, 2, 3):
                with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": mode}):
                    provider = HttpChatProvider("http://unused", "fixture", "", max_output_tokens=12288)
                candidates = [CandidateRef(action_type="execute_strategy", solver=("highs" if i % 2 else "ortools.glop"), method={"name": str(i), "steps": ["model", "verify"]}) for i in range(n)]
                request = (build_strategy_outcome_request(ctx, candidates[0], provider=provider) if n == 1
                    else build_joint_strategy_outcome_request(ctx, candidates, provider=provider))
                body = provider.budget_payload(budget.strip_request_diagnostics(request), system_prompt_for_request(request))
                wire = json.loads(body["messages"][1]["content"])
                resolved = budget.resolve_joint_material(wire, wire.get("shared_history") or {})
                views = budget._material_contexts(resolved)
                for _, view in views:
                    if "conditional_history" in view:
                        self.assertTrue(view["conditional_history"]["profiles"])
                self.assertNotIn("request_size", wire)
                self.assertNotIn("diagnostics", json.dumps(wire.get("prediction_context", {}).get("conditional_history") or {}))
                self.assertTrue(request["request_size"]["sendable"])
                self.assertEqual(ctx.to_dict(), original)
                from or_harness.world_model.strategy_prediction import _cost_basis_reference_diagnostics
                global_id = global_profile(aggregate())["profile_id"]
                self.assertEqual(_cost_basis_reference_diagnostics({"output_tokens": "Use [ref:" + global_id + "]."}, wire,
                    "candidate_0" if n > 1 else None), [])
                if n > 1:
                    shared = [e for e in wire["shared_history"].values() if e["signal"] == "conditional_history"]
                    self.assertEqual(sum(e["value"]["condition_level"] == "global" for e in shared), 1)

    def test_history_reads_published_summary_without_aggregating_or_reading_a_bank(self):
        from or_harness.world_model.history_retrieval import build_history_retrieval
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        h.strategy_predictions.model_identity = {"provider_model": "fixture", "provider_version": "1"}
        samples = [evaluation_prediction(i) for i in range(20)]
        with h.store.transaction():
            points.update_from_publication(h, samples,
                window=[{"task_id": e.task_id, "episode_id": e.episode_id, "closed_at": 90.} for e, _ in samples])
        b = points.published_for_context(h, as_of=time.time(), model_identity="fixture@1")
        with patch.object(ch, "build_conditional_history", side_effect=AssertionError("must use published summary")):
            history = build_history_retrieval(h, task={"task_id": "t"}, profile={}, cutoff=time.time(),
                paired_feedback=publication())
        self.assertEqual(history["conditional_history"]["profiles"], b["profiles"])

    def test_recent_legacy_publication_is_not_a_silent_cumulative_fallback(self):
        from or_harness.world_model.history_retrieval import build_history_retrieval
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        h.strategy_predictions.model_identity = {"provider_model": "fixture", "provider_version": "1"}
        block = publication()
        block["pairs"] = block["pairs"][:1]
        history = build_history_retrieval(h, task={"task_id": "t"}, profile={}, cutoff=1000., paired_feedback=block)
        self.assertEqual(history["conditional_history"]["profiles"], [])
        self.assertIn("not_initialized", history["conditional_history"]["diagnostics"]["unavailable"])
        block["published_at"] = 1100.
        future = build_history_retrieval(h, task={"task_id": "t"}, profile={}, cutoff=1000., paired_feedback=block)
        self.assertEqual(future["conditional_history"]["profiles"], [])

    def test_publication_cache_model_filter_and_frozen_normalized_C(self):
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        samples = [evaluation_prediction(i) for i in range(20)]
        window = [{"task_id": e.task_id, "episode_id": e.episode_id, "closed_at": 90.} for e, _ in samples]
        original = [(e.to_dict(), p.to_dict()) for e, p in samples]
        result = ch.from_evaluations(h, samples, window=window, as_of=1000.)
        self.assertEqual(global_profile(result)["support"]["G"]["n_observations"], 20)
        with patch("or_harness.world_model.episode_closeout._paired_feedback_row", side_effect=AssertionError("statistics must not rebuild full prose")):
            again = ch.from_evaluations(h, samples, window=window, as_of=1000.)
        self.assertEqual(again, result)
        self.assertEqual([(e.to_dict(), p.to_dict()) for e, p in samples], original)
        self.assertEqual(ch.for_model(result, "other")['profiles'], [])
        row = fact(0)
        e, p = samples[0]
        row["prediction_id"] = p.prediction_id
        row["task_id"], row["episode_id"] = p.candidate.task_id, p.candidate.episode_id
        basis = {"cost_dimensions": ["output_tokens"], "cost_scales": {"output_tokens": 100.},
                 "cost_weights": {"output_tokens": 1.}, "cost_normalization": "predicted / (predicted + scale)"}
        score = {"score": {"scoring_basis": basis, "cost_normalized": round(50 / 150, 6)},
                 "candidate": p.candidate.to_dict(), "task_id": e.task_id, "episode_id": e.episode_id}
        normalized = ch._normalized(row, p, score)
        self.assertEqual(normalized["actual"], .5)
        self.assertAlmostEqual(normalized["predicted"], 1 / 3)
        score["score"]["scoring_basis"]["cost_scales"]["output_tokens"] = 200.
        self.assertIsNone(ch._normalized(row, p, score))
