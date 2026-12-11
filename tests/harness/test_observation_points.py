"""Durable numeric history: deterministic fixtures, no external services."""
import copy
import hashlib
import io
import json
import os
import sqlite3
import time
import unittest
import multiprocessing
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.world_model import episode_closeout as ec, observation_points as op
from or_harness.world_model import conditional_history as ch, request_budget as budget
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model.strategy_prediction import build_joint_strategy_outcome_request, system_prompt_for_request
from tests.harness.test_conditional_history import evaluation_prediction, fact


def seed(h, index, *, family="A", model="fixture@1", pending=False):
    e, p = evaluation_prediction(index % 50)
    p.prediction_id = "long-p-" + str(index)
    p.candidate.task_id, p.candidate.episode_id = "long-t-" + str(index), "E"
    e.prediction_id, e.evaluation_id = p.prediction_id, "long-e-" + str(index)
    e.task_id, e.episode_id, e.model_identity = p.candidate.task_id, "E", model
    p.trace.model_info.update(provider_model=model.split("@")[0], provider_version=model.split("@")[1] if "@" in model else None)
    p.trace.model_info["cost_conditions"]["family"] = family
    p.trace.model_info["cost_conditions"]["structure"]["problem_class"] = "lp"
    e.cost["observed_fact"]["conditions"]["family"] = family
    e.cost["observed_fact"]["conditions"]["structure"]["problem_class"] = "lp"
    e.cost["observed_fact"]["method_actual"] = None
    e.cost["observed_fact"]["execution_ids"] = ["long-ex-" + str(index)]
    e.risk["observed_units"]["environment_failure"]["unit_ids"] = ["long-ex-" + str(index)]
    e.state = "pending" if pending else "evaluated"
    h.strategy_predictions._save(p)
    ec._put_evaluation(h.store, e)
    h.store.put_closeout_registry(e.task_id, "E", closed_at=90. + index, terminal_state="completed",
        evaluation_ids=[e.evaluation_id], published=True)
    return e, p


def current(h, model="fixture@1"):
    return op.published_for_context(h, as_of=time.time(), model_identity=model)


def global_(block):
    return next(p for p in block["profiles"] if p["condition_level"] == "global")


def legacy_archive(h, episodes):
    """Write the existing archive format without invoking new retention hooks."""
    rows = [row for ep in episodes for row in ec._episode_detail_payloads(h, ep["task_id"], ep["episode_id"])]
    for row in rows:
        row["archived_at"] = time.time()
    ec._append_archive_records(h, rows, ec.CalibrationPolicy())
    h.store.delete_evaluation_many([r["evaluation_id"] for r in rows if r["record_type"] == "evaluation"])
    h.store.delete_contract_predictions([r["prediction_id"] for r in rows if r["record_type"] == "contract_prediction"])
    for r in episodes:
        h.store.mark_closeout_archived(r["task_id"], r["episode_id"])
    return rows


def _parallel_publish(home, index, ready, start, output, written=None, resume=None):
    """Fork worker; synchronization is outside the write lock."""
    h = None
    try:
        h = ORHarness(home)
        ready.set()
        if not start.wait(15):
            raise RuntimeError("start barrier timed out")
        seed(h, index)
        if written is None:
            ec.republish_calibration(h)
        else:
            original = op._publish
            def paused(*a, **kw):
                written.set()
                if not resume.wait(15):
                    raise RuntimeError("publication barrier timed out")
                return original(*a, **kw)
            with patch.object(op, "_publish", paused):
                ec.republish_calibration(h)
        output.send(None)
    except BaseException as exc:
        output.send(type(exc).__name__ + ": " + str(exc))
    finally:
        if h:
            h.close()
        output.close()


class DurableCase(HarnessTestCase):
    def setUp(self):
        super().setUp()
        self.env = patch.dict(os.environ, {"OR_EMBEDDING_BACKEND": "none"})
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop("OR_CALIBRATION_WINDOW", None)
        self.h = ORHarness(self.home, induction_mode="frozen")
        self.addCleanup(self.h.close)

    def test_default_250_and_environment_override_are_distinct_from_published_window(self):
        self.assertEqual(ec.DEFAULT_CALIBRATION_WINDOW, 250)
        self.assertEqual(ec.CalibrationPolicy.from_env().window, 250)
        seed(self.h, 0)
        with patch.dict(os.environ, {"OR_CALIBRATION_WINDOW": "50"}):
            ec.republish_calibration(self.h)
            self.assertEqual(op.status(self.h)["calibration_window"]["effective"], 50)
        cfg = op.status(self.h)["calibration_window"]
        self.assertEqual((cfg["framework_default"], cfg["effective"], cfg["published"]), (250, 250, 50))

    def test_300_cumulative_250_recent_and_earlier_family_survives(self):
        for start in range(0, 300, 50):
            with self.h.store.transaction():
                for i in range(start, start + 50):
                    seed(self.h, i, family="A" if i < 50 else "B")
            recent = ec.republish_calibration(self.h)
        self.assertEqual(recent["n_window_episodes"], 250)
        b = current(self.h)
        self.assertEqual(b["temporal_scope"], "cumulative_eligible_history")
        self.assertEqual(global_(b)["support"]["G"]["n_observations"], 300)
        old = ch.select_profiles(b, profile={"family": "A", "problem_class": "lp"}, solver="highs")
        state = next(p for p in old["profiles"] if p["condition_level"] == "family+problem_class")
        self.assertEqual(state["n_distinct_episodes"], 50)
        self.assertNotIn("conditional_history", self.h.calibration_summary())

    def test_long_history_still_publishes_when_recent_window_is_zero(self):
        e, _ = seed(self.h, 0)
        with self.h.store.transaction() as c:
            c.execute("UPDATE episode_closeouts SET published=0")
        recent = ec.republish_calibration(self.h, policy=ec.CalibrationPolicy(window=0))
        self.assertEqual(recent["n_window_episodes"], 0)
        self.assertEqual(global_(current(self.h))["n_observations"], 1)
        self.assertTrue(self.h.store.get_closeout_registry(e.task_id, "E")["published"])

    def test_all_new_unpublished_closures_survive_a_batch_larger_than_recent_window(self):
        with self.h.store.transaction() as c:
            for i in range(300):
                seed(self.h, i)
            c.execute("UPDATE episode_closeouts SET published=0")
        recent = ec.republish_calibration(self.h)
        self.assertEqual(recent["n_window_episodes"], 250)
        self.assertEqual(global_(current(self.h))["n_observations"], 300)
        self.assertEqual(self.h.store.closeout_registry(published=False), [])

    def test_backfill_restores_only_latest_250_and_is_idempotent(self):
        with self.h.store.transaction():
            for i in range(300):
                seed(self.h, i, family="A" if i < 50 else "B")
        rows = legacy_archive(self.h, self.h.store.closeout_registry()[10:])
        # Same online/archive identity and an identical archive replay count once.
        one = next(r for r in rows if r["record_type"] == "evaluation")
        self.h.store.conn.execute("INSERT INTO meta(key,value) VALUES (?,?)", ("strategy_evaluation|" + one["evaluation_id"], one["payload"]))
        self.h.store.conn.commit()
        ec._append_archive_records(self.h, [one], ec.CalibrationPolicy())
        report = op.backfill(self.h)
        self.assertEqual(report["source_counts"]["unique_evaluations"], 300)
        self.assertEqual(report["n_eligible_points"], 300)
        self.assertEqual(op.status(self.h)["n_points"], 300)
        self.assertEqual(self.h.store.conn.execute("SELECT COUNT(*) FROM contract_predictions").fetchone()[0], 250)
        self.assertEqual(ec.published_calibration_summary(self.h)["n_window_episodes"], 250)
        self.assertEqual(global_(current(self.h))["n_observations"], 300)
        before = self.h.store.conn.execute("SELECT prediction_id,revision,fingerprint FROM wm_observation_points ORDER BY prediction_id").fetchall()
        repeat = op.backfill(self.h)
        self.assertEqual(repeat["changed_points"], 0)
        after = self.h.store.conn.execute("SELECT prediction_id,revision,fingerprint FROM wm_observation_points ORDER BY prediction_id").fetchall()
        self.assertEqual([tuple(r) for r in before], [tuple(r) for r in after])

    def test_missing_and_unknown_time_are_reported_without_invented_forecasts(self):
        e, p = seed(self.h, 0)
        missing, other = seed(self.h, 1)
        raw = p.to_dict()
        raw["trace"].pop("created_at")
        self.h.store.put_contract_prediction(p.prediction_id, p.candidate.task_id, "E", self.h.store.dumps(raw), 50.)
        self.h.store.delete_evaluation_many([missing.evaluation_id])
        report = op.backfill(self.h)
        self.assertEqual(report["missing"]["registry_evaluation_payload_missing"], 1)
        self.assertEqual(report["partially_recovered"]["unproven_prediction_time_outcome_only"], 1)
        self.assertEqual(op.status(self.h)["coverage"]["state"], "partial")
        g = global_(current(self.h))
        self.assertEqual((g["support"]["G"]["n_observations"], g["support"]["G"]["n_matched"]), (1, 0))

    def test_backfill_deduplicates_candidate_evaluation_revisions(self):
        e, _ = seed(self.h, 0)
        revised = copy.deepcopy(e)
        revised.evaluation_id, revised.created_at = "revised-e", e.created_at + 1
        revised.benefit["observed"] = 0
        ec._put_evaluation(self.h.store, revised)
        self.h.store.put_closeout_registry(e.task_id, "E", closed_at=100., terminal_state="completed",
            evaluation_ids=[e.evaluation_id, revised.evaluation_id], published=True)
        report = op.backfill(self.h, restore_recent=False)
        self.assertEqual(report["source_counts"]["unique_evaluations"], 2)
        self.assertEqual(report["n_eligible_points"], 1)
        self.assertEqual(report["metric_counts"]["G"], 1)
        self.assertEqual(op.status(self.h)["n_points"], 1)
        self.assertEqual(global_(current(self.h))["outcome_distribution"]["G"]["rate"], 0)
        revised.created_at = e.created_at
        ec._put_evaluation(self.h.store, revised)
        ambiguous = op.backfill(self.h, dry_run=True, restore_recent=False)
        self.assertEqual(ambiguous["rejected"]["ambiguous_candidate_revision"], 1)
        self.assertEqual(ambiguous["n_eligible_points"], 0)

    def test_future_closeout_is_not_published_or_used_to_restore_recent_window(self):
        e, _ = seed(self.h, 0)
        self.h.store.put_closeout_registry(e.task_id, "E", closed_at=time.time() + 1000,
            terminal_state="completed", evaluation_ids=[e.evaluation_id], published=False)
        recent = ec.republish_calibration(self.h)
        self.assertEqual(recent["n_window_episodes"], 0)
        self.assertEqual(op.status(self.h)["n_points"], 0)
        self.assertFalse(self.h.store.get_closeout_registry(e.task_id, "E")["published"])
        preview = op.backfill(self.h, dry_run=True)
        self.assertEqual(preview["recent_recovery"]["n_closed_episodes"], 0)
        self.assertEqual(preview["n_eligible_points"], 0)

    def test_other_models_contribute_compatible_outcomes_but_not_forecast_errors(self):
        for i in range(20):
            seed(self.h, i, model="fixture@1" if i < 10 else "other@2")
        op.backfill(self.h)
        own = global_(current(self.h))
        self.assertEqual((own["support"]["G"]["n_observations"], own["support"]["G"]["n_matched"]), (20, 10))
        new = current(self.h, "brand-new@3")
        self.assertEqual(global_(new)["support"]["G"]["n_observations"], 20)
        self.assertEqual(global_(new)["prediction_distribution"], {})
        self.assertEqual(new["prediction_history_status"], "no_matched_history_for_this_model")

    def test_one_candidate_many_execution_ids_is_still_one_point(self):
        e, p = seed(self.h, 0)
        e.cost["observed_fact"]["execution_ids"] += ["repair-1", "repair-2"]
        ec._put_evaluation(self.h.store, e)
        ec.republish_calibration(self.h)
        self.assertEqual(op.status(self.h)["n_points"], 1)
        self.assertEqual(global_(current(self.h))["support"]["C.output_tokens"]["n_observations"], 1)

    def test_report_distinguishes_stored_eligible_points_from_current_policy_population(self):
        seed(self.h, 0)
        _, p = seed(self.h, 1)
        p.trace.model_info["execution_policy"]["max_execution_retries"] = 0
        p.trace.model_info["execution_policy"]["max_formal_executions"] = 1
        self.h.strategy_predictions._save(p)
        report = op.backfill(self.h)
        self.assertEqual((report["n_eligible_points"], report["n_current_policy_points"], report["n_execution_policy_incompatible"]), (2, 1, 1))
        self.assertEqual(report["metric_counts"]["G"], 1)
        self.assertEqual((op.status(self.h)["n_active_points"], op.status(self.h)["n_published_points"]), (2, 1))

    def test_points_contain_numeric_qualification_and_no_case_prose(self):
        e, p = seed(self.h, 0)
        secret = "THIS_PROSE_MUST_NOT_BE_PERSISTED" * 100
        p.candidate.method = {"name": "example", "steps": [secret]}
        p.trace.model_info["cost_conditions"]["notes"] = secret
        self.h.strategy_predictions._save(p)
        e.benefit["attribution"] = {"assessment": secret}
        e.cost["observed_fact"]["method_actual"] = {"steps": [secret]}
        ec._put_evaluation(self.h.store, e)
        ec.republish_calibration(self.h)
        text = self.h.store.conn.execute("SELECT payload FROM wm_observation_points").fetchone()[0]
        self.assertNotIn(secret[:50], text)
        point = json.loads(text)
        self.assertEqual(point["benefit"]["observed"], 0)
        self.assertEqual(point["cost_observed_fact"]["conditions"]["scope"], "remaining_to_candidate_end")
        self.assertIn("evaluation_rule_version", point)
        self.assertIn("candidate_digest", point)

    def test_summary_and_points_rollback_together_and_republish_recovers(self):
        seed(self.h, 0)
        ec.republish_calibration(self.h)
        state = op._meta(self.h.store)
        seed(self.h, 1)
        with patch.object(op, "_publish", side_effect=RuntimeError("injected interruption")):
            with self.assertRaisesRegex(RuntimeError, "injected interruption"):
                ec.republish_calibration(self.h)
        self.assertEqual(op.status(self.h)["n_points"], 1)
        self.assertEqual(op._meta(self.h.store), state)
        ec.republish_calibration(self.h)
        self.assertEqual(op.status(self.h)["n_points"], 2)

    def test_unchanged_publication_and_restart_do_not_recompute_long_history(self):
        for i in range(20):
            seed(self.h, i)
        ec.republish_calibration(self.h)
        revision = op.status(self.h)["point_revision"]
        with patch.object(ch, "build_conditional_history", side_effect=AssertionError("unchanged facts must reuse summary")):
            ec.republish_calibration(self.h)
        self.h.close()
        reopened = ORHarness(self.home)
        self.addCleanup(reopened.close)
        with patch.object(op, "_archive_catalogue", side_effect=AssertionError("no scan")), patch.object(ch, "build_conditional_history", side_effect=AssertionError("no aggregate")):
            self.assertEqual(global_(current(reopened))["n_observations"], 20)
        self.assertEqual(op.status(reopened)["point_revision"], revision)

    def test_normal_retention_preserves_points_and_archive_source_locations(self):
        for i in range(12):
            seed(self.h, i)
        ec.republish_calibration(self.h)
        result = ec.archive_calibration_detail(self.h, policy=ec.CalibrationPolicy(window=2, late_check_grace_days=0))
        self.assertGreater(result["removed"]["evaluations"], 0)
        self.assertEqual(op.status(self.h)["n_points"], 12)
        self.assertEqual(global_(current(self.h))["n_observations"], 12)
        old = self.h.store.conn.execute("SELECT payload,source_refs FROM wm_observation_points WHERE prediction_id='long-p-0'").fetchone()
        refs = json.loads(old["source_refs"])
        raw = op._read_location(self.h, refs["evaluation"], "evaluation", "long-e-0")
        self.assertEqual(raw["evaluation_id"], "long-e-0")

    def test_explicit_backfill_and_incremental_publication_agree(self):
        other = ORHarness(Path(self.home) / "other")
        self.addCleanup(other.close)
        for h in (self.h, other):
            with h.store.transaction():
                for i in range(40):
                    seed(h, i, family="A" if i < 20 else "B")
                    if h is self.h and i % 10 == 9:
                        ec.republish_calibration(h)
        op.backfill(other)
        self.assertEqual(current(self.h)["profiles"], current(other)["profiles"])

    def test_uninitialized_never_substitutes_recent_pairs(self):
        from or_harness.world_model.history_retrieval import build_history_retrieval
        from tests.harness.test_conditional_history import publication
        history = build_history_retrieval(self.h, task={"task_id": "test"}, profile={}, paired_feedback=publication(), cutoff=time.time())
        self.assertEqual(history["conditional_history"]["profiles"], [])
        self.assertIn("not_initialized", history["conditional_history"]["diagnostics"]["unavailable"])

    def test_final_three_candidate_native_schema_body_reads_summary_only(self):
        from or_harness.world_model.history_retrieval import build_history_retrieval
        for i in range(20):
            seed(self.h, i)
        ec.republish_calibration(self.h)
        self.h.strategy_predictions.model_identity = {"provider_model": "fixture", "provider_version": "1"}
        queries = []
        self.h.store.conn.set_trace_callback(queries.append)
        with patch.object(op, "_archive_catalogue", side_effect=AssertionError("no scan")), patch.object(ch, "build_conditional_history", side_effect=AssertionError("no aggregate")):
            ctx = self.h.build_prediction_context({"task_id": "next", "family": "A", "text": "Original complete task."}, "E")
            ctx.joint.profile.update(family="A", problem_class="lp")
            with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "json_schema"}):
                provider = HttpChatProvider("http://offline.invalid", "fixture", "", max_output_tokens=12288)
            request = build_joint_strategy_outcome_request(ctx, [CandidateRef(action_type="execute_strategy", solver=s,
                method={"name": s, "steps": ["model", "verify"]}) for s in ("highs", "ortools.glop", "unknown")], provider=provider)
            body = provider.budget_payload(budget.strip_request_diagnostics(request), system_prompt_for_request(request))
        self.h.store.conn.set_trace_callback(None)
        self.assertFalse(any("FROM wm_observation_points" in q for q in queries))
        self.assertFalse(any("FROM meta WHERE key LIKE 'strategy_evaluation|%'" in q for q in queries))
        self.assertEqual(body["response_format"]["type"], "json_schema")
        wire = json.loads(body["messages"][1]["content"])
        resolved = budget.resolve_joint_material(wire, wire.get("shared_history") or {})
        blocks = [v["conditional_history"] for _, v in budget._material_contexts(resolved) if "conditional_history" in v]
        self.assertTrue(blocks)
        self.assertTrue(all(b["temporal_scope"] == "cumulative_eligible_history" for b in blocks))
        self.assertLessEqual(request["request_size"]["tokens"], 105000)

    def test_trimmed_profile_axes_match_what_is_actually_delivered(self):
        b = ch.build_conditional_history([fact(i, family="A" if i < 10 else "B") for i in range(20)],
            as_of=1000., source="fixture", publication_time=900.)
        selected = ch.select_profiles(b, profile={"family": "A", "problem_class": "lp"}, solver="highs")
        request = {"prediction_context": {"conditional_history": selected}}
        # Remove condition profiles exactly as the normal tail trimmer does.
        while len(selected["profiles"]) > 1:
            selected["profiles"].pop()
        budget._refresh_material(request)
        for axis in ("task_state", "candidate_action"):
            self.assertEqual(selected["profile_axes"][axis], selected["profiles"][0]["profile_id"])
        self.assertEqual(selected["task_state_level"], "global")
        self.assertEqual(selected["matched_conditions"]["task_state"], {})

    def test_preview_of_pre_11_database_does_not_add_schema_or_write_facts(self):
        seed(self.h, 0)
        self.h.close()
        self.store.close()
        db = Path(self.home) / "or_harness.db"
        with sqlite3.connect(db) as c:
            c.execute("DROP TABLE wm_observation_points")
        before = hashlib.sha256(db.read_bytes()).hexdigest()
        report = op.readonly_admin(self.home, preview=True)
        self.assertEqual(report["n_eligible_points"], 1)
        self.assertEqual(before, hashlib.sha256(db.read_bytes()).hexdigest())
        with sqlite3.connect(db) as c:
            self.assertIsNone(c.execute("SELECT name FROM sqlite_master WHERE name='wm_observation_points'").fetchone())

    def test_future_and_pending_feedback_do_not_enter_either_published_population(self):
        pending, _ = seed(self.h, 0, pending=True)
        future, _ = seed(self.h, 1)
        future.created_at = time.time() + 3600
        ec._put_evaluation(self.h.store, future)
        report = op.backfill(self.h)
        self.assertEqual(report["n_eligible_points"], 0)
        self.assertEqual(report["rejected"]["future_evaluation_or_closeout"], 1)
        self.assertEqual(op.status(self.h)["n_active_points"], 0)
        self.assertEqual(ec.published_calibration_summary(self.h)["n_evaluated"], 0)

    def test_censored_dimension_is_retained_as_incomplete_but_not_a_distribution_value(self):
        e, _ = seed(self.h, 0)
        e.cost["observed_fact"]["values"].pop("output_tokens")
        e.cost["per_dim"].pop("output_tokens")
        e.cost["observed_fact"]["lower_bounds"] = {"output_tokens": {"value": 500, "reason": "unobserved end"}}
        ec._put_evaluation(self.h.store, e)
        ec.republish_calibration(self.h)
        p = global_(current(self.h))
        self.assertNotIn("C.output_tokens", p["outcome_distribution"])
        point = self.h.store.loads(self.h.store.conn.execute("SELECT payload FROM wm_observation_points").fetchone()[0])
        self.assertEqual(point["cost_observed_fact"]["lower_bounds"]["output_tokens"]["value"], 500)

    def test_frozen_scale_weights_persist_without_changing_decision_score(self):
        from or_harness.world_model.planner import PlanLimits, score_strategy_outcome_predictions
        e, p = seed(self.h, 1)
        limits = PlanLimits(cost_scales={"output_tokens": 100}, cost_weights={"output_tokens": 1})
        score = score_strategy_outcome_predictions([p], limits)[0].to_dict()
        p.trace.model_info["decision_action_id"] = "original-decision"
        self.h.strategy_predictions._save(p)
        action = {"action_id": "original-decision", "task_id": e.task_id, "episode_id": e.episode_id,
            "action_type": "select_strategy", "source": "executed", "status": "completed", "ended_at": 70.,
            "outcome": {"candidates": [{"prediction_id": p.prediction_id, "candidate_ref": p.candidate.to_dict(), "score": score}]}}
        with self.h.store.transaction() as c:
            c.execute("INSERT INTO action_records(action_id,action_type,task_id,episode_id,source,status,started_at,ended_at,payload) VALUES (?,?,?,?,?,?,?,?,?)",
                (action["action_id"], "select_strategy", e.task_id, e.episode_id, "executed", "completed", 50., 70., self.h.store.dumps(action)))
        ec.republish_calibration(self.h)
        point = self.h.store.loads(self.h.store.conn.execute("SELECT payload FROM wm_observation_points").fetchone()[0])
        self.assertEqual(point["normalized_c"]["frozen_basis"]["scales"], {"output_tokens": 100})
        self.assertEqual(point["normalized_c"]["frozen_basis"]["weights"], {"output_tokens": 1.})
        self.assertEqual(score_strategy_outcome_predictions([p], limits)[0].to_dict(), score)

    def test_initial_copy_and_its_future_updates_are_isolated_without_memory_index_writes(self):
        for i in range(20):
            seed(self.h, i)
        op.backfill(self.h)
        homes = [Path(self.home) / name for name in ("copy-a", "copy-b")]
        copies = []
        for home in homes:
            home.mkdir()
            c = sqlite3.connect(home / "or_harness.db")
            self.h.store.conn.backup(c)
            c.close()
            h = ORHarness(home, induction_mode="frozen")
            self.addCleanup(h.close)
            copies.append(h)
        before = copy.deepcopy(current(copies[1]))
        e, _ = seed(copies[0], 20, pending=True)
        ec.republish_calibration(copies[0])
        self.assertEqual(global_(current(copies[0]))["n_observations"], 20)
        e.state = "evaluated"
        ec._put_evaluation(copies[0].store, e)
        ec.republish_calibration(copies[0])
        self.assertEqual(global_(current(copies[0]))["n_observations"], 21)
        self.assertEqual(current(copies[1]), before)
        self.assertEqual(global_(current(self.h))["n_observations"], 20)
        for h in [self.h, *copies]:
            self.assertEqual(h.bank.count(), 0)
            self.assertEqual(h.store.conn.execute("SELECT COUNT(*) FROM strategic_entries").fetchone()[0], 0)
            self.assertFalse((h.home / "embedding_index").exists())

    def test_partial_C_and_unknown_R_can_become_observed_without_duplicate_points(self):
        e, _ = seed(self.h, 0)
        original_cost = e.cost["observed_fact"]["values"].pop("output_tokens")
        original_measured = e.cost["per_dim"].pop("output_tokens")
        risk = e.risk["scored"].pop(0)
        ec._put_evaluation(self.h.store, e)
        ec.republish_calibration(self.h)
        self.assertNotIn("C.output_tokens", global_(current(self.h))["outcome_distribution"])
        self.assertNotIn("R.implementation_failure", global_(current(self.h))["outcome_distribution"])
        e.cost["observed_fact"]["values"]["output_tokens"] = original_cost
        e.cost["per_dim"]["output_tokens"] = original_measured
        e.risk["scored"].append(risk)
        ec._put_evaluation(self.h.store, e)
        ec.republish_calibration(self.h)
        now = global_(current(self.h))
        self.assertEqual(now["outcome_distribution"]["C.output_tokens"]["mean"], original_cost)
        self.assertEqual(now["outcome_distribution"]["R.implementation_failure"]["positive"], 1)
        self.assertEqual(op.status(self.h)["n_points"], 1)

    def test_two_process_publications_do_not_lose_or_duplicate_feedback(self):
        ctx = multiprocessing.get_context("fork")
        start = ctx.Event()
        workers, receivers, ready = [], [], []
        for i in (0, 1):
            recv, send = ctx.Pipe(duplex=False)
            event = ctx.Event()
            worker = ctx.Process(target=_parallel_publish, args=(self.home, i, event, start, send))
            worker.start()
            workers.append(worker); receivers.append(recv); ready.append(event)
        try:
            self.assertTrue(all(e.wait(15) for e in ready))
            start.set()
            for worker, receiver in zip(workers, receivers):
                self.assertTrue(receiver.poll(30))
                self.assertIsNone(receiver.recv())
                worker.join(15)
                self.assertEqual(worker.exitcode, 0)
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate(); worker.join()
        self.assertEqual(op.status(self.h)["n_points"], 2)
        self.assertEqual(global_(current(self.h))["n_observations"], 2)
        state = op._meta(self.h.store)
        self.assertEqual(state["point_revision"], state["summary_revision"])

    def test_reader_cannot_see_updated_points_with_an_old_summary(self):
        seed(self.h, 0)
        ec.republish_calibration(self.h)
        ctx = multiprocessing.get_context("fork")
        ready, start, written, resume = (ctx.Event() for _ in range(4))
        recv, send = ctx.Pipe(duplex=False)
        worker = ctx.Process(target=_parallel_publish, args=(self.home, 1, ready, start, send, written, resume))
        worker.start()
        try:
            self.assertTrue(ready.wait(15)); start.set()
            self.assertTrue(written.wait(15))
            self.assertEqual(op.status(self.h)["n_points"], 1)
            self.assertEqual(global_(current(self.h))["n_observations"], 1)
            resume.set()
            self.assertTrue(recv.poll(30)); self.assertIsNone(recv.recv())
            worker.join(15)
            self.assertEqual(worker.exitcode, 0)
        finally:
            resume.set()
            if worker.is_alive():
                worker.terminate(); worker.join()
        self.assertEqual(op.status(self.h)["n_points"], 2)
        self.assertEqual(global_(current(self.h))["n_observations"], 2)

    def test_cli_preview_status_backfill_and_summary_rebuild(self):
        from or_harness.cli import main
        seed(self.h, 0)
        def call(*args):
            out = io.StringIO()
            with redirect_stdout(out):
                rc = main(["--home", self.home, "conditional-history", *args])
            self.assertEqual(rc, 0, out.getvalue())
            return json.loads(out.getvalue())["result"]
        self.assertEqual(call()["state"], "not_initialized")
        self.assertEqual(call("--backfill", "--dry-run")["n_eligible_points"], 1)
        self.assertEqual(op.status(self.h)["n_points"], 0)
        self.assertEqual(call("--backfill")["n_eligible_points"], 1)
        self.assertEqual(call()["n_points"], 1)
        self.assertEqual(call("--rebuild")["n_active_points"], 1)


from g_fixtures import GCase


class TestNativeRevisions(GCase):
    def setUp(self):
        self.modes = patch.dict(os.environ, {"OR_CALIBRATION_WINDOW": "1", "OR_HARNESS_WM_PREDICTION_MODE": "independent"})
        self.modes.start()
        self.addCleanup(self.modes.stop)
        super().setUp()
        self.h.strategy_predictions.model_identity = {"provider_model": "native"}

    def old_success(self):
        p = self.predict_g()
        record = self.run_g(p)
        self.check_g(record)
        closed = self.close_g()
        point = self.h.store.loads(self.h.store.conn.execute("SELECT payload FROM wm_observation_points WHERE prediction_id=?", (p.prediction_id,)).fetchone()[0])
        self.assertEqual(point["benefit"]["observed"], 1)
        e, _ = seed(self.h, 1000, family="later-family")
        self.h.store.put_closeout_registry(e.task_id, e.episode_id, closed_at=time.time(), terminal_state="completed", evaluation_ids=[e.evaluation_id], published=True)
        ec.republish_calibration(self.h)
        self.assertFalse(ec.window_contains(self.h, p.candidate.task_id, p.candidate.episode_id))
        return p, record, closed

    def point(self, p):
        r = self.h.store.conn.execute("SELECT active,payload FROM wm_observation_points WHERE prediction_id=?", (p.prediction_id,)).fetchone()
        return r["active"], self.h.store.loads(r["payload"])

    def test_actual_late_check_outside_recent_window_updates_G_and_withdraw_restore(self):
        p, record, closed = self.old_success()
        self.check_g(record, evidence_status="agent_insufficient")
        self.assertEqual(self.point(p)[1]["benefit"]["observed"], 0)
        original = ec.get_evaluation(self.h.store, closed["evaluations"][0]["evaluation_id"])
        self.assertEqual(original.benefit["observed"], 1)  # immutable closeout history
        self.h.exclude_execution(record.execution_id, "synthetic withdrawal")
        self.assertEqual(self.point(p)[0], 0)
        self.h.restore_execution(record.execution_id, "synthetic restoration")
        self.assertEqual((self.point(p)[0], self.point(p)[1]["benefit"]["observed"]), (1, 0))
        self.assertEqual(self.h.store.conn.execute("SELECT COUNT(*) FROM wm_observation_points WHERE prediction_id=?", (p.prediction_id,)).fetchone()[0], 1)

    def test_archive_and_expiry_cannot_resurrect_an_older_G_value_on_backfill(self):
        p, record, _ = self.old_success()
        self.check_g(record, evidence_status="agent_insufficient")
        ec.archive_calibration_detail(self.h, policy=ec.CalibrationPolicy(window=1, late_check_grace_days=0))
        self.assertIsNone(self.h.strategy_predictions.get(p.prediction_id))
        self.h.bank.delete_episode_executions([record.execution_id])
        op.backfill(self.h)
        self.assertEqual(self.point(p)[1]["benefit"]["observed"], 0)
        self.assertEqual(self.point(p)[0], 1)

    def test_fact_revision_and_pending_marker_survive_publication_failure(self):
        p, record, _ = self.old_success()
        with patch.object(op, "_publish", side_effect=RuntimeError("simulated crash before publication")):
            with self.assertWarns(RuntimeWarning):
                self.check_g(record, evidence_status="agent_insufficient")
        self.assertTrue(op.status(self.h)["pending_episodes"])
        self.assertEqual(current(self.h, "native")["profiles"], [])
        op.rebuild(self.h)
        self.assertEqual(self.point(p)[1]["benefit"]["observed"], 0)
        self.assertEqual(op.status(self.h)["pending_episodes"], [])

    def test_native_evidence_window_eviction_keeps_settled_statistical_facts(self):
        p, record, _ = self.old_success()
        result = ec.enforce_evidence_window(self.h,
            policy=ec.EvidenceWindowPolicy(window_episodes=0),
            calibration_policy=ec.CalibrationPolicy(window=1, late_check_grace_days=0))
        self.assertGreater(result["removed_executions"], 0)
        self.assertIsNone(self.h.bank.get(record.execution_id))
        self.assertEqual((self.point(p)[0], self.point(p)[1]["benefit"]["observed"]), (1, 1))


from tests.harness import test_c_candidate_window as candidate_tests


class TestNativeCOnly(candidate_tests.CandidateWindowCase):
    def test_real_closeout_persists_C_only_and_next_plan_receives_long_summary(self):
        with patch.dict(os.environ, {"OR_HARNESS_WM_PREDICTION_MODE": "independent"}):
            candidate_tests.TestCandidateWindows.test_implemented_without_execution_yields_cost_but_no_g_r_label(self)
            rows = self.h.store.conn.execute("SELECT payload FROM wm_observation_points WHERE active=1").fetchall()
            self.assertTrue(rows)
            point = self.h.store.loads(rows[0]["payload"])
            self.assertIn("C.remaining_latency_s", point["qualification"]["eligible_metrics"])
            self.assertNotIn("G", point["qualification"]["eligible_metrics"])
            self.assertEqual(point["source_execution_ids"], [])
            before = len(self.provider.requests)
            self.h.plan_next({"task_id": "next-c-only", "family": "assignment", "description": "Another factory assignment."}, "E",
                candidates=[{"action_type": "execute_strategy", "solver": "highs", "method": {"name": "joint", "steps": ["model"]}}])
            self.assertEqual(len(self.provider.requests), before + 1)
            request = self.provider.requests[-1]
            resolved = budget.resolve_joint_material(request, request.get("shared_history") or {})
            blocks = [v["conditional_history"] for _, v in budget._material_contexts(resolved) if "conditional_history" in v]
            self.assertTrue(blocks)
            self.assertTrue(all(b["temporal_scope"] == "cumulative_eligible_history" for b in blocks))


if __name__ == "__main__":
    unittest.main()
