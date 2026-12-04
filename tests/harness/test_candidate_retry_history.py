"""Many execution discoveries resolve to one published candidate observation."""
import copy
from unittest.mock import patch

from test_candidate_execution import CandidateCase, METHOD
from test_stage_e_history_retrieval import _history, _pool_row
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.execution_policy import prediction_policy
from or_harness.world_model.episode_closeout import paired_feedback_for_context, get_evaluation
from or_harness.world_model.history_retrieval import (
    _attach_evaluation_facts, select_g_history_evidence, select_c_history_evidence,
    select_r_history_evidence, local_attempt_changes,
)
from or_harness.world_model.r_signal import technical_r_statistics
from or_harness.world_model.cost_signal import conditional_cost_statistics
from or_harness.world_model.g_signal import conditional_g_statistics


class TestCandidateRetryHistory(CandidateCase):
    def published_chain(self, *, second_candidate=False):
        p = self.plan()
        records = []
        for i, error in enumerate(("API issue one", "API issue two", None)):
            self.write(error)
            records.append(self.execute(p, repair="Fix API usage" if i else None))
        self.checked(records[-1])
        if second_candidate:
            next_plan = self.h.plan_next(self.task, "E", candidates=[{"strategy_id": "other", "solver": "ortools",
                "method": {"name": "alternative", "steps": ["Build a different formulation", "Verify constraints"]}}])
            other = self.h.strategy_predictions.get(next_plan["selected_prediction_id"])
            # The method receipt follows the new candidate identity.
            body = self.code.read_text().replace(repr(METHOD), repr(other.candidate.method))
            self.code.write_text(body)
            records.append(self.execute(other))
            self.checked(records[-1])
        self.finish(p, records)
        publication = paired_feedback_for_context(self.h)
        return self.h.strategy_predictions.get(p.prediction_id), records, publication

    def context_with_pool(self, records, publication):
        task = {**self.task, "task_id": "next"}
        candidate = CandidateRef(action_type="execute_strategy", task_id="next", episode_id="NEXT",
            strategy_id="cp", solver="ortools", method=copy.deepcopy(METHOD))
        context = self.h.build_prediction_context(task, "NEXT", candidates=[candidate])
        pool = [_pool_row(r.execution_id, task_id=r.task_id, solver="ortools", status=r.quality["status"])
                for r in records]
        for row in pool:
            row["method"] = {"basis": "planned", "planned": copy.deepcopy(METHOD)}
        rows = publication["observation_facts"]["rows"]
        _attach_evaluation_facts(pool, rows)
        context.history_retrieval = _history(pool, candidate=candidate)
        context.paired_feedback = copy.deepcopy(publication)
        return context, candidate, pool

    def test_any_discovery_resolves_terminal_g_c_carrier_and_one_case_per_signal(self):
        p, records, published = self.published_chain()
        rows = published["observation_facts"]["rows"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["execution_policy"], prediction_policy(p))
        self.assertEqual(rows[0]["terminal_execution_id"], records[-1].execution_id)
        context, candidate, pool = self.context_with_pool(records, published)
        for subset in ([pool[0]], [pool[1]], pool):
            context.history_retrieval["pool"] = copy.deepcopy(subset)
            g = select_g_history_evidence(context.history_retrieval, candidate=candidate)
            c = select_c_history_evidence(context.history_retrieval, context=context, candidate=candidate)
            r = select_r_history_evidence(context.history_retrieval, context=context, candidate=candidate)
            for block in (g, c, r):
                self.assertEqual(len(block["cases"]), 1, block)
                self.assertEqual(block["cases"][0]["evaluation_id"], rows[0]["evaluation_id"])
            self.assertEqual(g["cases"][0]["execution_id"], records[-1].execution_id)
            self.assertEqual(g["cases"][0]["g"]["observed"], 1)
            self.assertEqual(g["cases"][0]["status"], "optimal")
            self.assertEqual(c["cases"][0]["execution_id"], records[-1].execution_id)
            self.assertEqual(set(c["cases"][0]["covers_execution_ids"]), {r.execution_id for r in records})
            self.assertEqual(r["cases"][0]["events"]["implementation_failure"]["label"], 1)
            self.assertEqual(r["cases"][0]["window_first_execution_id"], records[0].execution_id)
        # Current-task repairs are NOT published adjacent candidate changes.
        views = [{"cost_evidence": c, "g_candidate_evidence": g, "implementation_r_evidence": r}]
        self.assertEqual(local_attempt_changes(self.h, context, views)["groups"], [])

    def test_one_calibration_unit_and_frozen_retry_policy_isolation(self):
        p, records, published = self.published_chain()
        row = published["observation_facts"]["rows"][0]
        ev = get_evaluation(self.h.store, row["evaluation_id"])
        stats = technical_r_statistics({("candidate", "E"): records}, [(ev, p)], harness=self.h, min_samples=1)
        self.assertEqual(stats["coverage"]["n_scorable"], 1, stats)
        self.assertEqual(stats["events"]["implementation_failure"]["occurred"], 1)
        self.assertEqual(stats["coverage"]["n_actual_attempts"], 3)
        altered = copy.deepcopy(p)
        altered.prediction_id += "-archived"
        altered.trace.model_info.pop("execution_policy", None)
        altered_ev = copy.deepcopy(ev)
        altered_ev.evaluation_id += "-archived"
        altered_ev.prediction_id = altered.prediction_id
        altered_ev.task_id = "archived"
        altered_ev.cost["observed_fact"]["execution_ids"] = ["archived-ex"]
        altered_ev.cost["observed_fact"]["conditions"].pop("execution_policy", None)
        altered_ev.benefit["execution_ids"] = ["archived-ex"]
        mixed = technical_r_statistics({}, [(ev, p), (altered_ev, altered)], min_samples=1)
        self.assertEqual(mixed["incompatible_policy_samples"], 1)
        self.assertEqual(mixed["coverage"]["n_scorable"], 1)
        cg = conditional_g_statistics([(ev, p), (altered_ev, altered)], 1)
        cc = conditional_cost_statistics([(ev, p), (altered_ev, altered)], 1)
        self.assertEqual(len(cg), 2, cg)
        self.assertEqual(len(cc["groups"]), 2, cc)
        with patch.dict("os.environ", {"OR_HARNESS_MAX_EXECUTION_RETRIES": "0"}):
            incompatible = technical_r_statistics({}, [(ev, p)], min_samples=1)
            from or_harness.world_model.episode_closeout import calibration_summary_for_context
            view = calibration_summary_for_context(self.h)
            self.assertEqual(view["technical_r"], {})
            self.assertEqual(view["conditional_cost"], {})
            self.assertEqual(view["conditional_g"], [])
            self.assertIn("withheld_execution_policy", view)
        self.assertEqual(incompatible["coverage"]["n_scorable"], 0)
        self.assertEqual(incompatible["incompatible_policy_samples"], 1)

    def test_cross_candidate_changes_collapse_repairs_and_keep_cutoff(self):
        p, records, published = self.published_chain(second_candidate=True)
        self.assertEqual(len(published["observation_facts"]["rows"]), 2)
        context, candidate, pool = self.context_with_pool(records, published)
        views = [{"cost_evidence": {"cases": [{"execution_id": r.execution_id} for r in records]}}]
        groups = local_attempt_changes(self.h, context, views)["groups"]
        self.assertEqual(len(groups), 1, groups)
        self.assertEqual(groups[0]["executions_in_time_order"], [records[2].execution_id, records[3].execution_id])
        self.assertEqual(len(set(groups[0]["source_evaluation_ids"])), 2)
        self.assertEqual(groups[0]["supported_change_cause"], "unknown")
        self.assertEqual(len(local_attempt_changes(self.h, context, views, limit=100)["groups"]), 1)
        context.created_at = min(row["available_at"] for row in published["observation_facts"]["rows"]) - 1
        self.assertEqual(local_attempt_changes(self.h, context, views)["groups"], [])
