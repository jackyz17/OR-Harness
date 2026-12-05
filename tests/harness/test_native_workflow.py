"""One caller completes native solving/settlement/review without management queries."""
import io
import json
from contextlib import redirect_stdout
from unittest.mock import patch

from test_candidate_execution import CandidateCase, METHOD
from test_rule_versions import RuleCase, SHORT_RULE
from or_harness.cli import main
from or_harness.core.schema import StrategicEntry
from or_harness.strategy.evidence_views import chars
from or_harness.strategy.rule_versions import update_publication


class TestNativeWorkflow(CandidateCase):
    def cli(self, command, *args):
        self.assertIn(command, {"profile", "recall", "plan-next", "execute", "check-task", "record",
                                "close-episode", "induction-material", "induce", "induction-status"})
        output = io.StringIO()
        with patch("or_harness.cli._harness", return_value=self.h), patch.object(self.h, "close"), redirect_stdout(output):
            code = main([command, *map(str, args)])
        self.assertEqual(code, 0, output.getvalue())
        return json.loads(output.getvalue())["result"]

    def prepare(self):
        self.task["coupling"] = {"decisions": [{"name": "x", "attrs": {"domain": "integer"}}],
                                 "constraints": [{"id": "fixed", "kind": "balance", "expr": "x=1"}]}
        task = json.dumps(self.task)
        profiled = self.cli("profile", "--task", task)
        self.assertIn("environment", profiled)
        recalled = self.cli("recall", "--task", task)
        self.assertIn("execution_evidence", recalled)
        planned = self.cli("plan-next", "--task", task, "--episode", "E", "--candidates",
            json.dumps([{"solver": "ortools", "method": METHOD}]))
        self.assertTrue(planned["authorization"]["allowed"])
        recovered = self.cli("plan-next", "--task", task, "--episode", "E", "--resume", "latest")
        self.assertEqual(planned["selected_prediction_id"], recovered["selected_prediction_id"])
        self.assertEqual(len(self.provider.requests), 1)
        return task, planned["selected_prediction_id"]

    def execute_cli(self, task, pid, repair=None):
        extra = ["--repair-note", repair] if repair else []
        result = self.cli("execute", "--task", task, "--prediction", pid,
                          "--code", self.code, "--workspace", self.work, *extra)
        self.assertEqual(result["prediction_id"], pid)
        self.assertEqual(result["evidence_refs"]["execution_id"], result["execution_id"])
        return result

    def test_failed_attempt_local_repair_check_record_close_and_same_caller_review(self):
        task, pid = self.prepare()
        self.write(error="synthetic wrong index")
        failed = self.execute_cli(task, pid)
        self.assertEqual(failed["status"], "error")
        ex1 = failed["execution_id"]
        check = self.cli("check-task", ex1)
        self.assertFalse(check["g_attribution_status"]["submitted"])
        self.assertNotIn("orx inspect", json.dumps(check["reflection_material"]))
        self.cli("record", "--from-staged", ex1)
        self.write()
        solved = self.execute_cli(task, pid, repair="Correct the observed index lookup.")
        ex2 = solved["execution_id"]
        checked = self.cli("check-task", ex2, "--check", json.dumps({
            "integer": {"variables": ["x"]},
            "semantic_probe": [{"path": "execution_features.solution_variables.x", "equals": 1}],
            "g_attribution": {"method_fidelity": "faithful", "acceptance_scope": "original_task",
                "failure_source": "unknown", "acceptance_id": "public-x-equals-one",
                "source": "Fixture caller inspected original equality, captured code and actual x.",
                "assessment": "The captured method implements the integer equality x=1, and the reported objective is 1.",
                "evidence_refs": ["artifacts.submitted_script", "artifacts.workspace_result"]}}))
        self.assertEqual(checked["state"], "passed")
        self.assertTrue(checked["g_attribution_status"]["submitted"])
        self.assertEqual(checked["evidence_refs"]["prediction_id"], pid)
        self.cli("record", "--from-staged", ex2)
        closed = self.cli("close-episode", "--task", self.task["task_id"], "--episode", "E", "--terminal", "completed", "--finish")
        pending = closed["induction_schedule"]["pending_ids"]
        self.assertEqual(len(pending), 1)
        material = self.cli("induction-material", "--induction-id", pending[0])
        self.assertNotIn("orx inspect", json.dumps(material))
        self.assertTrue(material["baseline_coverage"]["complete"])
        self.assertEqual(material["baseline_knowledge"], [])
        reviewed = self.cli("induce", "--induction-id", pending[0], "--submission",
                            json.dumps({"result": "insufficient_evidence"}))
        self.assertIn("induction_receipt", reviewed)
        self.assertTrue(self.cli("induction-status", "--task", self.task["task_id"])["completed"])
        self.assertEqual(self.h.bank.count(), 2)
        self.assertEqual(self.h.bank.get(ex1).quality["status"], "error")
        self.assertEqual(len(self.provider.requests), 1)

    def test_frozen_mode_retains_native_record_check_and_close_without_learning(self):
        from or_harness.world_model.hplus import configure
        configure(self.h, "frozen")
        task, pid = self.prepare()
        result = self.execute_cli(task, pid)
        self.cli("check-task", result["execution_id"])
        self.cli("record", "--from-staged", result["execution_id"])
        closed = self.cli("close-episode", "--task", self.task["task_id"], "--episode", "E", "--terminal", "completed", "--finish")
        self.assertEqual(closed["induction_schedule"]["pending_ids"], [])
        self.assertEqual(self.h.sbank.count(), 0)

    def test_material_uses_frozen_baseline_not_later_entry_text(self):
        from or_harness.world_model.hplus import configure
        configure(self.h, "hplus")
        entry = StrategicEntry(entry_id="", strategy_id="cp", pattern={"predicates": {"family": "allocation"}},
            claim={"kind": "mechanism", "text": "Frozen guarantee.",
                   "conditions": {"note": "One integer variable."}, "method": METHOD})
        self.h.sbank.add(entry)
        prediction = self.plan()
        self.execute(prediction)
        entry.claim["text"] = "LATER guarantee must not replace the frozen baseline."
        self.h.sbank.update(entry)
        closed = self.cli("close-episode", "--task", self.task["task_id"], "--episode", "E", "--terminal", "completed", "--finish")
        material = self.cli("induction-material", "--induction-id", closed["induction_schedule"]["pending_ids"][0], "--view", "detail")
        baseline = next(r for r in material["baseline_knowledge"] if r["entry_id"] == entry.entry_id)
        self.assertEqual(baseline["body"]["expect"], "Frozen guarantee.")
        self.assertLessEqual(chars(material), material["budget"]["chars_limit"])
        # Old jobs may have no saved baseline. Preserve material access and
        # report that gap instead of substituting today's rule or an empty proof.
        from or_harness.world_model.hplus import get_job, _save_job
        job = get_job(self.h, closed["induction_schedule"]["pending_ids"][0])
        job["signal"].pop("source_snapshot_ref")
        with self.h.store.transaction():
            _save_job(self.h, job)
        unknown = self.h.induction_material(induction_id=job["induction_id"])
        self.assertIn("baseline_unavailable", unknown["induction_gate"])
        self.assertNotIn("baseline_knowledge", unknown)

    def test_explicit_finish_is_idempotent_and_plain_close_does_not_invent_boundary(self):
        prediction = self.plan()
        self.execute(prediction)
        closed = self.h.close_episode(self.task["task_id"], "E", finish=True)
        finish_id = closed["closeout"]["finish_action_id"]
        self.assertTrue(finish_id)
        again = self.h.close_episode(self.task["task_id"], "E", finish=True)
        self.assertEqual(again["closeout"]["finish_action_id"], finish_id)
        self.assertEqual(len(self.h.actions.query(action_type="finish_task")), 1)
        self.assertFalse(self.h._budget_gate(self.task["task_id"], "E")["allowed"])
        replan = self.h.plan_next(self.task, "E", candidates=[{"solver": "highs", "method": METHOD}])
        self.assertEqual(replan["status"], "fallback")
        self.assertIsNone(replan["selected_prediction_id"])
        self.task["task_id"] = "plain-close"
        p = self.plan()
        self.execute(p)
        self.h.close_episode(self.task["task_id"], "E")
        self.assertEqual(self.h.actions.query(task_id=self.task["task_id"], action_type="finish_task"), [])

    def test_explicit_finish_does_not_end_known_running_work(self):
        self.plan()
        self.h.begin_action("model", self.task, "E")
        result = self.h.close_episode(self.task["task_id"], "E", finish=True)
        self.assertTrue(result["unfinished_actions"])
        self.assertEqual(self.h.actions.query(action_type="finish_task"), [])

    def test_formal_detail_delivers_full_method_within_unchanged_material_budget(self):
        method = {"name": "long synthetic method", "steps": [("Derive the supported capacity condition. " * 18).strip() for _ in range(8)]}
        result = self.h.plan_next(self.task, "E", candidates=[{"solver": "python", "method": method}])
        pid = result["selected_prediction_id"]
        body = "import json,os\nr=" + repr({"status": "optimal", "objective_value": 1, "objective_bound": 1,
                                                "method_performed": method}) + "\nr['method_performed']['action_id']=os.environ['OR_ACTION_ID']\njson.dump(r,open('result.json','w'))\n"
        self.code.write_text(body)
        record = self.h.execute(self.task, prediction_id=pid, code_path=str(self.code), workspace=str(self.work), episode_id="E")
        self.h.record(record)
        closed = self.h.close_episode(self.task["task_id"], "E", finish=True)
        jid = closed["induction_schedule"]["pending_ids"][0]
        material = self.h.induction_material(induction_id=jid, view="detail", execution_ids=[record.execution_id])
        row = next(r for r in material["material"] if r["execution_id"] == record.execution_id)
        self.assertEqual(row["method"]["actual"]["steps"], method["steps"])
        self.assertLessEqual(chars(material), 32000)
        self.assertNotIn("orx inspect", json.dumps(material))


class TestVersionedRecallCompatibility(RuleCase):
    def test_published_versioned_rule_and_shared_checks_are_read_without_migration(self):
        eid, record, _ = self.seed()
        update_publication(self.h, eid, 1, {"state": "published", "reason": "Synthetic derivation already present in fixture."})
        self.h.index_sync.sync_entries([eid])
        task = {"task_id": "query", "family": "assignment", "text": self.h.store.get_task_text(record.task_id, record.task_text_digest)}
        result = self.h.recall(task, solving=True)
        row = next(r for r in result["strategic_knowledge"] if r["entry_id"] == eid)
        self.assertEqual(row["version"], 1)
        self.assertEqual(row["body"], SHORT_RULE)
        self.assertTrue(row["published"])
        self.assertEqual(self.h.sbank.get(eid, version=1).rule["body"], SHORT_RULE)

    def test_unpublished_versioned_discovery_is_explicit_and_capped(self):
        eid, record, _ = self.seed()
        self.h.index_sync.sync_entries([eid])
        task = {"task_id": "query", "family": "assignment", "text": self.h.store.get_task_text(record.task_id, record.task_text_digest)}
        normal = self.h.recall(task, solving=True)
        self.assertNotIn(eid, [r["entry_id"] for r in normal["strategic_knowledge"]])
        visible = self.h.recall(task, solving=True, include_unverified=True, top=999)
        row = next(r for r in visible["strategic_knowledge"] if r["entry_id"] == eid)
        self.assertFalse(row["published"])
        self.assertEqual(row["version"], 1)
        self.assertEqual(row["verification_state"], self.h.sbank.get(eid).verification_state)
        self.assertLessEqual(len(visible["strategic_knowledge"]), 10)
        self.assertNotIn("held_claims", visible)
