"""Online recall is bounded content; internal consumers retain rich evidence."""
import copy
import io
import json
import time
from contextlib import redirect_stdout
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.api import ORHarness
from or_harness.cli import main
from or_harness.core.schema import StrategicEntry, FailureRecord, task_check_state
from or_harness.strategy.embedding_index import LocalHashEmbeddingBackend
from or_harness.strategy.vector_recall import recall_vectors


TASK = {"task_id": "query", "family": "routing", "text": "Allocate capacity to integer routes under demand bounds."}


class RecallCase(HarnessTestCase):
    def setUp(self):
        super().setUp()
        self.h = ORHarness(self.home, embedding=LocalHashEmbeddingBackend())
        self.addCleanup(self.h.close)

    def entry(self, n, *, predicates=None, published=True, text=None):
        e = StrategicEntry(entry_id="ignored", strategy_id="S" + str(n),
            pattern={"predicates": {"family": "routing"} if predicates is None else predicates},
            claim={"kind": "mechanism", "text": text or "Preserve each original capacity and route demand bound.",
                   "conditions": {"note": "Routes have integer demand and shared capacity."},
                   "method": {"name": "capacity reduction", "steps": ["Derive the capacity bounds.", "Solve the reduced model."]}},
            verification={"state": "unverified"} if not published else {})
        self.h.sbank.add(e)
        self.h.index_sync.sync_entries([e.entry_id])
        return e

    def execution(self, n, *, task_id=None, failure=False, check="passed", text=None):
        task = {**TASK, "task_id": task_id or "past-" + str(n), "text": text or TASK["text"]}
        r = self.make_record(execution_id="ex_" + str(n), task_id=task["task_id"], strategy_id="S" + str(n),
            profile=self.h.profile(task), failures=[FailureRecord(1, "missing capacity index", "Use the checked row index.", "model")] if failure else [])
        r.method_planned = {"name": "plan", "steps": ["Solve the reduced model."]}
        r.method_actual = {"name": "performed", "steps": ["Derive valid capacity bounds.", "Solve the reduced model."]}
        r.task_text_digest = self.h.capture_task_text(task)
        r.execution_features.update(solution_variables={"x": 7}, task_check={"state": check, "scope": {"basis": ["fixture feasibility"]}})
        self.h.record(r)
        return r

    def online(self, **kwargs):
        return self.h.recall(TASK, solving=True, **kwargs)


class TestSolvingRecall(RecallCase):
    def test_independent_caps_and_cross_channel_dedup(self):
        for n in range(9):
            self.entry(n)
            self.execution(n)
        value = self.online(top=10000)
        rules = value["strategic_knowledge"]
        self.assertLessEqual(len(rules), 10)
        self.assertEqual(sum("structural" in r["retrieval_sources"] for r in rules), 5)
        self.assertEqual(sum("semantic" in r["retrieval_sources"] for r in rules), 5)
        self.assertEqual(len({(r["entry_id"], r["version"]) for r in rules}), len(rules))
        self.assertEqual(len(value["conditional_statistics"]), 5)
        self.assertEqual(len(value["execution_evidence"]), 5)
        self.assertTrue(any(len(r["retrieval_sources"]) == 2 for r in rules))
        for row in value["conditional_statistics"]:
            self.assertEqual(row["sample_n"], 1)
            self.assertNotIn("execution_ids", row)
            self.assertNotIn("evidence_refs", row)

    def test_native_content_no_solution_or_management_expansion(self):
        long_text = TASK["text"] * 120
        e = self.entry(1, text="UNIQUE_EFFECT_SENTENCE " + "Mathematical premise. " * 240)
        r = self.execution(1, failure=True, text=long_text)
        value = self.online()
        rule = value["strategic_knowledge"][0]
        self.assertEqual(rule["body"]["expect"], e.claim["text"])
        self.assertEqual(json.dumps(value).count("UNIQUE_EFFECT_SENTENCE"), 1)
        hit = value["execution_evidence"][0]
        self.assertEqual(hit["task_text"], long_text)
        self.assertEqual(hit["method"]["actual"]["steps"], r.method_actual["steps"])
        self.assertIn("planned", hit["method"])
        self.assertEqual(hit["task_check"]["state"], "passed")
        self.assertEqual(hit["failures"][0]["recovery_action"], "Use the checked row index.")
        for key in ("inspect_hint", "solution_variables", "held_claims", "suggested_candidates", "evidence_candidates", "unindexed"):
            self.assertNotIn(key, json.dumps(value))
        self.assertNotIn("orx inspect", json.dumps(value))
        stored = self.h.bank.get(r.execution_id)
        self.assertEqual(stored.execution_features["solution_variables"], {"x": 7})

    def test_repeated_method_is_not_returned_twice_and_missing_actual_is_unknown(self):
        r = self.execution(1)
        r.method_planned = copy.deepcopy(r.method_actual)
        from or_harness.strategy.evidence_views import recall_execution
        value = recall_execution(self.h, r)
        self.assertNotIn("planned", value["method"])
        r.method_actual = None
        value = recall_execution(self.h, r)
        self.assertIsNone(value["method"]["actual"])
        self.assertEqual(value["method"]["basis"], "planned_only")

    def test_distinct_tasks_first_and_useful_failure_repair_pair_in_remaining_slot(self):
        self.execution(1, task_id="same", failure=True)
        self.execution(2, task_id="same")
        self.execution(3, task_id="other")
        value = self.online()["execution_evidence"]
        self.assertEqual(len(value), 3)
        self.assertNotEqual(value[0]["task_id"], value[1]["task_id"])
        self.assertEqual({r["execution_id"] for r in value}, {"ex_1", "ex_2", "ex_3"})

    def test_empty_predicates_remain_semantic_and_no_threshold(self):
        self.entry(1, predicates={})
        value = self.online()
        self.assertEqual(len(value["strategic_knowledge"]), 1)
        row = value["strategic_knowledge"][0]
        self.assertEqual(row["predicates"], {})
        self.assertEqual(row["retrieval_sources"], ["semantic"])
        self.assertEqual(row["structural_match"]["state"], "not_specified")
        with patch("or_harness.strategy.vector_recall.cosine", return_value=-.7):
            self.assertEqual(self.online()["strategic_knowledge"][0]["similarity"], -.7)

    def test_published_legacy_unverified_rule_keeps_its_existing_eligibility(self):
        entry = self.entry(1, published=False)
        # Legacy admission is independent of verification. This fixture has
        # no new versioned publication gate; do not retroactively impose one.
        self.assertEqual(self.online()["strategic_knowledge"][0]["entry_id"], entry.entry_id)
        shown = self.online(include_unverified=True, top=999)["strategic_knowledge"]
        self.assertEqual([r["entry_id"] for r in shown], [entry.entry_id])
        self.assertTrue(shown[0]["published"])
        self.assertEqual(shown[0]["verification_state"], "unverified")
        self.assertNotIn("held_claims", self.online(include_unverified=True))

    def test_empty_degraded_and_none_memory_mode_are_distinct(self):
        value = self.online()
        self.assertEqual(value["strategic_knowledge"], [])
        self.assertEqual(value["retrieval"]["state"], "degraded")
        self.assertNotIn("rebuild-index", json.dumps(value))
        self.entry(1)
        value = self.online(memory_mode="none")
        self.assertFalse(value["conditional_statistics"])
        self.assertTrue(all(r["retrieval_sources"] == ["semantic"] for r in value["strategic_knowledge"]))

    def test_explicit_filters_modes_and_smaller_legacy_top(self):
        for n in range(7):
            self.entry(n)
            self.execution(n)
        value = self.online(top=2, exclude=["S0"], candidates=["S0", "S1", "S2"])
        self.assertLessEqual(len(value["strategic_knowledge"]), 2)
        self.assertEqual({r["strategy_id"] for r in value["conditional_statistics"]}, {"S1", "S2"})
        self.assertLessEqual(len(value["execution_evidence"]), 2)
        self.assertTrue(all(r["retrieval_sources"] == ["semantic"] for r in self.online(memory_mode="cases")["strategic_knowledge"]))
        with self.assertRaises(ValueError):
            self.online(top=0)

    def test_check_hydration_matches_raw_shared_storage_and_late_check(self):
        r = self.execution(1, check="failed")
        stored = self.h.bank.get(r.execution_id)
        self.assertEqual(task_check_state(stored), "failed")
        self.assertEqual(self.online()["execution_evidence"][0]["task_check"]["state"], "failed")
        self.h.bank.set_task_check(r.execution_id, {"state": "insufficient", "scope": {"unchecked": ["proof unavailable"]}})
        # Index text is unchanged by a check; the current fact is reread.
        self.assertEqual(self.online()["execution_evidence"][0]["task_check"]["state"], "insufficient")

    def test_internal_consumers_still_receive_full_original_fields_and_limits(self):
        for n in range(8):
            self.entry(n)
            self.execution(n)
        value = self.h.recall(TASK, top=8, vector_top_k=8)
        self.assertEqual(len(value["recommendations"]), 8)
        self.assertEqual(len(value["vector_recall"]["execution_evidence"]), 8)
        self.assertIn("solution_variables", value["vector_recall"]["execution_evidence"][0])
        self.assertIn("unindexed", value["vector_recall"])
        self.assertIn("held_claims", value)
        vectors = recall_vectors(self.h, TASK["text"], top_k=8)
        self.assertEqual(len(vectors["strategic_knowledge"]), 8)

    def test_cli_uses_configured_caps_without_requiring_top(self):
        self.execution(1)
        output = io.StringIO()
        with patch("or_harness.cli._harness", return_value=self.h), redirect_stdout(output):
            code = main(["recall", "--task", json.dumps(TASK), "--top", "99999"])
        self.assertEqual(code, 0, output.getvalue())
        value = json.loads(output.getvalue())["result"]
        self.assertEqual(value["recall_budget"]["limits"]["execution_evidence"], 5)
        self.assertIn("execution_evidence", value)

    def test_online_read_does_not_change_actual_wm_material_or_100k_budget(self):
        from or_harness.world_model.contracts import CandidateRef
        from or_harness.world_model.strategy_prediction import build_joint_strategy_outcome_request
        for n in range(9):
            self.entry(n)
            self.execution(n)
        candidates = [CandidateRef(action_type="execute_strategy", task_id=TASK["task_id"], episode_id="E",
                                  solver="python", strategy_id="direct", method={"steps": ["Solve capacity bounds."]})]
        fixed = time.time() + 1
        contexts = []
        with patch("time.time", return_value=fixed), patch.dict("os.environ", {"OR_HARNESS_GCR_EVIDENCE_CHARS": "100000"}):
            def request():
                context = self.h.build_prediction_context(TASK, "E", candidates=candidates, top=8, vector_top_k=9, persist=False)
                contexts.append(context)
                return build_joint_strategy_outcome_request(context, candidates, harness=self.h)
            before = request()
            self.online(top=10000)
            after = request()
        for field in ("history_retrieval", "g_candidate_evidence", "cost_evidence", "implementation_r_evidence",
                      "prediction_execution_pairs", "strategy_outcome_calibration", "hplus_feedback", "retrieval_evidence"):
            self.assertEqual(before["prediction_context"].get(field), after["prediction_context"].get(field), field)
        self.assertTrue(contexts[0].history_retrieval["pool"])
        self.assertEqual(before["request_size"]["joint_material"]["gcr_soft_reference_chars"], 100000)
        self.assertEqual(after["request_size"]["joint_material"]["gcr_soft_reference_chars"], 100000)
