"""Provider-only lossless projection, fair delivery and full-request counting."""
import copy
import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from helpers import HarnessTestCase
from test_paired_feedback_material import material_pair
from test_wm_material_budget import request
from or_harness.api import ORHarness
from or_harness.strategy.evidence_views import (
    PAIR_MATERIAL_VERSION, PROVIDER_FEEDBACK_VERSION, provider_feedback_pair,
    provider_paired_feedback, _compact_event_duplicates,
)
from or_harness.world_model import request_budget as budget
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model.strategy_prediction import (
    build_joint_strategy_outcome_request, build_strategy_outcome_request,
    system_prompt_for_request,
)


def expanded_pair(pair, table=None):
    """Test decoder for existing method deltas and row-local exact aliases."""
    row = budget.resolve_joint_material(pair, table or {})
    planned, actual = row.get("method_planned") or {}, row.get("method_actual") or {}
    if planned.get("steps_ref") == "method_actual.steps" and isinstance(actual.get("steps"), list):
        planned["steps"] = copy.deepcopy(actual["steps"])
        for difference in planned.get("step_differences") or []:
            planned["steps"][difference["step"] - 1] = difference["planned"]
        planned.pop("steps_ref", None)
        planned.pop("step_differences", None)
    if actual.get("steps") == "same as method_planned.steps":
        actual["steps"] = copy.deepcopy(planned.get("steps"))
    for node in (row.get("g_observed_fact") or {}, row.get("benefit") or {}):
        for field in ("attribution", "acceptance_rule"):
            path = node.get(field + "_ref")
            if path in ("benefit.attribution", "benefit.acceptance_rule", "implementation_observation.semantic_attribution"):
                value = row
                for part in path.split("."):
                    value = value[part]
                node[field] = copy.deepcopy(value)
                node.pop(field + "_ref", None)
    return row


def selected_request(count=12):
    pairs = []
    for i in range(count):
        raw = material_pair(i)
        raw["cost_observed_fact"]["conditions"]["solver_conditions"]["config"] = {"time_limit": 20 + i % 2}
        raw["benefit"]["acceptance_rule"]["fingerprint"] = "check" + str(i % 2)
        pairs.append(provider_feedback_pair(raw, for_publication=True))
    return {"prediction_protocol": "wm-so/1", "candidate": {"method": {"steps": ["verify"]}},
            "prediction_context": {"joint_problem": {"text": "complete original problem"},
                "prediction_execution_pairs": provider_paired_feedback({"pairs": pairs, "n_pairs_available": count})}}


class TestProviderProjection(unittest.TestCase):
    def test_current_publication_is_preserved_but_normal_projection_reduces_pair(self):
        raw = material_pair()
        published = provider_feedback_pair(raw, for_publication=True)
        original = copy.deepcopy(published)
        sent = provider_paired_feedback({"pairs": [published], "observation_facts": [{"original": True}]})
        self.assertEqual(published, original)
        self.assertEqual(published["material_version"], PAIR_MATERIAL_VERSION)
        self.assertEqual(sent["provider_view_version"], PROVIDER_FEEDBACK_VERSION)
        self.assertLess(len(json.dumps(sent["pairs"][0])), len(json.dumps(published)))
        restored = expanded_pair(sent["pairs"][0])
        self.assertEqual(restored["method_planned"]["steps"], published["method_planned"]["steps"])
        self.assertEqual(restored["method_actual"]["steps"], published["method_actual"]["steps"])
        for key in ("benefit", "cost_measured", "cost_log_ratio", "implementation_observation"):
            self.assertEqual(restored[key], published[key])
        self.assertNotIn("observation_facts", sent)
        self.assertNotIn("provider_compaction", sent)
        self.assertEqual(provider_paired_feedback(sent), sent)
        self.assertEqual(provider_feedback_pair(sent["pairs"][0]), sent["pairs"][0])

    def test_long_unique_attribution_and_real_deviation_are_never_summarised(self):
        raw = material_pair()
        raw["method_actual"]["name"] = "different solver and implementation"
        raw["benefit"]["attribution"]["source"] = "model post-hoc interpretation, uncertain"
        published = provider_feedback_pair(raw, for_publication=True)
        result = expanded_pair(provider_paired_feedback({"pairs": [published]})["pairs"][0])
        self.assertEqual(result["benefit"]["attribution"], published["benefit"]["attribution"])
        self.assertTrue(result["benefit"]["attribution"]["assessment"].endswith("FINAL CAUSE."))
        self.assertEqual(result["method_deviation"], published["method_deviation"])
        self.assertEqual(result["method_actual"]["name"], "different solver and implementation")
        self.assertNotIn("minor_textual_difference", json.dumps(result))

    def test_unknown_false_and_unscored_risk_are_distinct(self):
        raw = material_pair()
        events = [dict(raw["risk_actual"][0], event="timeout", label=None, eligibility="unobserved"),
                  dict(raw["risk_actual"][0], event="environment_failure", label=0, eligibility="evaluable"),
                  dict(raw["risk_actual"][0], label=1, eligibility="incomparable", reason="wrong interface")]
        raw["risk_actual"] = events
        published = provider_feedback_pair(raw, for_publication=True)
        sent = provider_paired_feedback({"pairs": [published]})["pairs"][0]
        self.assertEqual(sent["risk_actual"], published["risk_actual"])
        self.assertEqual([r["label"] for r in sent["risk_actual"]], [None, 0, 1])
        self.assertEqual(sent["risk_actual"][-1]["reason"], "wrong interface")

    def test_event_compaction_only_factors_identical_values(self):
        events = {"timeout": {"label": None, "basis": "not observed", "scope": "candidate", "mechanism": "long cause " * 30}}
        evidence = {"events": events, "r_events": copy.deepcopy(events),
            "r_events_observation": {"timeout": {"label": 0, "scope": "formal_execution"}}}
        _compact_event_duplicates(evidence)
        self.assertEqual(evidence["r_events_ref"], "events")
        self.assertEqual(evidence["events"]["timeout"]["label"], None)
        self.assertEqual(evidence["r_events_observation"]["timeout"]["label"], 0)


class TestSharedFeedback(unittest.TestCase):
    def test_source_specific_conditions_can_share_only_their_equal_literal_parts(self):
        r = selected_request(3)
        pairs = r["prediction_context"]["prediction_execution_pairs"]["pairs"]
        for i, pair in enumerate(pairs):
            pair["conditions"] = {"source_ref": "#conditions", "task": str(i),
                "limits": {"isolation": "same complete runtime contract " * 50,
                           "time_limit": 60 if i < 2 else 90}}
        before = copy.deepcopy(pairs)
        budget.deduplicate_joint_material(r)
        table = r["shared_history"]
        restored = budget.resolve_joint_material(pairs, table)
        self.assertEqual([p["conditions"] for p in restored], [p["conditions"] for p in before])
        self.assertTrue(all("history_ref" not in p["conditions"] for p in pairs))
        self.assertTrue(any(e["field"] == "conditions.limits" for e in table.values()))

    def test_identical_opaque_audit_paths_do_not_prove_identical_hidden_conditions(self):
        r = selected_request(2)
        pairs = r["prediction_context"]["prediction_execution_pairs"]["pairs"]
        for pair in pairs:
            pair["conditions"] = {"details_ref": "#original_conditions", "note": "source-specific premise " * 30}
        budget.deduplicate_joint_material(r)
        restored = budget.resolve_joint_material(r["prediction_context"], r["shared_history"])
        self.assertEqual(restored["prediction_execution_pairs"]["pairs"][0]["conditions"]["details_ref"], "#original_conditions")
        self.assertTrue(all("history_ref" not in p["conditions"] for p in pairs))
    def test_exact_conditions_different_results_and_local_bindings(self):
        r = selected_request(6)
        before = copy.deepcopy(r["prediction_context"]["prediction_execution_pairs"]["pairs"])
        budget.deduplicate_joint_material(r)
        self.assertTrue(r["shared_history"])
        restored = [expanded_pair(p, r["shared_history"]) for p in r["prediction_context"]["prediction_execution_pairs"]["pairs"]]
        for original, actual in zip(before, restored):
            expected = expanded_pair(original)
            for key in ("cost_observed_fact", "cost_measured", "benefit", "execution_conditions", "method_deviation"):
                self.assertEqual(actual[key], expected[key])
        self.assertNotEqual(restored[0]["benefit"]["acceptance_rule"], restored[1]["benefit"]["acceptance_rule"])
        self.assertNotEqual(restored[0]["cost_observed_fact"]["conditions"], restored[1]["cost_observed_fact"]["conditions"])

    def test_reference_cleanup_after_partial_and_last_use_and_idempotence(self):
        r = selected_request(4)
        budget.deduplicate_joint_material(r)
        original = copy.deepcopy(r)
        budget.deduplicate_joint_material(r)
        self.assertEqual(r, original)
        pairs = r["prediction_context"]["prediction_execution_pairs"]["pairs"]
        pairs.pop()
        budget._prune_joint_material(r)
        budget.resolve_joint_material(r["prediction_context"], r["shared_history"])
        self.assertTrue(r["shared_history"])
        pairs.clear()
        budget._prune_joint_material(r)
        self.assertEqual(r["shared_history"], {})

    def test_marginal_release_counts_shared_body_only_on_last_use(self):
        body = {"evaluation_id": "ev", "work": "mechanism " * 1000}
        r = {"prediction_context": {}, "shared_history": {"h0": {"value": body}},
             "candidates": [{"candidate_id": str(i), "prediction_context": {
                 "cost_evidence": {"cases": [{"history_ref": "h0"}]}}} for i in range(3)]}
        refs, _ = budget._reference_counts(r)
        first, removed = budget._marginal_chars({"history_ref": "h0"}, r["shared_history"], refs, budget._size)
        self.assertFalse(removed)
        self.assertLess(first, 100)
        for row in r["candidates"][:2]:
            row["prediction_context"]["cost_evidence"]["cases"].clear()
        refs, _ = budget._reference_counts(r)
        last, removed = budget._marginal_chars({"history_ref": "h0"}, r["shared_history"], refs, budget._size)
        self.assertEqual(removed, {"h0"})
        self.assertGreater(last, 9000)


class TestBalancedDelivery(unittest.TestCase):
    def make(self):
        r = request(10, 1500)
        r["prediction_context"].pop("retrieval_evidence")
        r["prediction_context"].pop("prediction_execution_pairs")
        return r

    def fit(self, r, factor=.65):
        bound = int(budget.measure_request(r, "system")["tokens"] * factor)
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": str(bound)}):
            result = budget.enforce_full_request_budget(r, "system")
        self.assertTrue(result["sendable"])
        return result

    def test_equal_grades_do_not_starve_a_signal(self):
        r = self.make()
        result = self.fit(r)
        counts = [len(r["prediction_context"][key]["cases"]) for key in budget.SIGNAL_BLOCKS]
        self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertGreaterEqual(min(counts), 5)
        self.assertTrue(all(row["material_id"] for row in result["trimming"]))

    def test_mixed_signal_grade_vocabularies_keep_each_original_ranking(self):
        r = self.make()
        vocabularies = (("same_task", "similar_method", "similar_conditions"),
                        ("strict", "broader_reference"),
                        ("same_solver_interface", "similar_technical_work"))
        original = {}
        for key, vocabulary in zip(budget.SIGNAL_BLOCKS, vocabularies):
            rows = r["prediction_context"][key]["cases"]
            for i, row in enumerate(rows):
                row["grade"] = vocabulary[min(len(vocabulary) - 1, i // 4)]
            original[key] = copy.deepcopy(rows)
        self.fit(r)
        for key, rows in original.items():
            retained = r["prediction_context"][key]["cases"]
            self.assertEqual(retained, rows[:len(retained)])
        counts = [len(r["prediction_context"][key]["cases"]) for key in budget.SIGNAL_BLOCKS]
        self.assertLessEqual(max(counts) - min(counts), 1)

    def test_renaming_material_fields_does_not_change_semantic_coverage(self):
        original = self.make()
        reference = copy.deepcopy(original)
        self.fit(reference)
        aliases = dict(zip(budget.SIGNAL_BLOCKS, ("z_quality", "a_work", "m_technical")))
        renamed = copy.deepcopy(original)
        ctx = renamed["prediction_context"]
        for old, new in aliases.items():
            ctx[new] = ctx.pop(old)
        with patch.object(budget, "SIGNAL_BLOCKS", tuple(aliases.values())), patch.object(
                budget, "_MATERIAL", tuple(aliases.get(k, k) for k in budget._MATERIAL)), patch.object(
                budget, "_ROW_FIELDS", {**budget._ROW_FIELDS, **dict.fromkeys(aliases.values(), "cases")}):
            self.fit(renamed)
        for old, new in aliases.items():
            self.assertEqual([c["execution_id"] for c in reference["prediction_context"][old]["cases"]],
                             [c["execution_id"] for c in ctx[new]["cases"]])

    def test_already_depleted_signal_is_not_deleted_for_its_larger_row(self):
        r = self.make()
        selection = budget._delivery_snapshot(r)
        r["prediction_context"]["cost_evidence"]["cases"] = r["prediction_context"]["cost_evidence"]["cases"][:2]
        for row in r["prediction_context"]["cost_evidence"]["cases"]:
            row["large_work"] = "mechanism " * 10000
        stages = []
        for _ in range(5):
            budget._trim_one(r, stages, selection)
        self.assertEqual(len(r["prediction_context"]["cost_evidence"]["cases"]), 2)
        self.assertTrue(all(s["block"] != "cost_evidence" for s in stages))

    def test_candidate_permutation_and_id_remapping_preserve_coverage(self):
        context = self.make()["prediction_context"]
        raw = {"prediction_protocol": "wm-so-joint/1", "prediction_context": {}, "candidates": [
            {"candidate_id": "candidate_" + str(i), "candidate_digest": "same" + str(i),
             "candidate": {"solver": str(i)}, "prediction_context": copy.deepcopy(context)} for i in range(3)]}
        a, b = copy.deepcopy(raw), copy.deepcopy(raw)
        b["candidates"].reverse()
        for i, row in enumerate(b["candidates"]):
            row["candidate_id"] = "candidate_" + "xyz"[i]
        self.fit(a)
        self.fit(b)
        def coverage(r):
            return sorted(tuple(len(row["prediction_context"][k]["cases"]) for k in budget.SIGNAL_BLOCKS) for row in r["candidates"])
        self.assertEqual(coverage(a), coverage(b))

    def test_complete_fitting_knowledge_survives_even_after_a_huge_top_rule(self):
        r = request(3, 800)
        r["prediction_context"]["retrieval_evidence"]["hits"] = [
            {"identity": "execution_evidence:background", "content": {"body": "work " * 400}},
            {"identity": "strategic_knowledge:huge", "content": {"body": "indivisible " * 10000}},
            {"identity": "strategic_knowledge:fitting", "content": {"body": "Keep integral capacity and verify the boundary."}}]
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": "1700"}):
            result = budget.enforce_full_request_budget(r, "")
        self.assertTrue(result["sendable"])
        kept = budget._knowledge_hits(r["prediction_context"]["retrieval_evidence"])
        self.assertTrue(any(h["identity"] == "strategic_knowledge:fitting" for h in kept))
        self.assertTrue(result["strategic_knowledge_floor"]["feasible"])
        self.assertGreaterEqual(result["material_delivery"]["shared:strategic_knowledge"]["complete_semantic_delivered_count"], 1)

    def test_scalar_background_cannot_displace_the_last_feasible_complete_rule(self):
        r = request(0)
        r["prediction_context"]["retrieval_evidence"]["hits"] = [
            {"identity": "strategic_knowledge:fitting", "content": {"body": "Keep the complete verified rule."}}]
        limit = budget.measure_request(r, "")["tokens"] + 600
        r["prediction_context"]["harness_capability"] = {"optional_background": "contract documentation " * 2000}
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": str(limit)}):
            result = budget.enforce_full_request_budget(r, "")
        self.assertTrue(result["sendable"])
        self.assertTrue(result["strategic_knowledge_floor"]["feasible"])
        self.assertEqual(result["material_delivery"]["shared:strategic_knowledge"]["complete_semantic_delivered_count"], 1)
        self.assertNotIn("harness_capability", r["prediction_context"])

    def test_no_fitting_rule_is_reported_without_truncating_its_body(self):
        r = request(0)
        r["prediction_context"]["retrieval_evidence"]["hits"] = [{"identity": "strategic_knowledge:large", "content": {"body": "original full rule " * 10000}}]
        original = copy.deepcopy(r)
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": "1200"}):
            result = budget.enforce_full_request_budget(r, "")
        self.assertFalse(result["strategic_knowledge_floor"]["feasible"])
        self.assertEqual(budget._knowledge_hits(r["prediction_context"]["retrieval_evidence"]), [])
        self.assertIn("complete_rule_exceeds_feasible_input", result["material_delivery"]["shared:strategic_knowledge"]["trim_reasons"])
        self.assertTrue(original["prediction_context"]["retrieval_evidence"]["hits"][0]["content"]["body"].endswith("original full rule "))


class FakeTokenizer:
    name_or_path = "test-only-nonlinear-chat-counter"
    def __init__(self):
        self.full_calls = 0
    def encode(self, text, **kwargs):
        return [0] * math.ceil(len(text) / 4)
    def apply_chat_template(self, messages, **kwargs):
        self.full_calls += 1
        text = json.dumps(messages, ensure_ascii=False)
        # Includes framing and non-additive boundaries.
        return [0] * (math.ceil(len(text) / 4) + text.count('"role"') * 7 + len(text.split("work")))


class TestRequestCounter(unittest.TestCase):
    def test_debug_changes_only_local_diagnostics_and_unsendable_has_no_delivery(self):
        source = request(6, 1000)
        limit = budget.measure_request(source, "system")["tokens"] - 100
        bodies = []
        for debug in ("0", "1"):
            r = copy.deepcopy(source)
            with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": str(limit),
                                         "OR_HARNESS_WM_MATERIAL_DEBUG": debug}):
                size = budget.enforce_full_request_budget(r, "system")
            self.assertEqual("nominal_chars" in size["trimming"][0], debug == "1")
            r["request_size"] = size
            bodies.append(budget.strip_request_diagnostics(r))
        self.assertEqual(bodies[0], bodies[1])
        r = copy.deepcopy(source)
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": "1"}):
            size = budget.enforce_full_request_budget(r, "system")
        self.assertFalse(size["sendable"])
        self.assertTrue(any(b["retained_count"] for b in size["material_delivery"].values()))
        self.assertTrue(all(b["delivered_count"] == 0 for b in size["material_delivery"].values()))

    def test_real_counter_batches_deletions_and_final_body_is_checked(self):
        tokenizer = FakeTokenizer()
        provider = HttpChatProvider("http://unused", "fixture", "", tokenizer=tokenizer, max_output_tokens=12288)
        r = request(10, 4000)
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": "6500"}):
            result = budget.enforce_full_request_budget(r, "system", provider=provider)
        self.assertTrue(result["sendable"])
        self.assertLessEqual(result["tokens"], 6500)
        self.assertGreater(result["n_trim_stages"], 25)
        self.assertLess(tokenizer.full_calls, result["n_trim_stages"])
        self.assertEqual(result["tokens"], budget.measure_request(r, "system", provider=provider)["tokens"])
        self.assertIs(provider.tokenizer, tokenizer)
        self.assertEqual(provider.max_output_tokens, 12288)
        self.assertFalse(result["server_usage_verified"])


class TestNormalAssembly(HarnessTestCase):
    def test_published_feedback_reaches_single_two_three_and_actual_http_body(self):
        h = ORHarness(self.home)
        self.addCleanup(h.close)
        task = {"task_id": "delivery", "family": "routing", "text": "Keep the complete original capacity constraints."}
        context = h.build_prediction_context(task, "E")
        source = {"pairs": [provider_feedback_pair(material_pair(i), for_publication=True) for i in range(12)],
                  "n_pairs_available": 12, "observation_facts": [{"untouched": True}]}
        context.paired_feedback = copy.deepcopy(source)
        original = context.to_dict()
        for n, mode in ((n, mode) for n in (1, 2, 3) for mode in ("json_object", "json_schema")):
            with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": mode}):
                provider = HttpChatProvider("http://unused", "fixture", "", max_output_tokens=12288)
            refs = [CandidateRef(action_type="execute_strategy", solver="python", method={"name": str(i), "steps": ["model", "verify"]}) for i in range(n)]
            r = (build_strategy_outcome_request(context, refs[0], provider=provider) if n == 1
                 else build_joint_strategy_outcome_request(context, refs, provider=provider))
            body = provider.budget_payload(budget.strip_request_diagnostics(r), system_prompt_for_request(r))
            actual = json.loads(body["messages"][1]["content"])
            self.assertNotIn("request_size", actual)
            self.assertNotIn("request_diagnostics", actual)
            self.assertNotIn("provider_compaction", json.dumps(actual))
            restored = budget.resolve_joint_material(actual["prediction_context"], actual.get("shared_history") or {})
            self.assertEqual(len(restored["prediction_execution_pairs"]["pairs"]), 12)
            self.assertTrue(r["request_size"]["sendable"])
            self.assertEqual(context.to_dict(), original)
            self.assertEqual(body["max_tokens"], 12288)
            self.assertEqual(body["response_format"]["type"], mode if n > 1 else "json_object")


class TestLongRunningFeedback(HarnessTestCase):
    def test_window_projection_and_dynamic_feedback_stay_bounded_with_frozen_memory(self):
        from or_harness.world_model.episode_closeout import (
            CalibrationPolicy, calibration_window, build_paired_feedback,
            publish_paired_feedback, paired_feedback_for_context, select_paired_feedback,
        )
        h = ORHarness(self.home, induction_mode="frozen")
        self.addCleanup(h.close)
        initial_context = h.build_prediction_context({"task_id": "frozen", "family": "routing", "text": "fixed capacity"}, "E")
        frozen_input = copy.deepcopy(initial_context.to_dict())
        template = material_pair()
        previous, measurements, entity_counts, newest = 0, [], [], []
        prediction = SimpleNamespace(trace=SimpleNamespace(model_info={"benefit_convention": {
            "metric": template["benefit"]["metric"],
            "observation_rule_version": template["benefit"]["observation_rule_version"]}}))
        for count in (50, 100, 200, 500, 1000):
            with h.store.transaction():
                for i in range(previous, count):
                    h.store.put_closeout_registry(f"t{i:04d}", "E", closed_at=i + 1.,
                        terminal_state="completed", evaluation_ids=[f"ev{i:04d}"], published=True)
            previous = count
            window = calibration_window(h, CalibrationPolicy(window=50), readonly=True)
            self.assertEqual(len(window), 50)
            self.assertEqual(window[0]["task_id"], f"t{count-1:04d}")
            evaluations, rows = [], {}
            for index, episode in enumerate(window):
                row = copy.deepcopy(template)
                row.update(task_id=episode["task_id"], episode_id="E", evaluation_id=episode["evaluation_ids"][0],
                    prediction_id="p" + episode["task_id"][1:], model_identity="(unknown)")
                evaluation = SimpleNamespace(evaluation_id=row["evaluation_id"], prediction_id=row["prediction_id"],
                    task_id=row["task_id"], episode_id="E", created_at=episode["closed_at"], state="evaluated")
                evaluations.append(evaluation)
                rows[evaluation.evaluation_id] = row
            derived = {"window": window, "evaluations": evaluations, "by_id": {e.evaluation_id: (e, None) for e in evaluations}}
            original = copy.deepcopy(rows)
            with patch.object(h.strategy_predictions, "get", return_value=prediction), patch(
                    "or_harness.world_model.episode_closeout._paired_feedback_row", side_effect=lambda e, p: copy.deepcopy(rows[e.evaluation_id])):
                published = build_paired_feedback(h, derived=derived)
            self.assertEqual(rows, original)
            self.assertEqual(len(published["pairs"]), 50)
            self.assertEqual(len(published["observation_facts"]["rows"]), 50)
            publish_paired_feedback(h, published)
            loaded = paired_feedback_for_context(h, model_identity="(unknown)")
            selection = select_paired_feedback(loaded, candidate_methods=[template["method_planned"]], limit=12)
            self.assertEqual(len(selection["pairs"]), 12)
            sent = provider_paired_feedback(selection)
            self.assertEqual(provider_paired_feedback(sent), sent)
            self.assertEqual(rows, original)
            measurements.append(sorted(len(json.dumps(p)) for p in sent["pairs"])[6])
            r = {"prediction_context": {"prediction_execution_pairs": sent}}
            budget.deduplicate_joint_material(r)
            budget.resolve_joint_material(r["prediction_context"], r["shared_history"])
            entity_counts.append(len(r["shared_history"]))
            newest.append(max(p["task_id"] for p in sent["pairs"]))
            self.assertEqual(initial_context.to_dict(), frozen_input)
            self.assertEqual(h.bank.count(), 0)
            self.assertEqual(h.sbank.count(), 0)
        self.assertLess(max(measurements) - min(measurements), 32)
        self.assertEqual(len(set(entity_counts)), 1)
        self.assertEqual(len(set(newest)), 5)  # dynamic feedback advanced each time


if __name__ == "__main__":
    unittest.main()
