"""Cost history ranking and delivery using frozen, model-free fixtures."""
import copy
import os
import unittest
from unittest.mock import patch

from test_stage_e_history_retrieval import _candidate, _context, _c_evaluation, _history, _pair, _pool_row
from or_harness.world_model import request_budget as budget
from or_harness.world_model.execution_policy import configured_policy, policy_key
from or_harness.world_model.history_retrieval import (
    _cover_cost_interfaces, _evaluation_pair_index, _method_digest, add_numerical_anchor_aux,
    local_cost_anchor_aux, select_c_history_evidence,
)


def row(name, solver, *, family="assignment", method=0.75, values=None):
    evaluation = _c_evaluation(name, solver=solver, family=family, values=values or {"tool_calls": 8})
    item = _pool_row("ex-" + name, task_id=name, evaluation=evaluation, solver=solver, method=method)
    return item


class TestCandidateCostHistory(unittest.TestCase):
    def test_same_interface_survives_cross_interface_volume_and_aliases(self):
        local = row("highs", "highs", family="other", method=0.35)
        remote = [row(str(i), "ortools", values={"tool_calls": i, "output_tokens": 500}) for i in range(12)]
        candidate = _candidate(solver="highspy")
        history = _history([*remote, local], candidate=candidate)
        audit = {}
        block = select_c_history_evidence(history, context=_context(), candidate=candidate, limit=2, diagnostics=audit)
        self.assertEqual(block["cases"][0]["evaluation_id"], "highs")
        self.assertEqual(block["cases"][0]["differences"], ["family other vs assignment"])
        self.assertEqual(len(block["cases"]), 2)
        self.assertEqual(block["cases"][1]["work"]["interfaces"], ["ortools"])
        self.assertEqual(audit["same_interface_available"], 1)
        self.assertEqual(len(audit["display_omitted"]), 11)

        cp = _candidate(solver="ortools")
        self.assertTrue(all(case["grade"] == "strict" for case in select_c_history_evidence(
            history, context=_context(), candidate=cp, limit=2)["cases"]))
        mixed = copy.deepcopy(remote[0])
        mixed["evaluation"]["cost"]["actual_solving_conditions"].append({"solver": "highs"})
        case, = select_c_history_evidence(_history([mixed]), context=_context(), candidate=cp)["cases"]
        self.assertEqual(case["grade"], "broader_reference")
        self.assertEqual(case["work"]["interfaces"], ["highs", "ortools"])

    def test_candidate_method_reorders_same_interface_without_forcing_divergence(self):
        left = _candidate({"name": "enumeration", "steps": ["enumerate alternatives"]})
        right = _candidate({"name": "substitution", "steps": ["eliminate redundant variables"]})
        rows = [row("enum", "highs", method=.9), row("subst", "highs", method=.4)]
        rows[0]["similarity"]["by_view"]["candidate:1"] = .4
        rows[1]["similarity"]["by_view"]["candidate:1"] = .9
        history = _history(rows, candidate=left)
        history["candidate_views"].append({"view": "candidate:1", "method_digest": _method_digest(right.method)})
        for candidate, expected in ((left, "enum"), (right, "subst"), (copy.deepcopy(left), "enum")):
            case, = select_c_history_evidence(history, context=_context(), candidate=candidate, limit=1)["cases"]
            self.assertEqual(case["evaluation_id"], expected)

    def test_shared_pool_reserves_only_admitted_observed_compatible_interfaces(self):
        policy = configured_policy()
        bank = [row("cp-" + str(i), "ortools") for i in range(3)]
        bank.extend([row("highs", "highspy"), row("scip", "pyscipopt")])
        pairs = []
        for item in bank:
            pair = _pair(item["evaluation"]["evaluation_id"], cost_values={"tool_calls": 7})
            pair["execution_ids"] = [item["execution_id"]]
            pair["execution_policy"] = policy
            conditions = pair["cost_observed_fact"]["conditions"]
            conditions["actual_solving_conditions"] = [{"solver": item["solver_interface"]}]
            if item["solver_interface"] == "pyscipopt":
                conditions["window_coverage"] = "partial"
            pairs.append(pair)
        pool, diversify, audit = _cover_cost_interfaces(
            bank, bank[:2], _evaluation_pair_index(pairs),
            [_candidate(solver=s) for s in ("ortools", "highs", "scip")],
            {"pool_size": 2, "max_task_attempts": 1}, policy_key(policy))
        self.assertEqual({r["solver_interface"] for r in pool}, {"ortools", "highspy"})
        self.assertEqual(diversify["n_distinct_tasks"], 2)
        self.assertEqual(audit["scip"]["admitted"], 0)
        self.assertEqual(audit["highs"], {"admitted": 1, "pool": 1, "omitted_by_pool": 0})

    def test_shared_facts_keep_local_grades_and_delivery_recomputes_anchors(self):
        candidate_0 = _candidate(solver="highspy")
        candidate_1 = _candidate(solver="ortools")
        history = _history([row("lp", "highs"), row("cp", "ortools", values={"output_tokens": 900}),
                            row("lp", "highs")], candidate=candidate_0)
        items, audit = [], {}
        for cid, candidate in (("c0", candidate_0), ("c1", candidate_1)):
            block = select_c_history_evidence(history, context=_context(), candidate=candidate,
                                               diagnostics=audit.setdefault(cid, {}))
            add_numerical_anchor_aux(block, None)
            self.assertEqual(len(block["cases"]), 2)
            items.append({"candidate_id": cid, "candidate": {"solver": candidate.solver},
                          "prediction_context": {"cost_evidence": block}})
        request = {"prediction_protocol": "wm-so-joint/1", "prediction_context": {},
                   "candidates": items, "request_diagnostics": {"cost_history": audit}}
        budget.deduplicate_joint_material(request)
        self.assertEqual(sum(fact["signal"] == "cost_evidence" and fact["field"] == "cases"
                             for fact in request["shared_history"].values()), 2)
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": "100000"}):
            full = budget.enforce_full_request_budget(copy.deepcopy(request), "system")
        size = full["cost_history"]
        self.assertEqual(size["candidate_case_overlap"][0]["jaccard"], 1)
        self.assertEqual(size["candidates"]["c0"]["same_interface_included"], 1)
        self.assertEqual(size["candidates"]["c1"]["strict_included"], 1)
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": str(full["tokens"] - 20)}):
            fit = budget.enforce_full_request_budget(request, "system")
        self.assertTrue(fit["sendable"])
        self.assertTrue(any(a["material_omission"]["budget_trimmed"]
                            for a in fit["cost_history"]["candidates"].values()))
        for item in request["candidates"]:
            block = budget.resolve_joint_material(item["prediction_context"], request["shared_history"])["cost_evidence"]
            self.assertEqual(block["numerical_anchor_aux"], local_cost_anchor_aux(block))
            for case in block["cases"]:
                self.assertEqual(case["grade"] == "strict", case["evaluation_id"] ==
                                 ("lp" if item["candidate_id"] == "c0" else "cp"))
        self.assertNotIn("request_diagnostics", budget.strip_request_diagnostics(request))

    def test_anchor_dimensions_exclude_missing_and_incompatible_windows(self):
        candidate = _candidate()
        history = _history([row("lp", "highs"), row("cp", "ortools", values={"output_tokens": 900})])
        block = select_c_history_evidence(history, candidate=candidate, context=_context())
        block["cases"].extend([copy.deepcopy(block["cases"][0]), {
            **block["cases"][0], "evaluation_id": "old", "execution_policy_compatible": False,
            "grade": "broader_reference", "cost": {"tool_calls": 700}}])
        anchors = local_cost_anchor_aux(block)["by_comparability"]
        self.assertEqual(anchors["strict"], {"tool_calls": {"n_observations": 1, "mean": 8}})
        self.assertEqual(anchors["broader_reference"], {"output_tokens": {"n_observations": 1, "mean": 900}})
