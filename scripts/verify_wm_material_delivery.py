#!/usr/bin/env python3
"""Offline paired material-delivery acceptance. Never calls model services.

prepare creates 36 explicitly synthetic pre-projection samples. run also
accepts owner-supplied JSON samples containing request or frozen context plus
candidates. A source root selects the baseline without changing runtime policy.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def synthetic_samples():
    from or_harness.world_model.contracts import (
        COST_SYSTEM_WINDOW_VERSION, R_OBSERVATION_VERSION, RETRIES_FUTURE_VERSION,
        FAITHFUL_G_CONVENTION,
    )
    from or_harness.strategy.evidence_views import provider_feedback_pair
    samples = []
    for family, problem_class in (("allocation", "milp"), ("routing", "network"),
                                  ("scheduling", "scheduling"), ("inventory", "lp")):
        for n in (1, 2, 3):
            for pressure, width in (("ample", 80), ("pressure", 1800), ("extreme", 4200)):
                sid = f"{family}-{n}-{pressure}"
                mechanism = ("Retain integer capacity, inspect the API response, verify the original constraints. "
                             * (width // 85 + 1))[:width]
                conditions = {"family": family, "problem_class": problem_class,
                    "structure": {"resource_coupling": .5, "temporal_coupling": .2},
                    "scope": "remaining_to_candidate_end", "window_coverage": "complete",
                    "retry_observation_rule_version": RETRIES_FUTURE_VERSION,
                    "solver_conditions": {"solver": "python", "config": {"time_limit": 60},
                        "constraints": {"interface_contract": mechanism}}}
                cases, pairs = [], []
                for i in range(12):
                    rule = {"checker": "original-constraint-check", "fingerprint": f"{sid}-check-{i}",
                        "conditions": {"capacity": i + 1, "integrality": True}}
                    event = {"event": "implementation_failure", "label": i % 2,
                        "predicted": .2, "brier": .04 if not i % 2 else .64,
                        "observation_rule_version": R_OBSERVATION_VERSION,
                        "label_basis": "complete candidate window", "evidence_refs": [f"ex{i}:check"]}
                    benefit = {**FAITHFUL_G_CONVENTION, "predicted": .8, "observed": 1,
                        "eligibility": "evaluable", "label_eligibility": "attributable",
                        "signed_error": .2, "acceptance_rule": rule,
                        "attribution": {"assessment": mechanism, "failure_source": "implementation"}}
                    raw = {"evaluation_id": f"ev-{sid}-{i}", "prediction_id": f"p-{sid}-{i}",
                        "task_id": f"past-{family}-{i}", "scope": "remaining_to_candidate_end",
                        "conditions": copy.deepcopy(conditions), "execution_policy": {"version": "wm-u-decision/2"},
                        "method_planned": {"name": "capacity model", "steps": [mechanism, f"verify row {i}"]},
                        "method_actual": {"name": "capacity model", "steps": [mechanism, f"verify row {i}"]},
                        "benefit": benefit, "g_observed_fact": {k: copy.deepcopy(benefit[k]) for k in
                            ("observed", "eligibility", "label_eligibility", "acceptance_rule")},
                        "cost_measured": {"output_tokens": {"predicted": 2000 + i, "actual": 4000 + i, "abs_error": 2000}},
                        "cost_log_ratio": {"output_tokens": .69},
                        "cost_observed_fact": {"observation_rule_version": COST_SYSTEM_WINDOW_VERSION,
                            "conditions": copy.deepcopy(conditions), "values": {"output_tokens": 4000 + i},
                            "dimension_observation_rule_versions": {"retries": RETRIES_FUTURE_VERSION}},
                        "execution_conditions": {"comparable": True,
                            "comparison_key": copy.deepcopy(conditions["solver_conditions"])},
                        "risk_predicted": [{"event": "implementation_failure", "probability": .2}],
                        "risk_actual": [event],
                        "implementation_observation": {"event": "implementation_failure", "label": i % 2,
                            "observation_rule_version": R_OBSERVATION_VERSION, "scope": "candidate_window",
                            "facts": [{"kind": "repair", "description": mechanism}],
                            "reason": "observed API validation", "evidence_refs": [f"ex{i}:check"]}}
                    pairs.append(provider_feedback_pair(raw, for_publication=True))
                    if i < 10:
                        cases.append({"execution_id": f"ex-{sid}-{i}", "evaluation_id": f"ev-{sid}-{i}",
                            "task_id": raw["task_id"], "work": {"steps": [mechanism, f"check boundary {i}"]},
                            "conditions": copy.deepcopy(conditions), "events": {"implementation_failure": {
                                "label": i % 2, "predicted": .2, "brier": event["brier"]}},
                            "solver_interface": "python", "evidence_status": "closed_pair"})
                views = []
                for c in range(n):
                    current = copy.deepcopy(cases)
                    for row in current:
                        row.update(grade="strict", similarity={"overall": .9 - c * .03})
                    selected_pairs = copy.deepcopy(pairs)
                    for p in selected_pairs:
                        p["relevance"] = "same_family" if c == 0 else "candidate_method_tokens"
                    hits = [{"layer": "execution_evidence", "evidence_id": f"ex-hit-{i}",
                             "identity": f"execution_evidence:ex-hit-{i}", "content": {"method": mechanism}}
                            for i in range(4)]
                    hits += [{"layer": "strategic_knowledge", "evidence_id": f"rule-{i}",
                        "identity": f"strategic_knowledge:rule-{i}", "version": 1,
                        "content": {"body": {"when": "bounded integer capacity", "do": mechanism,
                            "expect": "verified feasibility"}, "predicates": {"problem_class": problem_class},
                            "verification_state": "verified", "published": True, "evidence": [f"ex-rule-{i}"]}}
                        for i in range(3)]
                    views.append({"g_candidate_evidence": {"cases": copy.deepcopy(current), "selection": {"n_pool": 60, "n_condition_relevant": 10}},
                        "cost_evidence": {"cases": copy.deepcopy(current), "reference_coverage": {"strict": {"n_cases_available": 10}}},
                        "implementation_r_evidence": {"cases": copy.deepcopy(current), "selection": {"n_pool": 60, "n_condition_relevant": 10}},
                        "prediction_execution_pairs": {"pairs": selected_pairs, "n_pairs_available": 12},
                        "retrieval_evidence": {"hits": hits, "n_hits": len(hits), "channels_run": ["semantic"]},
                        "hplus_feedback": {"settled_examples": [{"receipt_ref": "hp0", "label": 1, "facts": mechanism}]}})
                common = {k: v for k, v in views[0].items() if all(v == other.get(k) for other in views[1:])}
                for v in views:
                    for k in common:
                        v.pop(k, None)
                context = {"joint_problem": {"text": f"Synthetic {family} task: allocate the original demands with integral capacity.",
                    "profile": {"family": family, "problem_class": problem_class}}, **common}
                candidates = [{"candidate_id": f"candidate_{i}", "candidate_digest": f"digest-{sid}-{i}",
                    "candidate": {"task_id": sid, "solver": "python", "method": {"name": f"method{i}", "steps": ["model", "verify"]}},
                    "benefit_convention": FAITHFUL_G_CONVENTION, "prediction_context": view} for i, view in enumerate(views)]
                request = {"prediction_protocol": "wm-so-joint/1" if n > 1 else "wm-so/1",
                    "prediction_context": context, "benefit_convention": FAITHFUL_G_CONVENTION}
                if n > 1:
                    request["candidates"] = candidates
                else:
                    request.update(candidate=candidates[0]["candidate"],
                        prediction_context={**context, **views[0]})
                samples.append({"sample_id": sid, "origin": "synthetic controlled stress; no Build81 production request",
                    "pressure": pressure, "request": request})
    # Keep difficult and missing-material cases in every comparison.
    samples[-1]["request"]["prediction_context"]["joint_problem"]["text"] += "core " * 70000
    last = samples[-2]["request"]
    for view in [last["prediction_context"], *[c["prediction_context"] for c in last.get("candidates", [])]]:
        for hit in (view.get("retrieval_evidence") or {}).get("hits") or []:
            if hit["layer"] == "strategic_knowledge":
                hit["content"]["body"]["do"] = "indivisible rule " * 24000
    empty = samples[0]["request"]["prediction_context"]
    for k in ("cost_evidence", "g_candidate_evidence", "implementation_r_evidence", "prediction_execution_pairs", "retrieval_evidence", "hplus_feedback"):
        empty.pop(k, None)
    return samples


def assemble(sample, provider):
    from or_harness.world_model import strategy_prediction as prediction
    from or_harness.world_model import request_budget as budget
    if "context" in sample:
        from or_harness.world_model.context import PredictionContext
        from or_harness.world_model.contracts import CandidateRef
        context = PredictionContext.from_dict(sample["context"])
        candidates = [CandidateRef.from_dict(c) for c in sample["candidates"]]
        def capture(request, *args, **kwargs):
            prediction._cap_displayed_pairs(request)
            for row in request.get("candidates") or []:
                prediction._cap_displayed_pairs({"prediction_context": row["prediction_context"]})
            return request
        unshared = []
        original_dedup = budget.deduplicate_joint_material
        def deduplicate(value):
            unshared.append(copy.deepcopy(value))
            return original_dedup(value)
        with patch.object(prediction, "_finalize_request_size", capture), patch.object(budget, "deduplicate_joint_material", deduplicate):
            request = (prediction.build_strategy_outcome_request(context, candidates[0], provider=provider)
                if len(candidates) == 1 else prediction.build_joint_strategy_outcome_request(context, candidates, provider=provider))
        before_sharing = unshared[0] if unshared else copy.deepcopy(request)
        prediction._cap_displayed_pairs(before_sharing)
        for row in before_sharing.get("candidates") or []:
            prediction._cap_displayed_pairs({"prediction_context": row["prediction_context"]})
    else:
        from or_harness.strategy.evidence_views import provider_paired_feedback
        request = copy.deepcopy(sample["request"])
        for _, view in budget._material_contexts(request):
            if "prediction_execution_pairs" in view:
                view["prediction_execution_pairs"] = provider_paired_feedback(view["prediction_execution_pairs"])
        before_sharing = copy.deepcopy(request)
    pre_share = len(encoded(provider.prepare_request(budget.strip_request_diagnostics(before_sharing))))
    if "shared_history" not in request and (request.get("candidates") or hasattr(budget, "_share_pair_fields")):
        budget.deduplicate_joint_material(request)
    request = provider.prepare_request(request)
    return request, pre_share


def pair_metrics(request, provider):
    """Actual serializations and complete-request counter differences.

    Shared values are counted once in the material union. Row text estimates
    and actual marginal request counts are explicitly different quantities.
    """
    from or_harness.world_model import request_budget as budget
    from or_harness.world_model.strategy_prediction import system_prompt_for_request
    table = request.get("shared_history") or {}
    blocks = [v["prediction_execution_pairs"] for _, v in budget._material_contexts(request) if "prediction_execution_pairs" in v]
    rows = [p for block in blocks for p in block.get("pairs") or []]
    material = {"blocks": blocks, "shared_history": {k: v for k, v in table.items() if v.get("signal") == "prediction_execution_pairs"}}
    without = copy.deepcopy(budget.strip_request_diagnostics(request))
    for _, view in budget._material_contexts(without):
        view.pop("prediction_execution_pairs", None)
    if "shared_history" in without:
        budget._prune_joint_material(without)
    prompt = system_prompt_for_request(request)
    complete = budget.measure_request(request, prompt, provider=provider)
    excluded = budget.measure_request(without, prompt, provider=provider)
    return {"row_chars": [len(encoded(p)) for p in rows],
        "row_text_tokens": [budget.measure_text(encoded(p), provider=provider)["tokens"] for p in rows],
        "row_token_scope": "serialized row text; referenced bodies excluded, never amortized",
        "rows": len(rows), "union_chars": len(encoded(material)),
        "union_scope": "physical blocks plus their shared entities once",
        "marginal_request_tokens": complete["tokens"] - excluded["tokens"],
        "marginal_basis": complete["basis"], "shared_entities": len(material["shared_history"])}


def run(args):
    from or_harness.world_model import request_budget as budget
    from or_harness.world_model.provider import HttpChatProvider
    from or_harness.world_model.strategy_prediction import system_prompt_for_request
    from or_harness.planning_runtime import PlanningRun, planning_run
    loaded_sources = {}
    for name in ("strategy.evidence_views", "world_model.request_budget", "world_model.context",
                 "world_model.provider", "world_model.strategy_prediction", "world_model.history_retrieval"):
        module = __import__("or_harness." + name, fromlist=["_"])
        path = Path(module.__file__).resolve()
        expected = (args.source_root / "src/or_harness" / (name.replace(".", "/") + ".py")).resolve()
        if path != expected:
            raise ValueError(f"unexpected imported source for {name}: {path}")
        loaded_sources[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    provider = HttpChatProvider("http://offline.invalid", "offline-verification", "", max_output_tokens=args.max_output_tokens)
    samples = json.loads(args.samples.read_text())
    samples = samples.get("samples", samples) if isinstance(samples, dict) else samples
    results = []
    if args.budget is not None:
        os.environ["OR_HARNESS_INPUT_BUDGET_TOKENS"] = str(args.budget)
    effective = budget.input_token_budget(provider=provider)
    if args.server_context_tokens is not None and effective["total_context_tokens"] > args.server_context_tokens:
        raise ValueError("input allowance plus output reservation exceeds the supplied server context limit")
    for sample in samples:
        start = time.perf_counter()
        request, pre_share = assemble(sample, provider)
        assembled_s = time.perf_counter() - start
        before = len(encoded(budget.strip_request_diagnostics(request)))
        pairs_before = pair_metrics(request, provider)
        now = time.monotonic()
        runtime = PlanningRun(now, now + 120, now + 480)
        with planning_run(runtime):
            start = time.perf_counter()
            size = budget.enforce_full_request_budget(request, system_prompt_for_request(request), provider=provider)
            trimming_s = time.perf_counter() - start
        sent = budget.strip_request_diagnostics(request)
        # Resolve every real shared reference; a dangling body is a hard failure.
        resolved = budget.resolve_joint_material(sent, sent.get("shared_history") or {})
        pairs_after = pair_metrics(request, provider)
        overlays = {}
        for cid in [c["candidate_id"] for c in request.get("candidates") or []] or ["shared"]:
            overlays[cid] = {kind: copy.deepcopy(size["material_delivery"].get(cid + ":" + kind,
                size["material_delivery"].get("shared:" + kind, {"selected_count": 0, "delivered_count": 0})))
                for kind in (*budget.SIGNAL_BLOCKS, "prediction_execution_pairs", "strategic_knowledge", "hplus_feedback")}
            if not size["sendable"]:
                for row in overlays[cid].values():
                    row["delivered_count"] = 0
        results.append({"sample_id": sample["sample_id"], "origin": sample.get("origin", "owner supplied"),
            "sample_sha256": digest(sample), "pressure": sample.get("pressure"),
            "candidate_count": len(request.get("candidates") or []) or 1,
            "before_sharing_chars": pre_share, "before_trimming_chars": before,
            "final_chars": len(encoded(sent)), "wire_sha256": digest(sent), "resolved_sha256": digest(resolved),
            "tokens": size["tokens"], "token_basis": size["token_basis"], "budget": size["bound_tokens"],
            "sendable": size["sendable"], "over_budget": size.get("over_budget"),
            "trims": size["n_trim_stages"], "delivery": size["material_delivery"],
            "candidate_delivery": overlays, "pairs_before": pairs_before, "pairs_after": pairs_after,
            "trimming": size["trimming"], "knowledge_floor": size.get("strategic_knowledge_floor"),
            "assembly_s": assembled_s, "trim_s": trimming_s, "performance": runtime.snapshot()})
        print(sample["sample_id"], "tokens", size["tokens"], "trims", size["n_trim_stages"], flush=True)
    args.output.write_text(json.dumps({"samples_sha256": digest(samples), "source_root": str(args.source_root),
        "group": args.group, "input_budget": effective, "results": results,
        "loaded_sources": loaded_sources,
        "server_context_limit_supplied": args.server_context_tokens,
        "source_sha256": {name: hashlib.sha256((args.source_root / "src/or_harness" / name).read_bytes()).hexdigest()
            for name in ("strategy/evidence_views.py", "world_model/request_budget.py", "world_model/context.py", "world_model/provider.py")}}, indent=2, ensure_ascii=False))


def distribution(values):
    values = sorted(values)
    return {"n": len(values), "p50": statistics.median(values) if values else None,
        "p90": values[max(0, math.ceil(.9 * len(values)) - 1)] if values else None}


def audit_pairs(args):
    from or_harness.strategy.evidence_views import provider_feedback_pair, provider_paired_feedback
    from or_harness.world_model import request_budget as budget
    from or_harness.world_model.provider import HttpChatProvider
    provider = HttpChatProvider("http://offline.invalid", "offline-verification", "", max_output_tokens=args.max_output_tokens)
    block = json.loads(args.samples.read_text())
    source = block["pairs"]
    original = copy.deepcopy(block)
    projected = [provider_feedback_pair(row) for row in source]
    measured = lambda rows: {"chars": distribution([len(encoded(r)) for r in rows]),
        "tokens": distribution([budget.measure_text(encoded(r), provider=provider)["tokens"] for r in rows])}
    twelve = provider_paired_feedback({**block, "pairs": source[:12]})
    twelve_original = copy.deepcopy(twelve["pairs"])
    request = {"prediction_protocol": "wm-so/1", "candidate": {"action_type": "execute_strategy", "solver": "python"},
        "prediction_context": {"joint_problem": {"text": "Offline paired projection audit"}, "prediction_execution_pairs": twelve}}
    before = pair_metrics(request, provider)
    if hasattr(budget, "_share_pair_fields"):
        budget.deduplicate_joint_material(request)
    after = pair_metrics(request, provider)
    resolved = budget.resolve_joint_material(request["prediction_context"], request.get("shared_history") or {})
    assert resolved["prediction_execution_pairs"]["pairs"] == twelve_original, "sharing changed paired facts"
    assert block == original, "provider projection modified the original published material"
    args.output.write_text(json.dumps({"source_sha256": digest(block), "source_rows": len(source),
        "raw_published": measured(source), "provider_rows_before_sharing": measured(projected),
        "twelve_before_sharing": before, "twelve_after_sharing": after,
        "token_basis": budget.measure_text("audit", provider=provider)["basis"],
        "token_scope": "row text estimates/counts and complete-request marginal counts reported separately; no amortization",
        "publication_unchanged": block == original}, indent=2, ensure_ascii=False))


def audit_r(args):
    from or_harness.world_model.history_retrieval import _r_case
    from or_harness.world_model.request_budget import measure_text
    source = json.loads(args.samples.read_text())
    original = copy.deepcopy(source)
    rows = [_r_case(row, similarity=row.get("similarity") or {}, relevance="same_technical_work") for row in source]
    assert original == source, "projection changed original R evidence"
    args.output.write_text(json.dumps({"source_sha256": digest(source), "source_rows": len(source),
        "case_chars": distribution([len(encoded(row)) for row in rows]),
        "case_text_tokens": distribution([measure_text(encoded(row))["tokens"] for row in rows]),
        "block_chars": len(encoded(rows)), "row_sha256": [digest(row) for row in rows],
        "source_unchanged": original == source, "token_basis": "labeled_conservative_estimate"}, indent=2))


def compare(args):
    groups = [json.loads(path.read_text()) for path in args.groups]
    identity = lambda group: [(r["sample_id"], r["sample_sha256"]) for r in group["results"]]
    if any(identity(group) != identity(groups[0]) for group in groups[1:]):
        raise ValueError("comparison requires identical samples in identical order")
    def summary(rows):
        kinds = ("g_candidate_evidence", "cost_evidence", "implementation_r_evidence",
                 "prediction_execution_pairs", "strategic_knowledge", "hplus_feedback")
        hits = [r for r in rows if any(v["strategic_knowledge"]["selected_count"] for v in r["candidate_delivery"].values())]
        return {"samples": len(rows), "sendable": sum(r["sendable"] for r in rows),
            "tokens": distribution([r["tokens"] for r in rows]),
            "trims": distribution([r["trims"] for r in rows]),
            "assembly_s": distribution([r["assembly_s"] for r in rows]),
            "trim_s": distribution([r["trim_s"] for r in rows]),
            "assembly_total_s": sum(r["assembly_s"] for r in rows), "trim_total_s": sum(r["trim_s"] for r in rows),
            "delivered_per_candidate": {k: distribution([v[k]["delivered_count"] for r in rows for v in r["candidate_delivery"].values()]) for k in kinds},
            "selected_per_candidate": {k: distribution([v[k]["selected_count"] for r in rows for v in r["candidate_delivery"].values()]) for k in kinds},
            "knowledge_hit_requests": len(hits), "knowledge_lost_requests": sum(
                not any(v["strategic_knowledge"]["delivered_count"] for v in r["candidate_delivery"].values()) for r in hits)}
    out = {g["group"]: {"all": summary(g["results"]),
        "pressure": summary([r for r in g["results"] if r["pressure"] != "ample"]),
        "by_pressure": {p: summary([r for r in g["results"] if r["pressure"] == p]) for p in ("ample", "pressure", "extreme")}}
        for g in groups}
    args.output.write_text(json.dumps({"samples_sha256": groups[0]["samples_sha256"], "groups": out,
        "scope": "paired offline fixed samples, never Build81 production results; unsendable samples remain with zero delivery"}, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "audit-pairs", "audit-r", "compare"))
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=12288)
    parser.add_argument("--server-context-tokens", type=int)
    parser.add_argument("--group", default="D")
    parser.add_argument("--groups", type=Path, nargs="+")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root / "src"))
    if args.command == "prepare":
        args.output.write_text(json.dumps({"origin": "synthetic controlled fixtures", "samples": synthetic_samples()}, ensure_ascii=False))
    elif args.command == "compare":
        if not args.groups:
            parser.error("compare requires --groups")
        compare(args)
    elif args.samples is None:
        parser.error(f"{args.command} requires --samples")
    elif args.command == "audit-pairs":
        audit_pairs(args)
    elif args.command == "audit-r":
        audit_r(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
