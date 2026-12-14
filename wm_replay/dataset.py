"""Recover frozen conditions and candidate identities; keep truth outside inputs."""
from collections import defaultdict
import random

from or_harness.world_model.conditions import digest as framework_digest, get_value, read_snapshot
from or_harness.world_model.contracts import CandidateRef, StrategyOutcomePrediction
from or_harness.world_model.episode_closeout import StrategyPredictionEvaluation, _paired_feedback_row
from or_harness.world_model.conditional_history import _metrics
from .common import digest, finite


def label_record(evaluation, prediction, closeout):
    reasons = []
    if not evaluation or not closeout or not closeout.get("published"):
        return {"values": {}, "reason": ["unobserved_or_unclosed"]}
    p = StrategyOutcomePrediction.from_dict(prediction)
    e = StrategyPredictionEvaluation.from_dict(evaluation)
    ids = closeout["evaluation_ids"]
    if isinstance(ids, str):
        import json
        ids = json.loads(ids)
    valid = (e.prediction_id == p.prediction_id and e.task_id == p.candidate.task_id
             and str(e.episode_id or "") == str(p.candidate.episode_id or "")
             and e.evaluation_id in ids and e.scope == p.candidate.scope and e.state == "evaluated")
    if not valid:
        return {"values": {}, "reason": ["evaluation_binding_or_state_invalid"]}
    pair = _paired_feedback_row(e, p)
    if not pair:
        return {"values": {}, "reason": ["no_bound_execution_window"]}
    values = {k: a for k, (a, _, _) in _metrics(pair).items() if k != "C.normalized"}
    for field in ("G", "C.output_tokens", "C.remaining_latency_s", "C.tool_calls", "C.retries"):
        if field not in values:
            reasons.append(field + ": current-version complete observation unavailable")
    return {"values": values, "evaluation_id": e.evaluation_id, "reason": reasons}


def extract(source, *, tasks=(), families=(), solvers=(), since=None, until=None, limit=None, seed=0,
            first_only=True):
    decisions = {a["action_id"]: a for a in source.actions if
                 a.get("action_type") == "select_strategy" and (a.get("params") or {}).get("kind") == "plan_next"}
    grouped = defaultdict(list)
    for p in source.predictions.values():
        info = (p.get("trace") or {}).get("model_info") or {}
        grouped[info.get("decision_action_id")].append(p)
    first = {}
    for aid in grouped:
        action = decisions.get(aid)
        if action and finite(action.get("started_at")) and all(p.get("status")=="valid" for p in grouped[aid]):
            key = action["task_id"]
            first[key] = min(first.get(key, action["started_at"]), action["started_at"])
    out = []
    for aid, predictions in sorted(grouped.items(), key=lambda i: i[0] or ""):
        action = decisions.get(aid)
        if not action:
            continue
        sample, missing = {"decision_id": aid, "task_id": action["task_id"],
                           "episode_id": action.get("episode_id")}, []
        started = action.get("started_at")
        if not finite(started):
            missing.append("decision_start_unavailable")
        if first_only and started != first.get(action["task_id"]):
            continue
        if not first_only and started != first.get(action["task_id"]):
            missing.append("replan_solving_context_not_supported")
        cids = {(p["trace"].get("model_info") or {}).get("prediction_context_id") for p in predictions}
        context = source.contexts.get(next(iter(cids))) if len(cids) == 1 else None
        snapshot = None
        if context:
            ref = context.get("snapshot_id") or (context.get("conditions") or {}).get("snapshot_id")
            try:
                snapshot = read_snapshot(source, ref)
            except (ValueError, KeyError, RuntimeError) as exc:
                missing.append("frozen_conditions_unreadable:" + type(exc).__name__)
        if snapshot is None:
            missing.append("solving_context_unrecoverable")
        task, constraints, boundary = None, None, None
        if snapshot:
            problem = snapshot.problem_state
            task = problem.get("task_input") or problem.get("task_payload")
            if not task and context.get("problem_ref"):
                joint = get_value(source, context["problem_ref"])
                task = joint.get("task_payload")
            if not task:
                missing.append("original_task_unrecoverable")
            boundary = snapshot.created_at
            if not finite(boundary) or not finite(started) or boundary > started:
                # The planning root may be frozen just after ActionLog started.
                # A source root id linked by the decision proves this ordering.
                pre = action.get("pre_snapshot_id")
                if not (finite(boundary) and pre == snapshot.snapshot_id and
                        all(p["trace"]["created_at"] >= boundary for p in predictions)):
                    missing.append("information_cutoff_unproven")
            constraints = snapshot.harness_state.get("tool_config")
            if not isinstance(constraints, dict):
                constraints = None
                missing.append("execution_constraints_unrecoverable")
            if snapshot.hypothetical:
                missing.append("hypothetical_decision")
        items = []
        prediction_ids = set()
        for raw in predictions:
            p = StrategyOutcomePrediction.from_dict(raw)
            info = p.trace.model_info or {}
            cid = info.get("candidate_id")
            expected = info.get("candidate_digest") or framework_digest(p.candidate.to_dict())
            if expected != framework_digest(p.candidate.to_dict()):
                missing.append("candidate_digest_mismatch")
            if p.candidate.task_id != sample["task_id"] or p.candidate.episode_id != sample["episode_id"]:
                missing.append("candidate_task_episode_mismatch")
            prediction_ids.add(p.prediction_id)
            evaluations = [e for e in source.evaluations.values() if e.get("prediction_id") == p.prediction_id]
            evaluations.sort(key=lambda e: (e.get("created_at", 0), e["evaluation_id"]))
            evaluation = evaluations[-1] if evaluations else None
            close = source.closeouts.get((sample["task_id"], str(sample["episode_id"] or "")))
            items.append({"candidate_id": cid, "candidate_digest": expected, "candidate": p.candidate.to_dict(),
                          "prediction_id": p.prediction_id, "original_prediction": raw,
                          "execution_policy": info.get("execution_policy"),
                          "labels": label_record(evaluation, raw, close),
                          "evaluation": evaluation})
        decision_items = (action.get("outcome") or {}).get("candidates") or []
        recorded_ids = {row.get("prediction_id") for row in decision_items}
        if not recorded_ids or recorded_ids != prediction_ids:
            missing.append("complete_candidate_set_unproven")
        order = {r.get("prediction_id"): i for i, r in enumerate(decision_items)}
        items.sort(key=lambda item: order.get(item["prediction_id"], len(order)))
        if len(items) == 1 and items[0]["candidate_id"] is None:
            items[0]["candidate_id"] = "candidate_0"
        if any(item["candidate_id"] != "candidate_" + str(i) for i, item in enumerate(items)):
            missing.append("candidate_order_or_identity_unrecoverable")
        policies = [item["execution_policy"] for item in items]
        if not all(policies) or any(policy != policies[0] for policy in policies):
            missing.append("frozen_execution_policy_unrecoverable")
        declared_constraints = [(i["original_prediction"]["trace"].get("model_info") or {}).get("g_execution_conditions", {}).get("constraints")
                                for i in items]
        if declared_constraints and all(isinstance(v, dict) for v in declared_constraints):
            if any(v != declared_constraints[0] for v in declared_constraints):
                missing.append("candidate_execution_conditions_conflict")
            constraints = {**(constraints or {}), **declared_constraints[0]}
            missing = [r for r in missing if r != "execution_constraints_unrecoverable"]
            clocks = [(i["original_prediction"]["trace"].get("model_info") or {}).get("risk_conditions", {}).get("host_wall_clock")
                      for i in items]
            if all(c == clocks[0] for c in clocks):
                constraints["host_wall_clock"] = clocks[0]
        if constraints is not None and policies and policies[0]:
            constraints = {**constraints, "candidate_execution_policy": policies[0]}
        if tasks and sample["task_id"] not in tasks:
            continue
        if families and (task or {}).get("family") not in families:
            continue
        if solvers and not any(i["candidate"].get("solver") in solvers for i in items):
            continue
        if since is not None and (boundary is None or boundary < since):
            continue
        if until is not None and (boundary is None or boundary >= until):
            continue
        sample.update(version="wm-replay-sample/1", sample_id=digest([source.identity, aid])[:24],
                      asset_id=source.identity, decision_ts=started, cutoff=boundary,
                      context_id=next(iter(cids)) if len(cids) == 1 else None,
                      snapshot_id=snapshot.snapshot_id if snapshot else None, task=task,
                      snapshot=snapshot.to_dict() if snapshot else None, execution_constraints=constraints,
                      candidates=items, selected_prediction_id=(action.get("outcome") or {}).get("selected_prediction_id"),
                      u_limits=(action.get("params") or {}).get("limits"),
                      recovery="eligible" if not missing else "excluded",
                      missing=sorted(set(missing)),
                      split="evaluation" if int(digest([seed, sample["task_id"]])[:8], 16) % 5 == 0 else "development")
        out.append(sample)
    random.Random(seed).shuffle(out)
    return out[:limit] if limit is not None else out


def validate(sample):
    errors = list(sample.get("missing") or [])
    if sample.get("recovery") != "eligible":
        errors.append("sample_excluded")
    if not finite(sample.get("cutoff")):
        errors.append("invalid_cutoff")
    for i, item in enumerate(sample.get("candidates") or []):
        if item["candidate_digest"] != framework_digest(CandidateRef.from_dict(item["candidate"]).to_dict()):
            errors.append("candidate_digest_mismatch")
        if item["candidate_id"] != f"candidate_{i}":
            errors.append("candidate_identity_mismatch")
        if item["candidate"].get("task_id") != sample["task_id"]:
            errors.append("candidate_task_mismatch")
    if not sample.get("candidates"):
        errors.append("no_candidates")
    return sorted(set(errors))


def verify_against_source(samples, source):
    """Dataset edits may select samples/splits, never rewrite frozen controls or truth."""
    authoritative={s["sample_id"]:s for s in extract(source,first_only=False)}
    seen=set()
    for sample in samples:
        identity=sample["sample_id"]
        if identity in seen:
            raise ValueError("duplicate dataset sample: "+identity)
        seen.add(identity)
        expected=authoritative.get(identity)
        fields=lambda value:{k:v for k,v in value.items() if k!="split"}
        if expected is None or digest(fields(expected))!=digest(fields(sample)):
            raise ValueError("dataset sample does not match the source's frozen records: "+identity)
