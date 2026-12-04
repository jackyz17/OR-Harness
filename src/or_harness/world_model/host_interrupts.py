"""Sourced host stops in the ActionLog, not a second execution state machine."""
from __future__ import annotations

import copy
import time

from or_harness.world_model.conditions import digest
from or_harness.world_model.implementation_facts import timestamp

CAUSES = ("wall_clock_timeout", "oom", "cancelled", "environment_failure", "unknown")
PHASES = ("implementation", "pre_execute", "execution", "technical_verification", "planning", "other", "unknown")


def wall_clock_condition(value, *, at=None):
    """Freeze host-supplied deadlines; no environment/default wall limits."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("wall_clock must be a JSON object")
    at = time.time() if at is None else at
    deadline = timestamp(value.get("candidate_deadline_at"))
    task_end = timestamp(value.get("task_deadline_at"))
    reserve = timestamp(value.get("close_reserve_s", 0))
    if deadline is None or reserve is None or (value.get("task_deadline_at") is not None and task_end is None):
        raise ValueError("wall_clock requires a finite candidate_deadline_at and valid optional task deadline/reserve")
    if value.get("scope") not in ("candidate", "host_solve_round") or not str(value.get("source") or "").strip():
        raise ValueError("wall_clock requires its actual scope and source")
    if value.get("host_round") is not None and (type(value["host_round"]) is not int or value["host_round"] < 1):
        raise ValueError("wall_clock.host_round must be a positive integer")
    limit = min(deadline, task_end - reserve) if task_end is not None else deadline
    return {"candidate_deadline_at": deadline, "task_deadline_at": task_end,
            "close_reserve_s": reserve, "candidate_wall_s": max(0., limit - at),
            "remaining_task_wall_s": max(0., task_end - at) if task_end is not None else None,
            "scope": value["scope"], "source": str(value["source"]), "observed_at": at,
            "limiting_budget": "remaining_task_after_close_reserve" if task_end is not None and task_end - reserve < deadline else value["scope"],
            "host_round": value.get("host_round")}


def interrupt_actions(actions, *, prediction_id=None, cutoff=None):
    return [a for a in actions if a.action_type == "host_interrupt" and a.source != "hypothetical"
            and a.ended_at is not None and (cutoff is None or a.ended_at <= cutoff)
            and (a.outcome or {}).get("host_interrupt")
            and (prediction_id is None or a.outcome["host_interrupt"].get("prediction_id") == prediction_id)]


def _method_identity(method):
    from or_harness.core.schema import normalize_method
    value = normalize_method(method) or {}
    # Descriptive annotations cannot buy another candidate Attempt. Other
    # typed extras, steps and fallback retain same_method's structural rules.
    if "extra" in value:
        value["extra"] = {k: v for k, v in value["extra"].items()
                          if k not in ("description", "notes", "rationale", "summary")}
    return value


def same_candidate(left, right):
    from or_harness.adapters.solver import canonical_solver_interface
    from or_harness.world_model.execution_policy import same_method
    a, b = _method_identity(left.method), _method_identity(right.method)
    return (canonical_solver_interface(left.solver) == canonical_solver_interface(right.solver)
            and left.config == right.config and left.scope == right.scope
            # A shortened/label-only proposal does not prove a new strategy.
            # Reuse the permission rule's supplied-substance comparison.
            and same_method(a, b))


def timed_out_candidates(harness, task_id, problem_digest):
    """Task-wide structural exclusions, derived only from real attributed stops."""
    from or_harness.world_model.contracts import CandidateRef
    found = []
    for action in interrupt_actions(harness.actions.query(task_id=task_id)):
        fact = action.outcome["host_interrupt"]
        if (fact["cause"] == "wall_clock_timeout" and fact.get("candidate")
                and fact.get("problem_identity_digest") == problem_digest):
            found.append((CandidateRef.from_dict(fact["candidate"]), action.action_id))
    return found


def assert_not_interrupted(harness, prediction):
    from or_harness.world_model.implementation_facts import episode_actions
    if interrupt_actions(episode_actions(harness, prediction.candidate.task_id,
                         prediction.candidate.episode_id), prediction_id=prediction.prediction_id):
        raise ValueError("candidate was terminated by the host; obtain a new plan-next selection")
    if any(same_candidate(prediction.candidate, candidate) for candidate, _ in timed_out_candidates(
            harness, prediction.candidate.task_id, prediction.trace.model_info.get("problem_identity_digest"))):
        raise ValueError("candidate identity was terminated by host wall-clock timeout; choose a materially different candidate")


def _active_selection(harness, task_id, episode_id, report, actions):
    from or_harness.world_model.implementation_facts import choices, implementation_window, episode_execution_records
    records = episode_execution_records(harness, actions)
    selected = []
    for choice in choices(actions):
        if choice.source == "hypothetical" or choice.started_at > report["occurred_at"]:
            continue
        prediction = harness.strategy_predictions.get(choice.outcome.get("prediction_id"))
        if prediction is None:
            continue
        decision = harness.actions.get(choice.parent_action_id) if choice.parent_action_id else None
        if decision is None or decision.action_id != prediction.trace.model_info.get("decision_action_id"):
            continue
        try:
            harness._scored_decision(prediction, action_id=decision.outcome.get("adopted_by_action_id"))
        except ValueError:
            continue  # A manual/unscored choice cannot establish candidate ownership.
        window = implementation_window(prediction, actions, records)
        if window["end"] is None or window["end"] > report["stopped_at"]:
            selected.append((choice, prediction))
    for key, index, get_id in (("selection_action_id", 0, lambda a: a.action_id),
                              ("prediction_id", 1, lambda p: p.prediction_id)):
        if report.get(key):
            supplied = harness.actions.get(report[key]) if index == 0 else harness.strategy_predictions.get(report[key])
            owner = supplied if index == 0 else getattr(supplied, "candidate", None)
            if owner is None or owner.task_id != task_id or owner.episode_id != episode_id:
                raise ValueError("interrupt reference does not belong to this task: " + key)
            selected = [(a, p) for a, p in selected if get_id((a, p)[index]) == report[key]]
    if report["phase"] in ("planning", "other") or report["phase"] == "unknown" and not (
            report.get("selection_action_id") or report.get("prediction_id")):
        return None, None
    if len(selected) > 1:
        raise ValueError("host stop has ambiguous open candidate attribution; supply the actual selection")
    return selected[0] if selected else (None, None)


def _settle_running(harness, action, fact):
    """A real dispatch gets an honest stopped receipt; an unused reservation does not."""
    from or_harness.core.schema import CostVector, ExecutionRecord, ProblemProfile
    dispatched = bool(action.params.get("formal_execution_started_at"))
    record = None
    if dispatched:
        snapshot = harness.get_snapshot(action.pre_snapshot_id) if action.pre_snapshot_id else None
        profile = (snapshot.problem_state or {}).get("profile") if snapshot else None
        if not profile:
            raise ValueError("real interrupted Execute has no frozen profile; cannot invent an execution identity")
        cost = copy.deepcopy(action.cost) if action.cost is not None else CostVector(measured=set())
        if "latency_s" not in cost.measured_dims():
            cost.latency_s = fact["stopped_at"] - action.started_at
            cost.mark_measured("latency_s")
        record = ExecutionRecord(execution_id=ExecutionRecord.new_id(), task_id=action.task_id,
            strategy_id=action.params["strategy_id"], profile_snapshot=ProblemProfile.from_dict(profile),
            solver={"name": action.params.get("solver")}, quality={"status": "timeout" if
                fact["cause"] == "wall_clock_timeout" else "cancelled", "feasible": None}, cost=cost,
            action_id=action.action_id, method_planned=copy.deepcopy(action.params.get("method_planned")),
            execution_features={"executed": None, "prediction_id": action.params.get("prediction_id"),
                "host_interrupt": copy.deepcopy(fact), "result_observation": "unobservable after confirmed process stop",
                "artifacts": copy.deepcopy(action.params.get("artifacts") or {}),
                "cost_provenance": {d: {"source": "host_stop_clock" if d == "latency_s" else "existing_action_ledger"}
                                    for d in cost.measured_dims()}}, source="executed")
        frozen_task = (snapshot.problem_state or {}).get("task_input") or {}
        if frozen_task.get("task_id") == action.task_id:
            record.task_text_digest = harness.capture_task_text(frozen_task)
        if action.params.get("input_resources"):
            record.execution_features["input_resources"] = copy.deepcopy(action.params["input_resources"])
        harness.bank.stage_pending(record)
    ended = harness.actions.end_action(action.action_id,
        status="timeout" if fact["cause"] == "wall_clock_timeout" else "cancelled",
        outcome={**action.outcome, "interrupted": True, "host_interrupt_id": fact["interrupt_id"],
                 "reason": fact["reason"], "result": "unobservable"}, ended_at=fact["stopped_at"],
        linked_execution_id=record.execution_id if record else None,
        rollup="reference" if record else action.rollup)
    if not dispatched:
        pid = action.params.get("prediction_id")
        if pid:
            harness._release_prediction_claim(pid, action.action_id, reason="host confirmed undispatched reservation stopped")
    return {"action_id": ended.action_id, "execution_id": record.execution_id if record else None,
            "shape": "dispatched_execute_stopped" if dispatched else "undispatched_reservation_released"}


def _existing_receipt(harness, action, attempted_execution_id):
    """Recover the actual stage/link crash gap by its unique frozen PRE id."""
    if action.linked_execution_id:
        return harness.bank.get_pending(action.linked_execution_id) or harness.bank.get(action.linked_execution_id)
    candidates = harness.bank.pending(task_id=action.task_id)
    supplied = (harness.bank.get_pending(attempted_execution_id) or harness.bank.get(attempted_execution_id)) if attempted_execution_id else None
    if supplied and all(r.execution_id != supplied.execution_id for r in candidates):
        candidates.append(supplied)
    matches = [r for r in candidates if r.source == "executed" and action.pre_snapshot_id
               and r.execution_features.get("preconditions_id") == action.pre_snapshot_id
               and r.execution_features.get("prediction_id") == action.params.get("prediction_id")]
    if len(matches) > 1:
        raise ValueError("more than one staged receipt claims this Execute's frozen preconditions")
    return matches[0] if matches else None


def record_candidate_interrupt(harness, task_id, episode_id, *, interrupt_id, reason, report,
                               attempted_execution_id=None, cost=None, cancelled=False):
    from or_harness.world_model.actions import ActionRecord
    from or_harness.world_model.implementation_facts import episode_actions
    if not str(task_id).strip() or not str(reason).strip():
        raise ValueError("host interrupt requires task_id and the actual reason")
    if not isinstance(interrupt_id, str) or not interrupt_id.strip() or len(interrupt_id) > 300:
        raise ValueError("candidate session stop requires a stable interrupt_id (at most 300 characters)")
    if not isinstance(report, dict) or report.get("process_stopped") is not True:
        raise ValueError("candidate stop requires a host report confirming process_stopped=true")
    report = copy.deepcopy(report)
    for name in ("occurred_at", "stopped_at", "elapsed_s"):
        report[name] = timestamp(report.get(name))
        if report[name] is None:
            raise ValueError("host interrupt requires finite nonnegative " + name)
    if report["stopped_at"] < report["occurred_at"]:
        raise ValueError("process stop cannot precede the actual interrupt")
    if report.get("cause") not in CAUSES or report.get("phase") not in PHASES:
        raise ValueError("host interrupt requires an explicit cause and phase; exit code alone is not a cause")
    if type(report.get("host_round")) is not int or report["host_round"] < 1:
        raise ValueError("host interrupt requires its positive host_round (not a candidate/Execute counter)")
    for key in ("wall_budget_s", "remaining_task_wall_s"):
        if report.get(key) is not None and timestamp(report[key]) is None:
            raise ValueError(key + " must be finite and nonnegative or unknown")
    if report["cause"] == "wall_clock_timeout" and not report.get("wall_budget_s"):
        raise ValueError("wall-clock timeout requires the actually applicable wall_budget_s")
    if report["cause"] == "wall_clock_timeout" and report.get("budget_scope") not in ("candidate", "host_solve_round", "task_remaining"):
        raise ValueError("wall-clock timeout requires its actual budget_scope")
    if (not str(report.get("observer") or "").strip() or not isinstance(report.get("evidence_refs"), list)
            or not report["evidence_refs"] or any(not isinstance(ref, str) or not ref.strip() for ref in report["evidence_refs"])):
        raise ValueError("host interrupt requires observer provenance and evidence_refs")
    if cost and not str(report.get("cost_source") or "").strip():
        raise ValueError("observed stop costs require cost_source; they reference existing spend, not an increment")
    cost_vector = harness._cost_from_dict(cost)
    if cost_vector is not None and any(timestamp(v) is None for v in cost.values()):
        raise ValueError("interrupt costs must be finite and nonnegative")
    fingerprint = digest([task_id, episode_id, interrupt_id, reason, report, attempted_execution_id, cost, bool(cancelled)])
    action_id = "ac_host_" + digest(interrupt_id)[:32]
    with harness.store.transaction():
        existing = harness.actions.get(action_id)
        if existing:
            if existing.params.get("fingerprint") != fingerprint:
                raise ValueError("interrupt_id already records different host facts")
            return {**copy.deepcopy(existing.outcome["result"]), "already_recorded": True}
        actions = episode_actions(harness, task_id, episode_id)
        choice, prediction = _active_selection(harness, task_id, episode_id, report, actions)
        if report.get("execute_action_id"):
            execute = harness.actions.get(report["execute_action_id"])
            if (not execute or execute.action_type != "execute_strategy" or execute.source == "hypothetical"
                    or execute.task_id != task_id or execute.episode_id != episode_id
                    or execute.started_at > report["stopped_at"]
                    or prediction and execute.params.get("prediction_id") != prediction.prediction_id):
                raise ValueError("execute_action_id does not identify the actual stopped Execute in this candidate/episode")
        fact = {**report, "interrupt_id": interrupt_id, "reason": str(reason), "cancelled": bool(cancelled),
                "task_id": task_id, "episode_id": episode_id,
                "selection_action_id": choice.action_id if choice else None,
                "prediction_id": prediction.prediction_id if prediction else None,
                "candidate": prediction.candidate.to_dict() if prediction else None,
                "problem_identity_digest": prediction.trace.model_info.get("problem_identity_digest") if prediction else None,
                "attribution": "open_selected_candidate" if choice else "no_open_candidate_confirmed",
                "observed_cost": copy.deepcopy(cost),
                "cost_accounting": "reference to observed spend; not an additional ledger charge"}
        if prediction:
            fact["predicted"] = {"benefit": prediction.benefit.to_dict() if prediction.benefit else None,
                "cost": prediction.cost.to_dict() if prediction.cost else None,
                "risk": prediction.risk.to_dict() if prediction.risk else None}
        recorded = []
        running = [a for a in actions if a.action_type == "execute_strategy"
                   and a.status == "running" and a.started_at <= fact["stopped_at"]
                   and (prediction and a.params.get("prediction_id") == prediction.prediction_id
                        or a.action_id == report.get("execute_action_id"))]
        if running:
            fact["phase"] = "execution"
        for action in running:
            staged = _existing_receipt(harness, action, attempted_execution_id)
            if staged is None:
                recorded.append(_settle_running(harness, action, fact))
            else:
                status = staged.quality.get("status")
                harness.actions.end_action(action.action_id,
                    status="failed" if status == "error" else status if status in ("timeout", "cancelled") else "completed",
                    outcome={**action.outcome, "execution_status": status, "staged_result_preserved": True,
                             "end_time_basis": "existing staged receipt creation"},
                    linked_execution_id=staged.execution_id, rollup="reference",
                    ended_at=max(action.started_at, min(staged.created_at, fact["stopped_at"])))
                recorded.append({"execution_id": staged.execution_id, "shape": "staged_result_preserved"})
        if attempted_execution_id:
            staged = harness.bank.get_pending(attempted_execution_id) or harness.bank.get(attempted_execution_id)
            owner = harness.actions.get(staged.action_id) if staged and staged.action_id else None
            if owner is None:
                owner = next((a for a in episode_actions(harness, task_id, episode_id)
                              if a.action_type == "execute_strategy" and a.linked_execution_id == attempted_execution_id), None)
            if not staged or not owner or owner.task_id != task_id or owner.episode_id != episode_id or (
                    prediction and owner.params.get("prediction_id") != prediction.prediction_id):
                raise ValueError("attempted_execution_id is not the actual interrupted candidate's receipt")
            fact["execution_id"] = attempted_execution_id
            recorded.append({"execution_id": attempted_execution_id, "shape": "staged_result_preserved"})
        planning = [a for a in actions if a.action_type == "select_strategy" and a.status == "running"
                    and a.params.get("kind") == "plan_next" and a.started_at <= fact["stopped_at"]
                    and (not report.get("planning_action_id") or a.action_id == report["planning_action_id"])]
        if len(planning) > 1:
            raise ValueError("multiple in-flight planning actions; supply the actual planning_action_id")
        for action in planning:
            harness.actions.end_action(action.action_id,
                status="timeout" if fact["cause"] == "wall_clock_timeout" else "cancelled",
                ended_at=fact["stopped_at"], outcome={**action.outcome, "host_interrupt_id": interrupt_id,
                    "reason": str(reason), "selection_withheld": True, "no_selection_established": True})
            recorded.append({"action_id": action.action_id, "shape": "interrupted_planning_without_selection"})
        fact["executions"] = []
        if prediction:
            from or_harness.world_model.execution_policy import execution_actions
            for action in execution_actions(harness, prediction):
                record = (harness.bank.get_pending(action.linked_execution_id) or harness.bank.get(action.linked_execution_id)) if action.linked_execution_id else None
                if action.started_at <= fact["stopped_at"]:
                    fact["executions"].append({"action_id": action.action_id, "execution_id": action.linked_execution_id,
                        "status": action.status, "result_status": record.quality.get("status") if record else None,
                        "method_actual": copy.deepcopy(record.method_actual) if record else None,
                        "result_observation": "captured result retained" if record and not record.execution_features.get("host_interrupt") else "unobservable"})
        result = {"interrupt_action_id": action_id, "interrupt": fact,
                  "candidate_terminated": prediction is not None, "requires_replan": prediction is not None or bool(planning),
                  "termination": None, "recorded": recorded, "already_recorded": False}
        outcome = {"host_interrupt": fact, "result": result}
        if report.get("host_usage") is not None:
            # Existing complete-window/call-ID accounting reads this report;
            # it is an alternative observation, never summed a second time.
            from or_harness.world_model.usage import host_report_dimensions
            _, outcome["host_usage"] = host_report_dimensions(report["host_usage"])
        for key in ("correction_coverage", "implementation_coverage"):
            if report.get(key) is not None:
                outcome[key] = copy.deepcopy(report[key])
        if "correction_coverage" in outcome or "implementation_coverage" in outcome:
            from or_harness.world_model.implementation_facts import normalize_report
            outcome = normalize_report(harness, outcome, task_id=task_id, episode_id=episode_id, ended_at=report["stopped_at"])
        harness.actions._insert(ActionRecord(action_id=action_id, action_type="host_interrupt",
            task_id=task_id, episode_id=episode_id, started_at=report["occurred_at"], ended_at=report["stopped_at"],
            params={"interrupt_id": interrupt_id, "fingerprint": fingerprint}, outcome=outcome,
            status="timeout" if report["cause"] == "wall_clock_timeout" else "cancelled",
            cost=cost_vector, rollup="reference", source="agent_reported"))
        return result


def feedback(harness, task_id, episode_id, *, limit=3):
    from or_harness.world_model.implementation_facts import episode_actions
    rows = []
    for action in interrupt_actions(episode_actions(harness, task_id, episode_id))[-limit:]:
        fact = action.outcome["host_interrupt"]
        rows.append({k: copy.deepcopy(fact[k]) for k in (
            "interrupt_id", "cause", "reason", "phase", "host_round", "occurred_at", "stopped_at",
            "elapsed_s", "wall_budget_s", "budget_scope", "remaining_task_wall_s", "candidate", "prediction_id",
            "selection_action_id", "predicted", "observed_cost", "attribution", "executions") if k in fact})
        rows[-1]["source_action_id"] = action.action_id
        rows[-1]["unknown"] = "unobserved results stay unknown; stop is not mathematical infeasibility"
    return rows
