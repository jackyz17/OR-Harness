"""Sourced host stops in the ActionLog, not a second execution state machine."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

from or_harness.world_model.conditions import digest
from or_harness.world_model.implementation_facts import timestamp

CAUSES = ("wall_clock_timeout", "oom", "cancelled", "environment_failure", "unknown")
PHASES = ("implementation", "pre_execute", "execution", "technical_verification", "planning", "other", "unknown")
WALL_CLOCK_SCOPES = ("candidate", "host_solve_round", "task_remaining")


def _anchored_deadline(value, *, deadline_key, started_key, budget_key, label):
    """Resolve an anchored deadline from deadline_at or (started_at + budget_s).

    Unanchored config durations (e.g. budget_s=2400 without started_at or
    deadline_at) are rejected: a static limit is never remaining time.
    """
    raw_deadline = value.get(deadline_key)
    raw_started = value.get(started_key)
    raw_budget = value.get(budget_key)
    has_started = raw_started is not None
    has_budget = raw_budget is not None
    if has_started != has_budget:
        raise ValueError(
            f"wall_clock.{label} requires both {started_key} and {budget_key} "
            f"(or an explicit {deadline_key}); unanchored config durations "
            "cannot be treated as remaining time"
        )
    deadline = timestamp(raw_deadline) if raw_deadline is not None else None
    if raw_deadline is not None and deadline is None:
        raise ValueError(f"wall_clock.{deadline_key} must be a finite nonnegative timestamp")
    anchored = None
    if has_started and has_budget:
        started = timestamp(raw_started)
        budget = timestamp(raw_budget)
        if started is None or budget is None:
            raise ValueError(f"wall_clock.{started_key} and {budget_key} must be finite nonnegative numbers")
        anchored = started + budget
        if deadline is not None and abs(deadline - anchored) > 1e-6:
            raise ValueError(
                f"wall_clock.{deadline_key} disagrees with {started_key} + {budget_key}"
            )
    return deadline if deadline is not None else anchored


def wall_clock_condition(value, *, at=None):
    """Freeze host-supplied deadlines; no environment/default wall limits.

    Accepts explicit timestamps (`candidate_deadline_at`, optional
    `task_deadline_at`) or anchored start+budget pairs
    (`candidate_started_at`+`candidate_budget_s`,
    `task_started_at`+`task_budget_s`). Unanchored static durations (such as a
    bare 2400s configuration value) are rejected rather than treated as
    candidate remaining time.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("wall_clock must be a JSON object")
    at = time.time() if at is None else at
    scope = value.get("scope")
    source = str(value.get("source") or "").strip()
    if scope not in WALL_CLOCK_SCOPES or not source:
        raise ValueError("wall_clock requires its actual scope and source")
    if value.get("host_round") is not None and (type(value["host_round"]) is not int or value["host_round"] < 1):
        raise ValueError("wall_clock.host_round must be a positive integer")
    reserve = timestamp(value.get("close_reserve_s", 0))
    if reserve is None:
        raise ValueError("wall_clock requires a finite candidate_deadline_at and valid optional task deadline/reserve")
    explicit_candidate = _anchored_deadline(
        value,
        deadline_key="candidate_deadline_at",
        started_key="candidate_started_at",
        budget_key="candidate_budget_s",
        label="candidate",
    )
    task_end = _anchored_deadline(
        value,
        deadline_key="task_deadline_at",
        started_key="task_started_at",
        budget_key="task_budget_s",
        label="task",
    )
    separate_candidate_limit = explicit_candidate is not None
    if explicit_candidate is not None:
        deadline = explicit_candidate
    elif scope == "task_remaining" and task_end is not None:
        deadline = max(0.0, task_end - reserve)
    else:
        raise ValueError("wall_clock requires a finite candidate_deadline_at and valid optional task deadline/reserve")
    limit = min(deadline, task_end - reserve) if (separate_candidate_limit and task_end is not None) else deadline
    effective_task_rem = max(0., task_end - reserve - at) if task_end is not None else None
    limiting = (
        "remaining_task_after_close_reserve"
        if task_end is not None and (not separate_candidate_limit or task_end - reserve < deadline)
        else scope
    )
    result = {
        "candidate_deadline_at": deadline,
        "task_deadline_at": task_end,
        "close_reserve_s": reserve,
        "candidate_wall_s": max(0., limit - at),
        "remaining_task_wall_s": max(0., task_end - at) if task_end is not None else None,
        "effective_remaining_task_wall_s": effective_task_rem,
        "separate_candidate_limit": separate_candidate_limit,
        "scope": scope,
        "source": source,
        "observed_at": at,
        "limiting_budget": limiting,
        "host_round": value.get("host_round"),
        "budget_boundaries": {
            "single_execute_limit": (
                "separate per-Execute sandbox timeout "
                "(execution_constraints.executor.timeout_seconds); not this candidate wall-clock"
            ),
            "candidate_wall_clock": (
                "separate candidate wall-clock limit active"
                if separate_candidate_limit
                else "bounded directly by remaining host task deadline after close reserve"
            ),
            "local_repair": (
                "local technical repairs remain within the current candidate wall-clock window"
            ),
            "post_timeout_replanning": (
                "forced host wall-clock stop terminates the candidate; continuing requires "
                "a new plan-next selection with a materially different candidate"
            ),
            "host_task_deadline": (
                "enforced via task_deadline_at minus close_reserve_s"
                if task_end is not None
                else "not supplied (unknown)"
            ),
        },
    }
    if value.get("task_id") is not None and str(value.get("task_id")).strip():
        result["task_id"] = str(value["task_id"]).strip()
    if value.get("episode_id") is not None and str(value.get("episode_id")).strip():
        result["episode_id"] = str(value["episode_id"]).strip()
    return result


def _check_clock_ownership(raw, *, task_id=None, episode_id=None):
    """Reject cross-task/cross-episode host clock reuse across workers."""
    if not isinstance(raw, dict):
        return
    declared_task = str(raw.get("task_id") or "").strip()
    declared_episode = str(raw.get("episode_id") or "").strip()
    if declared_task and task_id is not None and str(task_id).strip() and declared_task != str(task_id).strip():
        raise ValueError(
            f"host wall_clock declaration belongs to task_id={declared_task!r}, "
            f"not {str(task_id)!r}; refusing cross-task clock reuse"
        )
    if (declared_episode and episode_id is not None and str(episode_id).strip()
            and declared_episode != str(episode_id).strip()):
        raise ValueError(
            f"host wall_clock declaration belongs to episode_id={declared_episode!r}, "
            f"not {str(episode_id)!r}; refusing cross-episode clock reuse"
        )


def resolve_raw_host_wall_clock(wall_clock=None, *, execution_context=None,
                                task_id=None, episode_id=None):
    """Locate the real host-supplied wall-clock declaration, or None if unknown.

    Priority order (never fabricates a default or copies executor.timeout_seconds):
    1. Explicit caller declaration (`--wall-clock` / `wall_clock=...`).
    2. Live host runner environment (`OR_HOST_WALL_CLOCK` JSON object or
       `OR_HOST_WALL_CLOCK_FILE` JSON file path).
    3. Runner execution context (`execution_context.wall_clock` or
       `execution_context.host_wall_clock`).

    When the declaration carries ``task_id`` or ``episode_id``, mismatches
    against the active planning call fail closed so multi-worker runs never
    silently share or overwrite another task's deadline.
    """
    if wall_clock is not None:
        out = copy.deepcopy(wall_clock)
        _check_clock_ownership(out, task_id=task_id, episode_id=episode_id)
        return out
    env_inline = os.environ.get("OR_HOST_WALL_CLOCK", "").strip()
    env_file = os.environ.get("OR_HOST_WALL_CLOCK_FILE", "").strip()
    parsed_inline = None
    parsed_file = None
    if env_inline:
        try:
            parsed_inline = json.loads(env_inline)
        except json.JSONDecodeError as exc:
            raise ValueError(f"OR_HOST_WALL_CLOCK must be valid JSON: {exc}") from exc
        if not isinstance(parsed_inline, dict):
            raise ValueError("OR_HOST_WALL_CLOCK must be a JSON object")
    if env_file:
        path = Path(env_file)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"OR_HOST_WALL_CLOCK_FILE could not be read: {exc}") from exc
        try:
            parsed_file = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"OR_HOST_WALL_CLOCK_FILE must contain valid JSON: {exc}") from exc
        if not isinstance(parsed_file, dict):
            raise ValueError("OR_HOST_WALL_CLOCK_FILE must contain a JSON object")
    if parsed_inline is not None and parsed_file is not None:
        # Compare semantic fields before applying default source labels.
        cmp_inline = {k: v for k, v in parsed_inline.items() if k != "source"}
        cmp_file = {k: v for k, v in parsed_file.items() if k != "source"}
        if cmp_inline != cmp_file:
            raise ValueError("OR_HOST_WALL_CLOCK and OR_HOST_WALL_CLOCK_FILE disagree")
        if (parsed_inline.get("source") and parsed_file.get("source")
                and parsed_inline["source"] != parsed_file["source"]):
            raise ValueError("OR_HOST_WALL_CLOCK and OR_HOST_WALL_CLOCK_FILE disagree")
        parsed_inline.setdefault("source", parsed_file.get("source") or "env:OR_HOST_WALL_CLOCK")
        _check_clock_ownership(parsed_inline, task_id=task_id, episode_id=episode_id)
        return parsed_inline
    if parsed_inline is not None:
        parsed_inline.setdefault("source", "env:OR_HOST_WALL_CLOCK")
        _check_clock_ownership(parsed_inline, task_id=task_id, episode_id=episode_id)
        return parsed_inline
    if parsed_file is not None:
        parsed_file.setdefault("source", f"file:{Path(env_file).name}")
        _check_clock_ownership(parsed_file, task_id=task_id, episode_id=episode_id)
        return parsed_file
    if isinstance(execution_context, dict):
        ctx_clock = execution_context.get("wall_clock")
        if ctx_clock is None:
            ctx_clock = execution_context.get("host_wall_clock")
        if ctx_clock is not None:
            if not isinstance(ctx_clock, dict):
                raise ValueError("execution_context.wall_clock must be a JSON object")
            out = copy.deepcopy(ctx_clock)
            out.setdefault("source", str(execution_context.get("source") or "runner_execution_context"))
            _check_clock_ownership(out, task_id=task_id, episode_id=episode_id)
            return out
    return None


def resolve_host_wall_clock(wall_clock=None, *, execution_context=None,
                            at=None, task_id=None, episode_id=None):
    """Resolve and freeze the real applicable host wall-clock condition, or None."""
    raw = resolve_raw_host_wall_clock(
        wall_clock, execution_context=execution_context,
        task_id=task_id, episode_id=episode_id,
    )
    return wall_clock_condition(raw, at=at) if raw is not None else None


def live_wall_clock_remaining(saved_clock, *, at=None):
    """Recompute remaining wall time against an already-frozen deadline (never resets)."""
    if not isinstance(saved_clock, dict):
        return None
    at = time.time() if at is None else at
    deadline = timestamp(saved_clock.get("candidate_deadline_at"))
    task_end = timestamp(saved_clock.get("task_deadline_at"))
    reserve = timestamp(saved_clock.get("close_reserve_s", 0))
    if reserve is None:
        reserve = 0.0
    if deadline is None and task_end is None:
        return None
    if deadline is not None and task_end is not None:
        limit = min(deadline, task_end - reserve)
    elif deadline is not None:
        limit = deadline
    else:
        limit = task_end - reserve
    cand_rem = max(0.0, limit - at)
    task_rem = max(0.0, task_end - at) if task_end is not None else None
    return {
        "candidate_deadline_at": deadline,
        "task_deadline_at": task_end,
        "close_reserve_s": reserve,
        "candidate_wall_s": cand_rem,
        "remaining_task_wall_s": task_rem,
        "effective_remaining_task_wall_s": (
            max(0.0, task_end - reserve - at) if task_end is not None else None
        ),
        "expired": cand_rem <= 0.0,
        "observed_at": at,
    }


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
