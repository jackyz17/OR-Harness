"""POSIX ownership for one task/episode planning invocation.

The lock represents invocation liveness, not a host process supervisor. It
never kills processes and never revokes an unmarked legacy decision.
"""
from __future__ import annotations

from functools import wraps
from pathlib import Path
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
import time
import uuid
import weakref


_HANDLES = weakref.WeakSet()


class _Ownership(dict):
    def release(self):
        self._release()


def _close_in_child():
    # HTTP transport workers must not keep a parent's planning lock alive.
    # close(), without LOCK_UN, preserves the parent's open-file lock.
    for handle in list(_HANDLES):
        handle.close()
    _HANDLES.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_in_child)


@contextmanager
def ownership(home, task_id, episode_id, *, key=None):
    from or_harness.planning_runtime import check
    check("planning_ownership")
    key = key or hashlib.sha256(json.dumps([str(task_id), episode_id]).encode()).hexdigest()
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid planning ownership key")
    directory = Path(home) / ".planning"
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / (key + ".lock")).open("a+b")
    acquired = False
    def release():
        nonlocal acquired
        _HANDLES.discard(handle)
        if acquired and not handle.closed:
            fcntl.flock(handle, fcntl.LOCK_UN)
        acquired = False
        handle.close()
    try:
        try:
            import fcntl
        except ImportError:
            yield None  # existing transactional claim remains the fallback
            return
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            yield False
            return
        _HANDLES.add(handle)
        owner = _Ownership(version="plan-owner/1", key=key, pid=os.getpid(), token=uuid.uuid4().hex)
        owner._release = release
        yield owner
    finally:
        release()


def failure_receipt(exc, run, *, limits=None):
    return {"status": "failed", "selected_prediction_id": None,
            "decision_action_id": run.decision_action_id, "model_calls_made": run.model_calls,
            "limits": limits.to_dict() if limits else {},
            "failure": {"kind": exc.kind, "stage": exc.stage or run.failed_phase or run.phase,
                        "detail": str(exc)},
            "authorization": {"allowed": False, "state": "failed", "next": "plan_next"},
            "performance": run.snapshot()}


def release_owned_contexts(harness, decision, *, owner_gone=False):
    if decision is None:
        return
    from or_harness.world_model.conditions import release_context
    for row in harness.store.conn.execute(
            "SELECT context_id,payload FROM prediction_contexts WHERE task_id=? AND created_at>=?",
            (decision.task_id, decision.started_at)):
        manifest = harness.store.loads(row["payload"])
        if manifest.get("snapshot_id") == decision.pre_snapshot_id:
            if owner_gone:
                # Only after acquiring this decision's released liveness
                # lock: no living invocation can still own this lease.
                harness.store.conn.execute(
                    "UPDATE runtime_inputs SET in_use=0,lease_until=0 WHERE context_id=?",
                    (row["context_id"],))
            release_context(harness.store, row["context_id"], reason="planning_owner_released")


def planning_invocation(function):
    @wraps(function)
    def wrapped(harness, task, episode_id=None, **kwargs):
        if kwargs.get("resume") is not None:
            return function(harness, task, episode_id, **kwargs)
        from or_harness.world_model.planner import PlanLimits
        from or_harness.deadline import PlanningDeadlineExceeded
        from or_harness.planning_runtime import PlanningRun, current_run, planning_run
        limits = kwargs.get("limits")
        limits = limits if isinstance(limits, PlanLimits) else PlanLimits.from_dict(limits)
        kwargs["limits"] = limits
        run = current_run()
        if run is None:
            started = time.monotonic()
            run = PlanningRun(started, started + limits.time_budget_s - limits.wm_reserve_s,
                              started + limits.time_budget_s)
        with planning_run(run):
            run.phase = "input_preparation"
            try:
                # Admission protects the expensive pre-action phase. Once the
                # action is committed, its distinct liveness lock protects it.
                # Confirmed cancellation may then legally start a new decision
                # while an old provider is still returning a late response.
                with ownership(harness.home, task.get("task_id", ""), episode_id) as admission:
                    run.admission = admission
                    pending = [a for a in harness.actions.running(task_id=str(task.get("task_id", "")))
                               if a.episode_id == episode_id
                               and a.params.get("kind") == "plan_next"]
                    if admission is False:
                        if pending:
                            return harness._planning_receipt(pending[-1])
                        return {"status": "in_progress", "selected_prediction_id": None,
                                "decision_action_id": None, "model_calls_made": 0,
                                "authorization": {"allowed": False, "state": "in_progress", "next": "resume_plan"},
                                "performance": run.snapshot()}
                    with ExitStack() as locks:
                        owner = None
                        for decision in pending:
                            previous = decision.params.get("planning_owner") or {}
                            if previous.get("version") != "plan-owner/1":
                                return harness._planning_receipt(decision)
                            owner = locks.enter_context(ownership(harness.home,
                                task.get("task_id", ""), episode_id, key=previous["key"]))
                            if not owner:  # no lock, or no POSIX proof of death
                                return harness._planning_receipt(decision)
                        if not pending:
                            owner = locks.enter_context(ownership(harness.home,
                                task.get("task_id", ""), episode_id,
                                key=hashlib.sha256(uuid.uuid4().bytes).hexdigest()))
                        run.ownership = dict(owner) if owner else None
                        if pending:
                            with harness.store.transaction():
                                for decision in pending:
                                    current = harness.actions.get(decision.action_id)
                                    if current.status != "running":
                                        continue
                                    harness.actions.end_action(current.action_id, status="failed", outcome={
                                        **current.outcome, "status": "failed", "selected_prediction_id": None,
                                        "selection_withheld": True,
                                        "failure": {"kind": "planning_owner_released",
                                                    "detail": "previous invocation no longer holds its planning lock"}})
                                    release_owned_contexts(harness, current, owner_gone=True)
                        result = function(harness, task, episode_id, **kwargs)
                        result["performance"] = run.snapshot()
                        return result
            except PlanningDeadlineExceeded as exc:
                return failure_receipt(exc, run, limits=limits)
    return wrapped


def bounded_plan_command(function):
    """Include CLI store opening/input loading in the same absolute budget."""
    @wraps(function)
    def wrapped(args):
        from or_harness.world_model.planner import PlanLimits
        from or_harness.deadline import PlanningDeadlineExceeded
        from or_harness.planning_runtime import PlanningRun, planning_run
        limits = PlanLimits.from_dict({key: value for key, value in {
            "time_budget_s": getattr(args, "time_budget", None),
            "wm_reserve_s": getattr(args, "wm_reserve", None)}.items() if value is not None})
        started = time.monotonic()
        run = PlanningRun(started, started + limits.time_budget_s - limits.wm_reserve_s,
                          started + limits.time_budget_s)
        with planning_run(run):
            try:
                return function(args)
            except PlanningDeadlineExceeded as exc:
                from or_harness.cli import _emit
                plan = failure_receipt(exc, run, limits=limits)
                return _emit({"plan": plan, "selected_prediction_id": None,
                              "decision_action_id": run.decision_action_id,
                              "authorization": plan["authorization"]}, str(exc))
            except Exception as exc:
                exc.planning_performance = run.snapshot()
                raise
    return wrapped
