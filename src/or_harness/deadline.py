"""Invocation-local monotonic deadlines; never process-global alarms/locks."""
from __future__ import annotations

import time
from typing import Optional


class PlanningDeadlineExceeded(TimeoutError):
    def __init__(self, phase: str, *, stage: Optional[str] = None):
        self.kind = "preprocessing_overrun" if phase == "preprocessing" else "planning_timeout"
        self.stage = stage
        super().__init__(f"{phase} wall-clock deadline elapsed (timeout)" +
                         (f" at {stage}" if stage else ""))


def check_deadline(deadline: Optional[float], phase: str = "preprocessing", *,
                   stage: Optional[str] = None) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise PlanningDeadlineExceeded(phase, stage=stage)


def remaining(deadline: float, phase: str = "preprocessing") -> float:
    check_deadline(deadline, phase)
    return max(0.0, deadline - time.monotonic())


def check_context_deadline(store, context, deadline: Optional[float]) -> None:
    try:
        check_deadline(deadline, stage="context_preparation")
    except PlanningDeadlineExceeded:
        from or_harness.world_model.conditions import release_context
        from or_harness.planning_runtime import cleanup
        with cleanup():
            release_context(store, context.context_id, reason="preprocessing_overrun")
        raise
