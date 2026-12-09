"""Invocation-local planning timings and absolute preprocessing deadlines.

This is operational bookkeeping, never a prediction input or a cost signal.
Caches are owned by their individual read scopes, not by this context.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import time


_CURRENT = ContextVar("or_harness_planning_runtime", default=None)


def current_run():
    return _CURRENT.get()


class PlanningRun:
    def __init__(self, started, preprocessing_deadline, deadline):
        self.started = started
        self.preprocessing_deadline = preprocessing_deadline
        self.deadline = deadline
        self.provider_started = False
        self.phase = "input_preparation"
        self.failed_phase = None
        self.timings = defaultdict(float)
        self.counters = defaultdict(int)
        self._cleanup_deadline = None
        self._settlement_grace_deadline = None
        self.index_versions = {}
        self.settlement_deadline = None
        self.ownership = None
        self.decision_action_id = None
        self.model_calls = 0

    @property
    def active_deadline(self):
        if self._cleanup_deadline is not None:
            return self._cleanup_deadline
        return (self.settlement_deadline or self.deadline) if self.provider_started else self.preprocessing_deadline

    def check(self, stage=None):
        from or_harness.deadline import PlanningDeadlineExceeded
        if time.monotonic() >= self.active_deadline:
            self.failed_phase = stage or self.phase
            raise PlanningDeadlineExceeded(
                "planning" if self.provider_started else "preprocessing",
                stage=self.failed_phase)

    @contextmanager
    def stage(self, name):
        previous, self.phase = self.phase, name
        started = time.monotonic()
        try:
            self.check(name)
            yield
            self.check(name)
        except BaseException as exc:
            self.failed_phase = getattr(exc, "stage", None) or self.failed_phase or name
            raise
        finally:
            self.timings[name] += max(0.0, time.monotonic() - started)
            self.phase = previous

    @contextmanager
    def cleanup(self):
        """Bound state settlement separately; never permit another WM call."""
        previous = self._cleanup_deadline
        now = time.monotonic()
        if previous is None:
            limit = self.active_deadline
            if limit <= now:
                if self._settlement_grace_deadline is None:
                    self._settlement_grace_deadline = now + 1.0
                limit = self._settlement_grace_deadline
            self._cleanup_deadline = limit
        try:
            yield
        finally:
            self._cleanup_deadline = previous

    def snapshot(self):
        peak = None
        try:
            import resource
            import sys
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = int(value if sys.platform == "darwin" else value * 1024)
        except (ImportError, ValueError, OSError):
            pass
        return {"version": "planning-performance/1",
                "elapsed_s": round(max(0.0, time.monotonic() - self.started), 6),
                "stages_s": {k: round(v, 6) for k, v in self.timings.items()},
                "counters": dict(self.counters), "failed_stage": self.failed_phase,
                "index_versions": dict(self.index_versions),
                "process_peak_rss_bytes": peak,
                "memory_scope": "process lifetime high-water mark, not invocation-only peak"}


@contextmanager
def planning_run(run):
    token = _CURRENT.set(run)
    try:
        yield run
    finally:
        _CURRENT.reset(token)


@contextmanager
def stage(name):
    run = current_run()
    if run is None:
        yield
    else:
        with run.stage(name):
            yield


def check(stage_name=None):
    run = current_run()
    if run is not None:
        run.check(stage_name)


def count(name, amount=1):
    run = current_run()
    if run is not None:
        run.counters[name] += amount


def timed_function(name):
    from functools import wraps
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with stage(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


@contextmanager
def cleanup():
    run = current_run()
    if run is None:
        yield
    else:
        with run.cleanup():
            yield


@contextmanager
def provider_call():
    """Time the call without losing a late response's known billing facts."""
    run = current_run()
    if run is None:
        yield
        return
    previous = run.phase
    run.check("wm_provider")
    run.provider_started = True
    run.settlement_deadline = None
    run.phase = "wm_provider"
    run.check("wm_provider")
    run.model_calls += 1
    started = time.monotonic()
    try:
        yield
    except BaseException:
        run.failed_phase = "wm_provider"
        raise
    finally:
        ended = time.monotonic()
        run.timings["wm_provider"] += max(0.0, ended - started)
        if ended >= run.deadline:
            run.failed_phase = "wm_provider"
        # One bounded settlement window, not another generation allowance.
        if ended + 1.0 > run.deadline and run._settlement_grace_deadline is None:
            run._settlement_grace_deadline = ended + 1.0
        run.settlement_deadline = run._settlement_grace_deadline or run.deadline
        run.phase = previous


def unconfigured_call():
    run = current_run()
    if run is not None:
        run.model_calls -= 1


def active_deadline(explicit=None):
    run = current_run()
    inherited = run.active_deadline if run is not None else None
    if explicit is None:
        return inherited
    return explicit if inherited is None else min(explicit, inherited)


@contextmanager
def timed_lock(lock, *, deadline=None, name="thread_lock"):
    """Keep legacy blocking semantics outside a bounded planning invocation."""
    from or_harness.deadline import check_deadline, PlanningDeadlineExceeded
    deadline = active_deadline(deadline)
    started = time.monotonic()
    acquired = False
    acquired_at = None
    try:
        if deadline is None:
            lock.acquire()
            acquired = True
        else:
            check_deadline(deadline, stage=name)
            acquired = lock.acquire(timeout=max(0.0, deadline - time.monotonic()))
            if not acquired:
                raise PlanningDeadlineExceeded("preprocessing", stage=name)
        acquired_at = time.monotonic()
        yield
    finally:
        run = current_run()
        if run is not None:
            run.timings[name + "_wait"] += max(0.0, (acquired_at or time.monotonic()) - started)
            if acquired_at is not None:
                run.timings[name + "_hold"] += max(0.0, time.monotonic() - acquired_at)
        if acquired:
            lock.release()


def flock(handle, operation, *, deadline=None, name="file_lock"):
    import fcntl
    from or_harness.deadline import check_deadline
    deadline = active_deadline(deadline)
    started = time.monotonic()
    try:
        if deadline is None:
            fcntl.flock(handle, operation)
            return
        while True:
            check_deadline(deadline, stage=name)
            try:
                fcntl.flock(handle, operation | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
    finally:
        run = current_run()
        if run is not None:
            run.timings[name + "_wait"] += max(0.0, time.monotonic() - started)
