"""Conditional statistics: on-the-fly aggregation over the Experience Bank.

Statistics are query results — "what happened before" — never knowledge. They
are computed on demand, never persisted, and always rebuildable. An entry that
merely restates statistics is redundant and must not be created: a Strategic
Entry is a *commitment* (prediction intervals + calibration + cross-group
predicates), statistics are a *recount*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import contextmanager
from contextvars import ContextVar
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Sequence, Tuple

from or_harness.core.schema import (
    COST_DIMENSIONS,
    CostVector,
    ExecutionRecord,
    GROUPING_FEATURES,
    bin_label,
    group_key,
    task_check_state,
    task_effective_quality,
)
from or_harness.strategy.experience_bank import ExperienceBank
from or_harness.world_model.cost_eligibility import (
    MEASURED,
    cost_eligibility,
)


def _checked_records(records):
    from or_harness.planning_runtime import check
    for index, record in enumerate(records):
        if index % 64 == 0:
            check("snapshot_statistics")
        yield record


def cell_token(profile) -> str:
    """The structural part of a group key, without the family.

    Two executions in different families are still STRUCTURALLY comparable
    when their measured coupling values fall in the same cells — that is
    exactly what C5's cross-family reproduction is about, so it cannot
    compare whole keys (which include the family)."""
    return "|".join(bin_label(getattr(profile, f)) for f in GROUPING_FEATURES)


def quality_score(record: ExecutionRecord) -> float:
    """Scalar quality in [0, 1] for comparison.

    Infeasible = 0. Otherwise 1 - clamped gap. Gap semantics come from the
    execution verification layer; statistics never reinterpret them.

    TASK-CHECK GATE: a solver that reports ``optimal`` with ``gap=0`` has
    answered ITS OWN model, not necessarily the task — a relaxed LP with
    fractional values is exactly that case. When a task-level check has
    CONFIRMED the answer does not satisfy the task (``task_check.state ==
    "failed"``), the quality this record may contribute is 0.0: it stays in
    the cell (its cost is real, the failure is raw material for induction)
    but it is never a success sample. ``insufficient`` and absent checks
    change nothing — a check that could not decide is not evidence of
    failure, and history is not retroactively demoted.
    """
    q = record.quality or {}
    if not q.get("feasible", False):
        return 0.0
    gap = q.get("gap")
    if gap is None:
        observed = 1.0 if q.get("status") == "optimal" else 0.5
    else:
        observed = max(0.0, min(1.0, 1.0 - float(gap)))
    return task_effective_quality(record, observed)


@dataclass
class GroupStats:
    """Aggregates for one (group, strategy) cell."""

    group_key: str
    strategy_id: str
    n: int = 0
    n_feasible: int = 0
    n_failures: int = 0
    total_retries: float = 0.0
    mean_quality: float = 0.0
    std_quality: float = 0.0
    quality_values: List[float] = field(default_factory=list)
    mean_cost: CostVector = field(default_factory=CostVector)
    #: Per-dimension count of records where the dimension was actually
    #: measured. A dimension with n_measured == 0 is UNKNOWN for this cell
    #: (mean_cost reports a placeholder 0, never evidence of cheap). A
    #: record whose value was DECLARED (an ``agent_estimate``) or recorded
    #: under a single-side token口径 is NOT counted here: it is not a
    #: measured fact, so it neither enters the mean nor supports a cost
    #: claim.
    n_measured: Dict[str, int] = field(default_factory=dict)
    #: ``solver_runtime_s`` split by provenance. A script-reported runtime
    #: (the inner solve) and a wall-clock proxy (the whole process, including
    #: interpreter start-up and imports) are DIFFERENT quantities under one
    #: dimension name, so their means must never be averaged together. Shape:
    #: ``{provenance: {"n": int, "mean": float}}``.
    solver_runtime_by_provenance: Dict[str, Dict[str, float]] = \
        field(default_factory=dict)
    #: Per-scale-feature [min, max] over the supporting records, for
    #: pre-execution scale comparability checks (no thresholds — callers
    #: decide whether a target profile lies outside the sample coverage).
    scale_ranges: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    #: How many supporting records carry a task-result check, by verdict.
    #: Reported so a reader can see the LIMIT of the cell's quality figure:
    #: ``mean_quality`` over records whose answers were confirmed wrong is a
    #: lower bound on the strategy's real quality, not a measurement of it.
    #: Keys are the verdicts actually present (``passed`` / ``failed`` /
    #: ``insufficient``); an empty dict means no record was ever checked.
    task_checks: Dict[str, int] = field(default_factory=dict)
    fallback_triggered: int = 0
    execution_ids: List[str] = field(default_factory=list)

    @property
    def fail_rate(self) -> float:
        return self.n_failures / self.n if self.n else 0.0

    @property
    def mean_retries(self) -> float:
        return self.total_retries / self.n if self.n else 0.0

    def measured_cost(self, dim: str) -> Optional[float]:
        """Mean of ``dim`` over records that measured it, or None when no
        record measured it (unknown — never a default zero).

        ``solver_runtime_s`` is special-cased: when the cell's measured
        records span MORE THAN ONE provenance, the mean is NOT a comparable
        quantity (a reported inner-solve time averaged with a whole-process
        wall clock), so it returns None. ``solver_runtime_by_provenance``
        carries the per-provenance means for a caller that wants one."""
        if self.n_measured.get(dim, 0) == 0:
            return None
        if dim == "solver_runtime_s" and len(
                self.solver_runtime_by_provenance) > 1:
            return None
        return getattr(self.mean_cost, dim)

    def complete_dims(self) -> set:
        """Dimensions measured on EVERY supporting record.

        The completeness bar for a cost CLAIM: a dimension measured on only
        some records is a partial observation, and publishing its subset mean
        would dress a fragment up as a full claim. Callers that need a
        per-dimension mean should check membership here first."""
        if self.n <= 0:
            return set()
        return {d for d in COST_DIMENSIONS
                if self.n_measured.get(d, 0) == self.n}

    def comparable_cost(self, dim: str) -> Optional[float]:
        """Mean of ``dim`` when it is both COMPLETE and comparable, else None.

        Stricter than :meth:`measured_cost`: the dimension must be measured on
        every supporting record (no partial-subset means) and, for
        ``solver_runtime_s``, must not mix provenances. None means "no claim
        is entitled here" — unknown, never a default zero."""
        if dim not in self.complete_dims():
            return None
        if dim == "solver_runtime_s" and len(
                self.solver_runtime_by_provenance) > 1:
            return None
        return getattr(self.mean_cost, dim)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_key": self.group_key,
            "strategy_id": self.strategy_id,
            "n": self.n,
            "n_feasible": self.n_feasible,
            "fail_rate": round(self.fail_rate, 4),
            "mean_quality": round(self.mean_quality, 4),
            "std_quality": round(self.std_quality, 4),
            "mean_cost": {d: round(v, 4) for d, v in self.mean_cost.to_dict().items()},
            "n_measured": dict(self.n_measured),
            "solver_runtime_by_provenance": {
                p: {"n": int(v["n"]), "mean": round(v["mean"], 4)}
                for p, v in self.solver_runtime_by_provenance.items()},
            "scale_ranges": {d: [round(lo, 4), round(hi, 4)]
                             for d, (lo, hi) in self.scale_ranges.items()},
            "mean_retries": round(self.mean_retries, 4),
            "fallback_triggered": self.fallback_triggered,
            "task_checks": dict(self.task_checks),
            "execution_ids": list(self.execution_ids),
        }


class ConditionalStats:
    """Computes (group x strategy) aggregates directly from the fact layer.

    A group is one evidence set: a (family, structural cell, strategy) triple.
    Membership is decided by the FAMILY column plus the structural key derived
    from each record's own profile snapshot — never by the stored ``group_l1``
    index, which has been written in more than one format over time."""

    def __init__(self, bank: ExperienceBank):
        self.bank = bank
        self._snapshot_records = ContextVar("snapshot_statistics_records", default=None)

    @contextmanager
    def read_scope(self):
        """Reuse only inside one store-locked, read-only snapshot computation."""
        if self._snapshot_records.get() is not None:
            yield
            return
        scope = {}
        token = self._snapshot_records.set(scope)
        try:
            yield
        finally:
            scope.clear()
            self._snapshot_records.reset(token)

    def _all_attempt_records(self) -> List[ExecutionRecord]:
        from or_harness.planning_runtime import check, count
        scope = self._snapshot_records.get()
        if scope is not None and "records" in scope:
            count("snapshot_statistics_cache_hits")
            return scope["records"]
        records = []
        for index, record in enumerate(self.bank.all(memory=True)):
            if index % 64 == 0:
                check("snapshot_statistics")
            if self._is_attempt_evidence(record):
                records.append(record)
        if scope is not None:
            scope["records"] = records
        return records

    def cell(self, group_l1: str, strategy_id: str) -> GroupStats:
        """One (structural group key, strategy) cell.

        The key is compared against the record's DERIVED key (from its own
        profile snapshot), so a stale index column can never smuggle a
        foreign fact into the cell. ``group_l1`` is itself the structured
        key (``class=..|rc[..]|..``); the first segment names the ANCHOR
        (the problem class, or the legacy family prefix), and the whole key
        is recomputed per record."""
        records = [r for r in self._all_attempt_records()
                   if r.strategy_id == strategy_id
                   and group_key(r.profile_snapshot) == group_l1]
        return self._aggregate(group_l1, strategy_id, records)

    def group(self, group_l1: str) -> Dict[str, GroupStats]:
        """Every strategy cell inside ONE structural group key.

        Raw view: the key is taken literally (legacy keys included), so this
        is a diagnostic/administrative entry point. Trigger and prediction
        paths use :meth:`for_profile` instead, which scopes to the cell the
        target profile actually belongs to."""
        cells: Dict[str, List[ExecutionRecord]] = {}
        for rec in self._all_attempt_records():
            if group_key(rec.profile_snapshot) != group_l1:
                continue
            cells.setdefault(rec.strategy_id, []).append(rec)
        return {sid: self._aggregate(group_l1, sid, recs) for sid, recs in cells.items()}

    #: The single membership rule for aggregated evidence: an EXECUTED,
    #: ATTEMPT-scope fact, in the target's own structural cell.
    @staticmethod
    def _is_attempt_evidence(rec: ExecutionRecord) -> bool:
        return rec.source == "executed" and rec.measurement_scope == "attempt"

    def _family_records(self, profile) -> List[ExecutionRecord]:
        """Executed attempt-scope facts that share the profile's GROUPING
        class.

        Membership is decided by the DERIVED group key (class + structural
        cell), never by the stored ``group_l1`` index column and never by
        the free-text family label: the anchor is the problem CLASS, so a
        task labelled "inventory" and one labelled "generic" that are both
        MILPs are comparable. The index was written in several formats over
        time (``family=routing``, ``family=routing|rc[..]|..``,
        ``class=milp|..``), so querying it directly let historical facts
        silently drop out of the statistics.

        The candidate set is deliberately NOT narrowed by the family column:
        narrowing by a label the caller typed is exactly what split
        structurally identical tasks apart."""
        return self._all_attempt_records()

    def for_profile(self, profile) -> Dict[str, GroupStats]:
        """Cells of the structural group ``profile`` belongs to.

        Only executed attempt-scope facts in the SAME structural cell
        contribute: a family can hold regions with opposite behaviour
        (low-coupling Q=1.0 vs high-coupling Q=0.1), and pooling them into
        one cell would erase the relation between structure and performance."""
        key = group_key(profile)
        cells: Dict[str, List[ExecutionRecord]] = {}
        for rec in _checked_records(self._family_records(profile)):
            if group_key(rec.profile_snapshot) != key:
                continue
            cells.setdefault(rec.strategy_id, []).append(rec)
        return {sid: self._aggregate(key, sid, recs)
                for sid, recs in cells.items()}

    def evidence(self, profile, strategy_id: str) -> List[ExecutionRecord]:
        """The records of one (structural group, strategy) evidence set.

        SAME membership rule :meth:`for_profile` aggregates over, exposed so
        induction reads a claim's predicates off the very records it
        aggregates — sample count, independent-task count, ranges,
        statistics and prediction can therefore never disagree about which
        facts supported a claim (mixing them is how a task-scope total once
        masqueraded as an independent attempt observation)."""
        key = group_key(profile)
        return [r for r in self._family_records(profile)
                if r.strategy_id == strategy_id
                and group_key(r.profile_snapshot) == key]

    def strategy_ids_in_family(self, family: str) -> List[str]:
        """Every strategy whose recorded evidence shares this family's
        STRUCTURAL CELLS.

        The candidate vocabulary MEMORY holds — read off recorded facts,
        never off a directory. With the grouping anchored on the problem
        CLASS, "family" no longer bounds membership; this returns strategies
        observed on evidence whose derived cell matches a profile of the
        named family, so a caller still gets the "was this tried on
        comparable structure" view without the label artificially
        restricting it."""
        return sorted({r.strategy_id for r in _checked_records(self._all_attempt_records())
                       if self._is_attempt_evidence(r)})

    def cells_in_family(self, strategy_id: str,
                        family: str) -> Dict[str, GroupStats]:
        """Every structural cell of ONE strategy (grouped by the DERIVED key).

        The "where does this strategy's advantage change" view, keyed by the
        DERIVED cell of each record's own profile snapshot (never the stored
        index column). It varies the STRUCTURE so a caller can compare a
        strategy against itself across conditions — the comparison an
        applicability boundary is read off. Unknown-structure records form
        their own cell rather than being dropped: they are a distinct
        condition, not a missing one. The ``family`` argument is retained for
        call compatibility but no longer filters: the grouping anchor is the
        problem class, so a label never hides comparable structure."""
        by_cell: Dict[str, List[ExecutionRecord]] = {}
        for rec in self.bank.query(strategy_id=strategy_id, memory=True):
            if not self._is_attempt_evidence(rec):
                continue
            by_cell.setdefault(group_key(rec.profile_snapshot), []).append(rec)
        return {key: self._aggregate(key, strategy_id, recs)
                for key, recs in by_cell.items()}

    def aggregate(self, group_l1: str, strategy_id: str,
                  records: Sequence[ExecutionRecord]) -> GroupStats:
        """Public aggregator (used by induction for a cell it already read)."""
        return self._aggregate(group_l1, strategy_id, records)

    def cross_family(self, strategy_id: str, *,
                     like=None) -> List[GroupStats]:
        """One strategy's evidence partitioned by the grouping anchor
        (problem class), structurally scoped to the reference ``like`` when
        one is given.

        The "learn once, apply elsewhere" view. With ``like=profile`` only
        executions in the SAME structural cell as the reference contribute,
        so an unrelated structure can neither be mixed into the statistic
        nor veto a genuine reproduction between two comparable regions.

        Partitioning is by the DERIVED problem CLASS, not by the free-text
        family label: two tasks carrying different labels but the same
        structural class belong together — treating the label as the split
        is what scattered comparable evidence across incomparable groups.

        With ``like=None`` there is no common structure to compare against:
        every executed attempt-scope fact of the strategy contributes, and
        the caller must treat the result as "each class's own behaviour"
        rather than as evidence of a shared structure."""
        by_class: Dict[str, List[ExecutionRecord]] = {}
        reference_cell = cell_token(like) if like is not None else None
        for rec in self.bank.query(strategy_id=strategy_id, memory=True):
            if not self._is_attempt_evidence(rec):
                continue
            if (reference_cell is not None
                    and cell_token(rec.profile_snapshot) != reference_cell):
                continue
            anchor = group_key(rec.profile_snapshot).split("|", 1)[0]
            by_class.setdefault(anchor, []).append(rec)
        return [self._aggregate(anchor, strategy_id, recs)
                for anchor, recs in sorted(by_class.items())]

    def rebuild_check(self) -> bool:
        """Consistency invariant: aggregating a full scan equals per-group
        aggregation (statistics are derivable from facts at any time).

        Groups are keyed by the DERIVED key of each record's own profile, so
        the invariant holds even when the stored index column is stale."""
        everything = [r for r in self.bank.all(memory=True) if r.source == "executed"]
        by_key: Dict[str, List[ExecutionRecord]] = {}
        for rec in everything:
            by_key.setdefault(group_key(rec.profile_snapshot), []).append(rec)
        for g, recs in by_key.items():
            via_group = self.group(g)
            via_scan: Dict[str, List[ExecutionRecord]] = {}
            for rec in recs:
                via_scan.setdefault(rec.strategy_id, []).append(rec)
            for sid, cell in via_group.items():
                other = self._aggregate(g, sid, via_scan.get(sid, []))
                if cell.to_dict() != other.to_dict():
                    return False
        return True

    # -- internals -----------------------------------------------------------

    @staticmethod
    def _aggregate(group: str, strategy_id: str,
                   records: Sequence[ExecutionRecord]) -> GroupStats:
        stats = GroupStats(group_key=group, strategy_id=strategy_id)
        if not records:
            return stats
        # Per-dimension sums over MEASURED values only, and only over
        # attempt-scope records: an unmeasured dimension never contributes
        # its placeholder zero, and a task-scope record never contaminates
        # attempt-scope statistics.
        sums: Dict[str, float] = {d: 0.0 for d in COST_DIMENSIONS}
        counts: Dict[str, int] = {d: 0 for d in COST_DIMENSIONS}
        # Runtime sums are kept PER PROVENANCE: "reported" (inner solve) and
        # "wall_proxy" (whole process) are different quantities, and a mean
        # over their mixture is a number about nothing.
        runtime_sums: Dict[str, float] = {}
        runtime_counts: Dict[str, int] = {}
        scale_mins: Dict[str, float] = {}
        scale_maxs: Dict[str, float] = {}
        for rec in _checked_records(records):
            if rec.measurement_scope != "attempt":
                continue
            stats.n += 1
            q = quality_score(rec)
            stats.quality_values.append(q)
            if rec.quality.get("feasible", False):
                stats.n_feasible += 1
            verdict = task_check_state(rec)
            if verdict is not None:
                stats.task_checks[verdict] = stats.task_checks.get(verdict, 0) + 1
            if rec.failures:
                stats.n_failures += 1
                if any(f.recovery_action for f in rec.failures):
                    stats.fallback_triggered += 1
            stats.execution_ids.append(rec.execution_id)
            measured = rec.cost.measured_dims()
            if "retries" in measured:
                stats.total_retries += rec.cost.retries
            for d in COST_DIMENSIONS:
                if d not in measured:
                    continue
                # Only a value from a trusted source counts as a measured
                # fact. A declared estimate or a single-side token figure is
                # skipped: it neither enters the mean nor supports a claim.
                if cost_eligibility(rec, d) != MEASURED:
                    continue
                sums[d] += getattr(rec.cost, d)
                counts[d] += 1
            if "solver_runtime_s" in measured:
                provenance = rec.solver_runtime_provenance or "wall_proxy"
                runtime_sums[provenance] = (runtime_sums.get(provenance, 0.0)
                                            + rec.cost.solver_runtime_s)
                runtime_counts[provenance] = runtime_counts.get(provenance, 0) + 1
            for feat, value in rec.profile_snapshot.scale_features.items():
                scale_mins[feat] = min(scale_mins.get(feat, float("inf")), value)
                scale_maxs[feat] = max(scale_maxs.get(feat, float("-inf")), value)
        if stats.n == 0:
            return stats
        stats.mean_quality = mean(stats.quality_values)
        stats.std_quality = pstdev(stats.quality_values) if stats.n > 1 else 0.0
        stats.n_measured = counts
        stats.solver_runtime_by_provenance = {
            p: {"n": float(runtime_counts[p]),
                "mean": runtime_sums[p] / runtime_counts[p]}
            for p in runtime_sums}
        stats.scale_ranges = {feat: (scale_mins[feat], scale_maxs[feat])
                              for feat in scale_mins}
        measured_dims = {d for d in COST_DIMENSIONS if counts[d] > 0}
        stats.mean_cost = CostVector(
            **{d: (sums[d] / counts[d] if counts[d] else 0.0)
               for d in COST_DIMENSIONS},
            measured=measured_dims)
        return stats
