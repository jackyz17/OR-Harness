"""Core data schemas for or_harness.

Four schemas define the whole system:

- :class:`ProblemProfile`   — what the problem looks like (structure, coupling).
- :class:`CostVector`       — five-dimensional execution cost, never collapsed at rest.
- :class:`ExecutionRecord`  — Execution Evidence storage unit: an append-only fact.
- :class:`StrategicEntry`   — Strategic Knowledge storage unit: a calibrated commitment.

There is deliberately NO ``Strategy`` schema. A strategy is an IDENTIFIER plus
whatever the memory that mentions it happens to record; the framework keeps no
built-in directory of methods, applicability conditions or fallback chains, so
it has nothing to validate an outer agent's method name against. Content about
a method lives on the evidence that used it (``ExecutionRecord``) or on the
claim induced from it (``StrategicEntry``) — never in a schema of its own.

Terminology discipline (do not blur):
  Execution Evidence Bank = episodic facts ("what actually happened"):
                    actual strategy / actual quality / actual cost / observed
                    failures / implementation artifacts. No generalization
                    claims. Append-only; only cost dimensions may be
                    backfilled.
  Strategic Knowledge Bank = generalized commitments ("what to do next
                    time"): expected quality / expected cost / expected
                    failure risk, with prediction intervals and calibration
                    tracking. New rules have immutable when/do/expect body
                    versions; evidence, checks and adopted uses are associated
                    separately. Independent transfer/boundary checks and
                    affected regressions control new-version availability.
                    Historical unversioned rows retain their original semantics.
                    Frozen decisive facts remain after evidence expiry.
  Conditional statistics = on-the-fly aggregation over the Evidence Bank,
                    never persisted, always rebuildable. It is arithmetic, not
                    knowledge. An entry that merely restates statistics is
                    redundant and must not be created.
  Structural group = family + feature bins; the similarity key for statistics.

Actual vs expected naming: facts store ACTUAL observations (``quality``,
``cost`` — alias properties ``actual_quality`` / ``actual_cost`` make this
explicit); knowledge stores EXPECTED quantities (``expected_quality_hat``,
``expected_cost_hat``, ``failure_prob`` — aliases ``expected_quality`` /
``expected_cost`` / ``expected_failure_risk``). Serialization keys never
change; the aliases are API-level clarifications only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Cost vector
# ---------------------------------------------------------------------------

COST_DIMENSIONS: Tuple[str, ...] = (
    "llm_tokens",
    "output_tokens",
    "tool_calls",
    "solver_runtime_s",
    "retries",
    "latency_s",
    # r12: the PRIMARY latency for a strategy decision — the remaining
    # wall-clock from the decision's ANCHOR to the END of the task,
    # covering the later modelling, coding, tool calls, solving, checking,
    # repair and retries. It is a DIFFERENT measurement from ``latency_s``
    # (one attempt's sandbox wall-clock): the old attempt cost is kept
    # under its own name and never renamed into this one.
    "remaining_latency_s",
)

#: Dimensions that measure a WALL-CLOCK SPAN and must NEVER be summed
#: across records. Two attempts' ``latency_s`` are disjoint spans, but
#: overlapping prediction ranges (and per-attempt figures measured against
#: an episode-level answer) would double-count if added. They are counted
#: as measured facts and reported individually, never accumulated.
#: The ACTIVE C prediction targets of the strategy-outcome protocol.
#: C predicts the resources needed to FINISH THE REMAINING TASK; one sandbox
#: attempt's ``latency_s`` and the solver's inner ``solver_runtime_s`` are
#: execution observations, not prediction targets. They stay in
#: ``COST_DIMENSIONS`` so historical facts remain readable and auditable,
#: but new wm-so/1 predictions may use ONLY these four and U/calibration
#: price only these four.
PREDICTED_COST_DIMENSIONS: Tuple[str, ...] = (
    "remaining_latency_s",
    "output_tokens",
    "tool_calls",
    "retries",
)

#: Historical observation dimensions that are NOT active prediction targets.
#: Kept for archived execution facts and diagnostics; never required from a
#: new agent prediction and never charged as the new four-dimensional C.
LEGACY_PREDICTION_COST_DIMENSIONS: Tuple[str, ...] = (
    "llm_tokens",
    "solver_runtime_s",
    "latency_s",
)

#: Provisional resource preferences for the active four-dimensional C in U.
#: These are engineering defaults, not fitted or experimentally optimal
#: weights. Keep them separate from legacy raw-cost scalarization below.
DEFAULT_PREDICTED_COST_WEIGHTS: Dict[str, float] = {
    "remaining_latency_s": 1.0,
    "output_tokens": 1.0,
    "tool_calls": 0.5,
    "retries": 0.5,
}

NON_CUMULATIVE_DIMENSIONS: Tuple[str, ...] = (
    "latency_s",
    "remaining_latency_s",
)

#: Legacy raw-cost scalarization/reporting defaults; never stored as facts.
#: Active strategy C uses DEFAULT_PREDICTED_COST_WEIGHTS independently.
DEFAULT_COST_WEIGHTS: Dict[str, float] = {
    "llm_tokens": 1.0,
    "output_tokens": 1.0,
    "tool_calls": 0.2,
    "solver_runtime_s": 0.5,
    "retries": 2.0,
    "latency_s": 0.1,
    # The primary end-to-end latency: weighted like the other wall-clock
    # dimension, NOT on top of it (a decision prices ONE latency, and the
    # two wall-clock dimensions are never added into one another).
    "remaining_latency_s": 0.1,
}


@dataclass
class CostVector:
    """Raw resource dimensions with an explicit measurement mask.

    Stored raw, never folded into a scalar at rest. Execution ``retries``
    is THIS attempt's increment: 0 for the first real attempt of a task and
    episode, 1 for each subsequent attempt, even after a method/solver
    change. Three attempts store 0/1/1 and sum to 2. A failed first attempt
    is still the baseline. A world-model remaining-cost prediction instead
    estimates additional attempts AFTER its bound attempt (2/1/0 actuals
    for decisions before those three attempts); it may be fractional.
    ``llm_tokens`` is unknown at execution time (the harness owns the LLM)
    and is backfilled later via ``orx record --override llm_tokens=...``.
    It keeps the input-plus-output accounting total. ``output_tokens`` is
    the execution model's generated tokens; strategy C predicts this over
    the decision-to-task-end window, separately from raw token budgets.

    Unknown vs measured-zero is carried by ``measured`` (the set of
    dimensions actually measured). A placeholder zero for an unmeasured
    dimension is NEVER evidence of cheapness: consumers must consult
    :meth:`measured_dims` and exclude unmeasured dimensions from means,
    errors, and comparisons. ``measured=None`` marks legacy data (payloads
    written before this field existed); the value-level inference in
    :meth:`measured_dims` keeps non-zero legacy values usable (including
    already-backfilled non-zero ``llm_tokens``) while unconfirmable legacy
    zeros stay unknown.
    """

    llm_tokens: float = 0.0
    tool_calls: float = 0.0
    solver_runtime_s: float = 0.0
    retries: float = 0.0
    latency_s: float = 0.0
    remaining_latency_s: float = 0.0
    #: Measured-dimension mask. ``None`` = legacy/unmarked data.
    measured: Optional[Set[str]] = None
    # Append after existing constructor fields for positional compatibility.
    output_tokens: float = 0.0

    def measured_dims(self) -> Set[str]:
        """Dimensions confirmed measured.

        Legacy inference (``measured is None``): any non-zero value can only
        come from a measurement — including non-zero ``llm_tokens`` that
        older harnesses already backfilled — while zero values cannot be
        confirmed and stay unknown. This is value-level, not dimension-level:
        legacy non-zero tokens are NOT excluded.
        """
        if self.measured is not None:
            return {d for d in self.measured if d in COST_DIMENSIONS}
        return {d for d in COST_DIMENSIONS if getattr(self, d) != 0.0}

    def mark_measured(self, *dims: str) -> None:
        """Explicitly mark dimensions measured (e.g. after backfill)."""
        m = self.measured_dims()
        m.update(dims)
        self.measured = m

    def to_dict(self) -> Dict[str, float]:
        return {d: float(getattr(self, d)) for d in COST_DIMENSIONS}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CostVector":
        if not isinstance(data, dict):
            raise ValueError("CostVector must be a JSON object")
        vector = cls(**{d: float(data.get(d, 0.0)) for d in COST_DIMENSIONS})
        raw_measured = data.get("measured")
        if isinstance(raw_measured, (list, tuple, set)):
            vector.measured = {str(d) for d in raw_measured if d in COST_DIMENSIONS}
        return vector

    def scalarize(self, weights: Optional[Dict[str, float]] = None,
                  norms: Optional[Dict[str, float]] = None) -> float:
        """Weighted sum of (optionally normalized) dimensions.

        Normalization divisors default to 1.0 (raw units). Callers that want
        scale-free comparison should pass per-dimension norms (e.g. running
        maxima). Weights are configurable, never hard-coded at call sites.
        Unmeasured dimensions carry placeholder zeros here — callers doing
        selection-time comparison must pass weights restricted to the
        comparable (commonly measured) dimensions, so missing data never
        scores as cheap.
        """
        w = dict(DEFAULT_COST_WEIGHTS if weights is None else weights)
        n = norms or {}
        total = 0.0
        for d in COST_DIMENSIONS:
            divisor = float(n.get(d, 1.0)) or 1.0
            total += float(w.get(d, 0.0)) * (float(getattr(self, d)) / divisor)
        return total


# ---------------------------------------------------------------------------
# Prediction snapshot (pre-execution expectation, for feedback alignment)
# ---------------------------------------------------------------------------

#: Provenance labels for a prediction snapshot. ``entry`` = a matching
#: StrategicEntry's expectation; ``stats`` = conditional statistics over the
#: Execution Evidence Bank (a recount, weaker evidence); ``unknown`` = no
#: usable evidence (no data, or data out of scope/scale).
SNAPSHOT_SOURCES = ("entry", "stats", "unknown")


@dataclass
class PredictionSnapshot:
    """The prediction ACTUALLY used before execution, frozen at that time.

    Cost-side feedback alignment: an execution is compared against the
    expectation that informed its choice — never against whatever estimate
    happens to be current after the fact. Fields:

    - ``strategy_id``: the strategy this snapshot predicted for.
    - ``expected_cost``: expected CostVector (with per-dimension measured
      mask), or ``None`` when there is no usable evidence — unknown is never
      represented as a placeholder zero.
    - ``source``: ``entry`` / ``stats`` / ``unknown``.
    - ``measurement_scope``: what the expectation covers (``attempt``).
      Predictions must reuse the same scope as the historical records they
      were estimated from and as the execution they will be checked against.
    - ``support_n``: total supporting executions; ``support_per_dim``: the
      per-dimension effective sample counts — total support never masquerades
      as per-dimension support.
    - ``evidence_refs``: lightweight provenance (entry id / execution ids),
      no strict reference-integrity dependency.
    - ``note``: lightweight explanation (e.g. scale mismatch, insufficient
      evidence). Post-modeling information never enters this snapshot.
    """

    strategy_id: str
    expected_cost: Optional[CostVector] = None
    source: str = "unknown"
    measurement_scope: str = "attempt"
    support_n: int = 0
    support_per_dim: Dict[str, int] = field(default_factory=dict)
    evidence_refs: List[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "expected_cost": (self.expected_cost.to_dict()
                              if self.expected_cost is not None else None),
            "cost_measured": (sorted(self.expected_cost.measured)
                              if self.expected_cost is not None
                              and self.expected_cost.measured is not None
                              else None),
            "source": self.source,
            "measurement_scope": self.measurement_scope,
            "support_n": int(self.support_n),
            "support_per_dim": {d: int(n) for d, n in
                                self.support_per_dim.items()},
            "evidence_refs": list(self.evidence_refs),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictionSnapshot":
        if not isinstance(data, dict) or not data.get("strategy_id"):
            raise ValueError("PredictionSnapshot.strategy_id is required")
        source = str(data.get("source", "unknown"))
        if source not in SNAPSHOT_SOURCES:
            raise ValueError(f"PredictionSnapshot.source must be one of {SNAPSHOT_SOURCES}")
        raw_cost = data.get("expected_cost")
        expected_cost = (CostVector.from_dict(raw_cost)
                         if isinstance(raw_cost, dict) else None)
        raw_measured = data.get("cost_measured")
        if expected_cost is not None and isinstance(raw_measured, list):
            expected_cost.measured = {str(d) for d in raw_measured
                                      if d in COST_DIMENSIONS}
        return cls(
            strategy_id=str(data["strategy_id"]),
            expected_cost=expected_cost,
            source=source,
            measurement_scope=str(data.get("measurement_scope", "attempt")),
            support_n=int(data.get("support_n", 0)),
            support_per_dim={str(d): int(n) for d, n in
                             (data.get("support_per_dim") or {}).items()},
            evidence_refs=[str(r) for r in (data.get("evidence_refs") or [])],
            note=str(data.get("note", "")),
        )


def is_finite_number(value: Any) -> bool:
    """Whether ``value`` converts to a finite float (shared payload rule).

    Single source for the numeric-finiteness check the prediction-payload
    validators used to copy into five modules. Booleans and non-numeric
    values are not finite numbers here.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return False
    return f == f and abs(f) != float("inf")


def is_probability(value: Any) -> bool:
    """Whether ``value`` is a finite number in [0, 1] (shared rule)."""
    return is_finite_number(value) and 0.0 <= float(value) <= 1.0


def accumulate_measured_costs(costs, total: Dict[str, float],
                              n_measured: Dict[str, int]) -> None:
    """Shared measured-only accumulation kernel (mutates ``total`` /
    ``n_measured``).

    Used by both cost-consumption views (``task_cost_summary`` and
    ``BudgetLedger.consumption``) so the arithmetic can never drift apart:
    cumulative dimensions sum over MEASURED values only; ``latency_s`` is
    counted as measured but never summed (per-attempt fact). The two views
    differ in WHICH items they aggregate — that stays with the callers.
    """
    for cost in costs:
        measured = cost.measured_dims()
        for dim in COST_DIMENSIONS:
            if dim in measured:
                n_measured[dim] += 1
                if dim not in NON_CUMULATIVE_DIMENSIONS:
                    total[dim] += getattr(cost, dim)


#: Dimensions that are COMPONENTS of another dimension. Charging both the
#: part and the whole would double-bill the same spend, so when the
#: CONTAINER is measured by the same record/prediction the component is not
#: charged on top of it. The component is still recorded and reported (its
#: own diagnostic value is real); it is only removed from the UTILITY cost,
#: never deleted.
COMPONENT_COST_DIMENSIONS: Dict[str, str] = {
    "solver_runtime_s": "remaining_latency_s",
}


def chargeable_dimensions(measured: Set[str]) -> Set[str]:
    """``measured`` with COMPONENT dimensions dropped when their container is
    also measured — never bill the part and the whole.

    A component whose container is NOT measured stays chargeable: it is then
    the only thing measured about that spend, so dropping it would let the
    cost disappear. The drop is per record/prediction; the ORIGINAL set is
    untouched, so reporting can still show both facts.
    """
    drop = {comp for comp, container in COMPONENT_COST_DIMENSIONS.items()
            if comp in measured and container in measured}
    return set(measured) - drop


def cost_error_per_dim(predicted: "CostVector", actual: "CostVector"
                       ) -> Dict[str, Dict[str, float]]:
    """Per-dimension cost error, both-sides-measured only (shared kernel).

    Used by the legacy record-chain feedback (``compute_cost_feedback``)
    and the world-model prediction comparison alike, so the two contracts
    agree on the arithmetic: a dimension participates only when BOTH sides
    measured it; a pair of placeholder zeros teaches nothing and is
    skipped; the error is the absolute log-ratio. Dimensions present on
    only one side are the caller's responsibility to report."""
    per_dim: Dict[str, Dict[str, float]] = {}
    for dim in predicted.measured_dims() & actual.measured_dims():
        p = getattr(predicted, dim)
        a = getattr(actual, dim)
        if p <= 0 and a <= 0:
            continue  # both placeholders: nothing to learn
        per_dim[dim] = {
            "predicted": round(p, 6),
            "actual": round(a, 6),
            "log_error": round(abs(math.log(max(a, 1e-9)
                                            / max(p, 1e-9))), 4),
        }
    return per_dim


def compute_cost_feedback(snapshot: Optional["PredictionSnapshot"],
                          actual_strategy_id: str,
                          actual_scope: str,
                          actual_cost: "CostVector") -> Optional[Dict[str, Any]]:
    """Compute cost feedback from the frozen snapshot and the actual cost.

    Pure function (no storage access) shared by the record chain and by
    backfill-time re-computation, so a later ``update_cost`` keeps any
    persisted feedback consistent with the amended actual value.

    Feedback is produced only when:
    - a snapshot with a concrete expected cost exists;
    - the snapshot's strategy equals the actual strategy (A never audits B);
    - the snapshot's scope equals the record's scope (an attempt never
      audits a task-scope prediction);
    - a dimension is measured on BOTH sides (prediction side included — an
      unmeasured predicted zero never fabricates an error against a measured
      actual).
    Otherwise returns None — no pseudo-errors.
    """
    if snapshot is None or snapshot.expected_cost is None:
        return None
    if snapshot.strategy_id != actual_strategy_id:
        return None
    if snapshot.measurement_scope != actual_scope:
        return None
    per_dim = cost_error_per_dim(snapshot.expected_cost, actual_cost)
    if not per_dim:
        return None
    return {
        "source": snapshot.source,
        "measurement_scope": snapshot.measurement_scope,
        "support_n": snapshot.support_n,
        "support_per_dim": dict(snapshot.support_per_dim),
        "per_dimension": per_dim,
    }


# ---------------------------------------------------------------------------
# Problem profile
# ---------------------------------------------------------------------------

#: Coupling dimensions of a ProblemProfile, all floats in [0, 1]; ``None``
#: means "unknown" and bins to its own bucket.
COUPLING_FEATURES: Tuple[str, ...] = (
    "semantic_coupling",
    "resource_coupling",
    "temporal_coupling",
    "route_complexity",
)

#: The MEASURABLE subset — the only dimensions that may condition statistics.
#: ``resource_coupling`` / ``temporal_coupling`` / ``route_complexity`` are
#: derived from structure (CIR > model > spec), so every task's value is
#: reproducible from its own artifacts. ``semantic_coupling`` is never
#: derived — it is whatever number the harness typed — so it stays a profile
#: attribute (understanding, self-judgment) and is deliberately kept OUT of
#: grouping keys and predicates: an unverifiable input must not split the
#: evidence, and an entry carrying it could never match a task where it was
#: not supplied.
GROUPING_FEATURES: Tuple[str, ...] = (
    "resource_coupling",
    "temporal_coupling",
    "route_complexity",
)

#: Structural grouping edges — the SAME four intervals the framework used
#: before the scope ladder was retired. Restoring them restores "structurally
#: similar evidence is what gets aggregated", WITHOUT restoring the ladder
#: lifecycle (no levels, no scope_of, no widen/tighten, no automatic
#: re-scoping): widening a claim's structure is the harness's judgment, not
#: a framework command.
#:
#: The trade-off is accepted deliberately: when a family's executions scatter
#: across cells, a cell may hold too few samples to form a claim — the
#: statistics remain visible, no knowledge is created, and no automatic
#: cell-merging is attempted. (Merging is what produced claims that averaged
#: opposite behaviours into a single "0.55".)
BIN_EDGES: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

#: Bucket label for a grouping dimension with no measured value. Unknown is
#: its OWN cell; it is never pooled with measured evidence, and (unlike the
#: pre-ladder-retirement behaviour, which simply omitted the dimension and so
#: matched everything) it does not silently widen a claim's applicability.
UNKNOWN_BUCKET = "unknown"

SCALE_FEATURES: Tuple[str, ...] = (
    "n_vars",
    "n_constraints",
    "n_int_vars",
    "density",
)

PROFILE_SOURCES = ("harness_supplied", "derived")


@dataclass
class ProblemProfile:
    """Structural portrait of one task.

    Coupling dimensions may be supplied directly by the harness (which may
    already understand the problem upstream) or derived deterministically by
    the profiler from a structured spec or model representation.
    """

    problem_id: str
    family: str
    #: Structural PROBLEM CLASS (an anchor of the grouping key). Unlike
    #: ``family`` (a free-text label the caller types), this is derived from
    #: what the task IS — integer-vs-continuous decisions and index shape —
    #: so structurally comparable tasks land in one cell whatever labels
    #: they carry. It is stored when derived and recomputed on read when a
    #: legacy record has none (see :func:`problem_class`), so old evidence
    #: is never silently dropped from the statistics.
    problem_class: Optional[str] = None
    scale_features: Dict[str, float] = field(default_factory=dict)
    semantic_coupling: Optional[float] = None
    resource_coupling: Optional[float] = None
    temporal_coupling: Optional[float] = None
    route_complexity: Optional[float] = None
    risk_features: Dict[str, Any] = field(default_factory=dict)
    source: str = "derived"
    annotations: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "family": self.family,
            "problem_class": self.problem_class,
            "scale_features": {k: float(v) for k, v in self.scale_features.items()},
            **{f: getattr(self, f) for f in COUPLING_FEATURES},
            "risk_features": self.risk_features,
            "source": self.source,
            "annotations": self.annotations,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProblemProfile":
        if not isinstance(data, dict):
            raise ValueError("ProblemProfile must be a JSON object")
        for key in ("problem_id", "family"):
            if not data.get(key):
                raise ValueError(f"ProblemProfile.{key} is required")
        source = data.get("source", "derived")
        if source not in PROFILE_SOURCES:
            raise ValueError(f"ProblemProfile.source must be one of {PROFILE_SOURCES}")

        def _opt_float(name: str) -> Optional[float]:
            v = data.get(name)
            return None if v is None else float(v)

        return cls(
            problem_id=str(data["problem_id"]),
            family=str(data["family"]),
            problem_class=(str(data["problem_class"])
                           if data.get("problem_class") else None),
            scale_features={k: float(v) for k, v in (data.get("scale_features") or {}).items()},
            semantic_coupling=_opt_float("semantic_coupling"),
            resource_coupling=_opt_float("resource_coupling"),
            temporal_coupling=_opt_float("temporal_coupling"),
            route_complexity=_opt_float("route_complexity"),
            risk_features=dict(data.get("risk_features") or {}),
            source=source,
            annotations=dict(data.get("annotations") or {}),
        )


# ---------------------------------------------------------------------------
# Structural grouping (evidence sets)
# ---------------------------------------------------------------------------

def bin_label(value: Optional[float],
              edges: Tuple[float, ...] = BIN_EDGES) -> str:
    """The interval label a grouping-dimension value falls into.

    Edges are inclusive on both sides (``[0.25, 0.50]`` contains 0.25), with
    the top interval closed so a value of exactly 1.0 lands in the last cell.
    ``None`` (unmeasured) labels as :data:`UNKNOWN_BUCKET` — its own cell.
    Exact edge values are binary-exact (0.25, 0.5, 0.75, 1.0), so this
    quantization introduces no rounding drift.
    """
    if value is None:
        return f"[{UNKNOWN_BUCKET}]"
    v = min(max(float(value), edges[0]), edges[-1])
    for lo, hi in zip(edges, edges[1:]):
        if lo <= v <= hi and (v < hi or hi == edges[-1]):
            return f"[{lo:.2f},{hi:.2f}]"
    return f"[{edges[-2]:.2f},{edges[-1]:.2f}]"


#: The problem CLASSES the grouping key understands. A class is a coarse
#: structural type, not a business label: it answers "what KIND of model is
#: this" (pure continuous / mixed-integer / network / scheduling), which is
#: what decides whether one task's solving method is comparable to another's.
PROBLEM_CLASSES: Tuple[str, ...] = (
    "pure_lp", "milp", "network", "scheduling", "mixed", "unknown")


def problem_class(profile: "ProblemProfile") -> str:
    """The structural PROBLEM CLASS of a profile (a grouping anchor).

    Derived from what the task IS, never from the free-text ``family``:

    * a stored ``problem_class`` (written when the profile was built from a
      model/spec) is authoritative and returned as-is;
    * otherwise it is DERIVED from the scale features and index signals the
      profile carries, so a LEGACY record (written before this field
      existed) still lands in a meaningful class instead of vanishing.

    The classification is deliberately coarse and honest. A profile with NO
    structural signal at all is ``unknown`` — never guessed into ``pure_lp``
    (an unmeasured model is not a known continuous one), and ``unknown`` is
    its OWN anchor so it can never be pooled with a measured class.
    """
    stored = getattr(profile, "problem_class", None)
    if stored and str(stored).strip():
        return str(stored).strip().lower()

    scale = getattr(profile, "scale_features", None) or {}
    n_int = scale.get("n_int_vars")
    tc = getattr(profile, "temporal_coupling", None)
    rx = getattr(profile, "route_complexity", None)

    if n_int is not None and math.isfinite(float(n_int)) and float(n_int) >= 0:
        has_int = float(n_int) > 0
    else:
        has_int = None  # unknown integer structure

    network = rx is not None and float(rx) > 0.0
    scheduling = tc is not None and float(tc) > 0.0

    # Network and scheduling are BOTH stronger signals than integer-ness:
    # a network-flow or time-indexed model is its own method family whether
    # or not it also carries integers.
    if network and scheduling:
        return "mixed"
    if network:
        return "network"
    if scheduling:
        return "scheduling"
    annotations = getattr(profile, "annotations", None) or {}
    linearity = annotations.get("linearity") or (
        ((annotations.get("profiling") or {}).get("problem_class") or {}).get("linearity"))
    if has_int is None or str(linearity or "").strip().lower() != "linear":
        return "unknown"
    return "milp" if has_int else "pure_lp"


def group_key(profile: ProblemProfile) -> str:
    """Similarity key of one evidence set: problem class + structural cells.

    One (problem_class, structural cell, method) triple is one evidence set
    — the observations that may be aggregated together. The anchor is the
    **PROBLEM CLASS** (a structural type derived from integer-vs-continuous
    decisions and index shape), NOT the harness-supplied ``family`` label.
    "family" is a free-text word the caller types ("inventory", "generic",
    "planning"); two tasks whose structure is identical were being split
    into different cells merely because that word differed, which is how ten
    tasks scattered across eight cells and no claim could form. The class is
    derived from what the task IS, so structurally comparable tasks share a
    cell regardless of the label.

    Structure is the legacy four-interval quantization of the measurable
    coupling dims, so evidence from structurally incomparable regions is
    never pooled (the defect that averaged a Q=1.0 region and a Q=0.1 region
    into one claim).
    """
    parts: List[str] = [f"class={problem_class(profile)}"]
    short = {"resource_coupling": "rc", "temporal_coupling": "tc",
             "route_complexity": "rx"}
    for f in GROUPING_FEATURES:
        parts.append(f"{short[f]}{bin_label(getattr(profile, f))}")
    return "|".join(parts)


def bin_interval(label: str) -> Optional[Tuple[float, float]]:
    """Numeric bounds of a bin label, or None for the unknown bucket."""
    if label == f"[{UNKNOWN_BUCKET}]":
        return None
    lo, hi = label.strip("[]").split(",")
    return (float(lo), float(hi))


def evidence_predicates(records: Sequence["ExecutionRecord"],
                        family: Optional[str] = None) -> Dict[str, Any]:
    """The applicability of a claim, read off the evidence supporting it.

    One predicate per grouping dimension: the structural CELL the supporting
    executions occupy — ``[lo, hi]`` for a measured cell, or the string
    :data:`UNKNOWN_BUCKET` when none of them measured the dimension. Read off
    the cell (not a cross-sample min/max span) so that applicability says
    exactly what was demonstrated: the observed range could otherwise stretch
    across structurally incomparable regions merely because samples sat at
    both ends, and precision loss during rounding once made a claim fail to
    match its own supporting executions.

    ``family`` is the scope key of the evidence set. Callers that already
    know the family (induction) pass it explicitly; otherwise it is read off
    the first record.
    """
    if not records:
        return {}
    predicates: Dict[str, Any] = {
        "family": family or records[0].profile_snapshot.family}
    for f in GROUPING_FEATURES:
        labels = {bin_label(getattr(r.profile_snapshot, f)) for r in records}
        measured = sorted(l for l in labels if l != f"[{UNKNOWN_BUCKET}]")
        if len(measured) == 1:
            lo, hi = bin_interval(measured[0])
            predicates[f] = [lo, hi]
        elif len(measured) > 1:
            # A mixed measured set can only arise when the caller pooled
            # across cells; widening to the envelope keeps the predicate
            # honest about what was covered.
            bounds = [bin_interval(l) for l in measured]
            predicates[f] = [min(b[0] for b in bounds),
                             max(b[1] for b in bounds)]
        else:
            # Every supporting execution left this dimension unmeasured:
            # the claim says nothing about it — and must NOT match tasks
            # that DO have a measured value there.
            predicates[f] = f"[{UNKNOWN_BUCKET}]"
    return predicates


def pattern_hash(predicates: Dict[str, Any], strategy_id: str = "") -> str:
    """Stable hash of a predicate set (used for cold-archive dedup)."""
    blob = json.dumps({"strategy": strategy_id, "predicates": predicates},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Task-result checks (a fact ABOUT an execution, not a rewrite of it)
# ---------------------------------------------------------------------------

#: The task-check verdicts, mirrored here so consumers never import the
#: verification module (which owns the evaluation) just to compare a string.
TASK_CHECK_STATES = ("passed", "failed", "insufficient")


def task_check_state(record: Any) -> Optional[str]:
    """The TASK-RESULT verdict attached to an execution, or None.

    ``None`` means NO task check was ever run for this execution — a
    different fact from ``insufficient`` (a check ran and could not decide),
    and different again from ``passed``/``failed``. Consumers must keep them
    apart: an unchecked execution keeps its historical behaviour (nothing
    changes for every record recorded before this channel existed), while a
    ``failed`` one is an answer CONFIRMED not to satisfy the task and must
    stop counting as a success sample without leaving the evidence set.

    Reads ``execution_features.task_check.state``; a malformed annotation
    (missing/unknown state) is reported as ``None`` rather than guessed —
    an unreadable verdict is an absent verdict.

    Accepts an ``ExecutionRecord`` or its ``to_dict()`` payload.
    """
    if isinstance(record, dict):
        features = record.get("execution_features") or {}
    else:
        features = getattr(record, "execution_features", None) or {}
    block = features.get("task_check")
    if not isinstance(block, dict):
        return None
    state = block.get("state")
    return str(state) if state in TASK_CHECK_STATES else None


def task_check_block(record: Any) -> Optional[Dict[str, Any]]:
    """The full task-check annotation of an execution, or None.

    The state alone is enough to gate a statistic; the full block is what a
    reader needs to see WHY (diffs, scope, what was not checked)."""
    if isinstance(record, dict):
        features = record.get("execution_features") or {}
    else:
        features = getattr(record, "execution_features", None) or {}
    block = features.get("task_check")
    return dict(block) if isinstance(block, dict) else None


def task_effective_quality(record: Any, observed: float) -> float:
    """The quality an execution may contribute, given its task check.

    The ONE rule every quality consumer shares, so recall, statistics, the
    world-model feedback and the calibration summary cannot disagree:

    - ``failed`` → ``0.0``: the answer was checked and does NOT satisfy the
      task, so it is a zero-quality observation however optimal the solver's
      own model was. It stays in the evidence set (the cost is real, the
      failure is raw material) — it just cannot be a success sample.
    - ``passed`` / ``insufficient`` / ``None`` → the observed value
      unchanged. A check that could not decide is NOT evidence of failure,
      and an unchecked execution is not retroactively demoted.
    """
    return 0.0 if task_check_state(record) == "failed" else observed


# ---------------------------------------------------------------------------
# knowledge claims (ONE structured claim per entry)
# ---------------------------------------------------------------------------
#
# Publication is a VERIFICATION gate, not a task-count gate. The number of
# independent tasks behind a claim is reported as a fact (``distinct_tasks``)
# so a reader can weigh it; it is deliberately NOT a threshold constant —
# two tasks are not a proof, and a single task can reveal a conditional
# method with a derivation behind it. The agent judges that, not a counter.


def copy_any_list(raw: Any) -> List[Any]:
    """A defensive shallow-ish copy of a JSON list payload."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: List[Any] = []
    for item in raw:
        if isinstance(item, dict):
            out.append(dict(item))
        elif isinstance(item, (list, tuple)):
            out.append(list(item))
        else:
            out.append(item)
    return out


def _deep_normalize(value: Any) -> Any:
    """A recursive copy of a JSON value (dicts/lists copied, scalars kept)."""
    if isinstance(value, dict):
        return {str(k): _deep_normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_deep_normalize(v) for v in value]
    return value


def normalize_claim(raw: Any) -> Dict[str, Any]:
    """Normalize a stored CLAIM WITHOUT validating it.

    Used on the read path (``from_dict`` / ``to_dict``): a claim that was
    never submitted through :func:`validate_claim` (a migrated legacy host,
    a hand-written payload) must ROUND-TRIP unchanged rather than be dropped
    or rejected. Validation belongs to the WRITE path."""
    data = dict(raw) if isinstance(raw, dict) else {}
    conditions = data.get("conditions")
    if not isinstance(conditions, dict):
        conditions = {}
    evidence = data.get("evidence")
    if not isinstance(evidence, (list, tuple)):
        evidence = []
    return {
        "text": str(data.get("text") or ""),
        "kind": (str(data["kind"]) if data.get("kind") is not None else None),
        "subject": (str(data["subject"])
                    if data.get("subject") is not None else None),
        "conditions": _deep_normalize(conditions),
        "evidence": _deep_normalize(list(evidence)),
        "method": (_deep_normalize(data["method"])
                   if isinstance(data.get("method"), dict) else None),
        # DERIVED identity travels with the claim and MUST survive a storage
        # round trip: dropping it empties the evidence identity a consumer
        # needs to judge the claim.
        **{key: _deep_normalize(data[key])
           for key in ("tasks", "strategy_ids", "family", "cell")
           if key in data},
    }


def validate_claim(raw: Any) -> Dict[str, Any]:
    """Normalize and validate ONE knowledge claim (the WRITE path).

    The entry is the unit of a knowledge claim: an independently revisable,
    verifiable, recallable assertion. The minimal field constraint (an
    arbitrary JSON container is refused):

    - ``text``: non-empty statement of the method knowledge — the how, the
      conditions, the expected effect, and where it stops, in the author's
      words;
    - ``evidence``: at least one ``{"execution_id", "role"}`` entry grounding
      the claim. The role names the part that evidence plays (free string:
      ``dropped``/``preserved``, ``before``/``after``, ``strategy_a``, ...);
      the references are historical and may expire.
    - ``kind``: optional free string (e.g. ``rule``/``repair``/
      ``cost_saving``) — a hint for the reader, never a scored taxonomy;
    - ``subject``: optional free-form subject for a claim that does not
      belong to one strategy (e.g. ``principle:cross_period_state``);
    - ``conditions``: optional predicates (+ optional note) narrowing the
      claim; when absent the entry's ``pattern.predicates`` apply;
    - ``method``: optional ``{name, steps, why?, fallback?}`` — the recorded
      method content, when the claim states it structurally.
    """
    if not isinstance(raw, dict):
        raise ValueError("a claim must be a JSON object")
    text = str(raw.get("text") or raw.get("claim") or "").strip()
    if not text:
        raise ValueError("a claim requires a non-empty 'text'")
    evidence_raw = raw.get("evidence")
    if not isinstance(evidence_raw, (list, tuple)) or not evidence_raw:
        raise ValueError("a claim requires a non-empty 'evidence' list of "
                         "{execution_id, role} references")
    evidence: List[Dict[str, Any]] = []
    for item in evidence_raw:
        if not isinstance(item, dict):
            raise ValueError("every claim evidence entry must be an object "
                             "with 'execution_id' and 'role'")
        execution_id = str(item.get("execution_id") or "").strip()
        role = str(item.get("role") or "").strip()
        if not execution_id:
            raise ValueError("claim evidence entry is missing 'execution_id'")
        if not role:
            raise ValueError(f"claim evidence entry {execution_id} is missing "
                             "'role' (the part this evidence plays in the "
                             "claim)")
        evidence.append({"execution_id": execution_id, "role": role})
    conditions_raw = raw.get("conditions")
    conditions: Dict[str, Any] = {}
    if conditions_raw is not None:
        if not isinstance(conditions_raw, dict):
            raise ValueError("claim 'conditions' must be an object")
        predicates = conditions_raw.get("predicates")
        conditions = {
            "predicates": (dict(predicates)
                           if isinstance(predicates, dict) else {}),
            "note": (str(conditions_raw["note"])
                     if conditions_raw.get("note") else None),
        }
    kind = raw.get("kind") or raw.get("source")
    if kind is not None:
        kind = str(kind)
    subject = (str(raw["subject"]).strip()
               if str(raw.get("subject") or "").strip() else None)
    claim = {
        "text": text,
        "kind": kind,
        "subject": subject,
        "conditions": conditions,
        "evidence": evidence,
        "method": (_deep_normalize(raw["method"])
                   if isinstance(raw.get("method"), dict) else None),
    }
    # DERIVED identity travels with the claim. The caller never submits these
    # (they are read off the recorded facts), but a round-trip through storage
    # MUST preserve them: dropping them silently emptied the evidence identity
    # a consumer needs to judge the claim.
    for derived in ("tasks", "strategy_ids", "family", "cell"):
        if derived in raw:
            value = raw.get(derived)
            if isinstance(value, (list, tuple)):
                claim[derived] = [str(v) for v in value]
            elif value is None:
                claim[derived] = None
            else:
                claim[derived] = str(value)
    return claim


def claim_text(entry: "StrategicEntry") -> str:
    """The entry's stated claim text (empty when it states none)."""
    if entry.rule and entry.rule.get('body'):
        return "\n".join(str(entry.rule['body'][k]) for k in ('when','do','expect'))
    return str(((entry.claim or {}).get("text")) or "")


def claim_scope_tasks(entry: "StrategicEntry") -> Set[str]:
    """The distinct tasks the entry's verification actually covered.

    Read from the verdict's ``scope.tasks``; a verdict without a scope block
    (legacy or hand-written) falls back to the evidence's own task list so
    the gate stays decidable rather than defaulting to "pass"."""
    scope = (entry.verification or {}).get("scope") or {}
    tasks = {str(t) for t in (scope.get("tasks") or []) if str(t)}
    if tasks:
        return tasks
    if entry.rule and 'evidence' in entry.rule:
        return {str(e['task_id']) for e in entry.rule['evidence'] if e.get('task_id')}
    return {str(t) for t in ((entry.claim or {}).get("tasks") or []) if str(t)}


def claim_evidence_refs(entry: "StrategicEntry") -> List[Dict[str, Any]]:
    """The ``{execution_id, role}`` references grounding the claim."""
    evidence = (entry.rule or {}).get('evidence', (entry.claim or {}).get("evidence"))
    return list(evidence) if isinstance(evidence, list) else []


#: Predicate keys this framework can EVALUATE against a profile. ``family``
#: is the evidence scope label; the grouping features are the structural
#: coupling cells. Anything OUTSIDE this set is a SEMANTIC condition a code
#: path cannot decide (`problem_class`/`task_family`/`structure`/free text a
#: claim author wrote): such a key is never silently treated as satisfied, so
#: an entry whose applicability cannot be evaluated is not presented as
#: applying ("default deny", refined by :func:`classify_applicability` into
#: the separate ``unknown`` state).
SUPPORTED_PREDICATE_KEYS: Tuple[str, ...] = ("family",) + GROUPING_FEATURES


def unsupported_predicate_keys(predicates: Dict[str, Any]) -> List[str]:
    """The keys a predicate set carries that this framework cannot evaluate.

    Empty when every key is a structural/semantic condition the matching
    machinery understands. A non-empty result means the predicate set holds
    conditions only an agent can judge by reading them — the framework
    reports that as ``unknown`` rather than defaulting them to ``True``.
    """
    return sorted(k for k in (predicates or {})
                  if k not in SUPPORTED_PREDICATE_KEYS)


def profile_matches(profile: ProblemProfile, predicates: Dict[str, Any]) -> bool:
    """True when the profile DEFINITELY satisfies every predicate.

    An ``unknown`` predicate matches ONLY an unmeasured profile value on that
    dimension: "we never measured this" is not evidence that the structure is
    similar, so an unknown-cell claim must not be applied to a task whose
    structure is known (nor the reverse). A missing predicate still means
    "no constraint on this dimension" (harness-authored predicates).

    A predicate set carrying a key the framework cannot EVALUATE returns
    False: an unverifiable condition is never defaulted to satisfied. The
    refined callers use :func:`classify_applicability` to separate "this
    conflicts" from "this cannot be decided".

    This is a MACHINE structural check, never semantic applicability: a
    rule's full condition is its ``when`` paragraph, which only the agent
    can judge. An EMPTY predicate set is vacuously true HERE because it
    states no machine constraint (the evidence-window filters in
    ``api._newer_evidence_count`` / ``conditions.available_entry_ids`` rely
    on that); applicability code must use
    :func:`or_harness.strategy.applicability.machine_applicability`, where
    empty means ``not_specified`` and never "applies"."""
    if unsupported_predicate_keys(predicates):
        return False
    family_pred = predicates.get("family")
    if family_pred is not None and profile.family != family_pred:
        return False
    for f in GROUPING_FEATURES:
        if f not in predicates:
            continue
        pred = predicates[f]
        v = getattr(profile, f)
        if isinstance(pred, str):
            if v is not None:
                return False
            continue
        lo, hi = (float(x) for x in pred)
        if v is None or not (lo <= float(v) <= hi):
            return False
    return True


def predicates_cover(outer: Dict[str, Any], inner: Dict[str, Any]) -> bool:
    """True when every profile matching ``inner`` also matches ``outer``.

    A semantic key the framework cannot evaluate can only be covered by an
    IDENTICAL key (no interval logic applies to it), so it is compared for
    equality first; a mismatch means ``outer`` says something ``inner`` does
    not demonstrate."""
    for key in unsupported_predicate_keys(outer):
        if outer.get(key) != inner.get(key):
            return False
    if "family" in outer and outer.get("family") != inner.get("family"):
        return False
    for f in GROUPING_FEATURES:
        if f not in outer:
            continue
        if f not in inner:
            return False
        o, i = outer[f], inner[f]
        o_unknown, i_unknown = isinstance(o, str), isinstance(i, str)
        if o_unknown or i_unknown:
            # An unknown predicate covers exactly one thing: the unknown
            # cell. It never covers measured evidence, and measured evidence
            # never covers it.
            if outer[f] != inner[f]:
                return False
            continue
        o_lo, o_hi = (float(x) for x in o)
        i_lo, i_hi = (float(x) for x in i)
        if not (o_lo <= i_lo and i_hi <= o_hi):
            return False
    return True


# ---------------------------------------------------------------------------
# Execution record (Execution Evidence storage unit)
# ---------------------------------------------------------------------------

#: How an evidence row stands relative to the statistics. ``executed`` =
#: a real observation that counts; ``excluded`` = a fact that WAS observed
#: but has been withdrawn from the evidence set (an explicit correction:
#: the row is preserved for audit, the reason is recorded, and every
#: statistics/induction/retrieval path — all of which require
#: ``source == "executed"`` — stops counting it).
#:
#: A retired ``compacted`` value is still READ (a lossy summary kept out of
#: the statistics) but is never written: no code path produced it, so a
#: legacy row is mapped to the same place it always was — out of the
#: evidence set — instead of being revived as an ordinary fact.
EXECUTION_SOURCES = ("executed", "excluded")

#: Source values that older databases may carry but nothing writes today.
#: A reader must not resurrect them as counting facts.
LEGACY_EXECUTION_SOURCES = {"compacted": "excluded"}

#: Keys a method description may carry. ``name`` and ``steps`` are the
#: substance; ``why`` and ``fallback`` are optional context; ``source``
#: records WHERE the description came from (``candidate`` for a plan,
#: ``executor_receipt`` / ``harness_declared`` for a performed method).
#: Anything else is preserved under ``extra`` rather than dropped — an outer
#: agent may record something the framework did not anticipate, and silently
#: discarding it is how evidence goes missing.
METHOD_KEYS = ("name", "steps", "why", "fallback", "source")


def normalize_method(raw: Any) -> Optional[Dict[str, Any]]:
    """Normalize a method description to ONE shape, or None.

    A method is the outer agent's own description of HOW a strategy is
    carried out: ``{"name": str, "steps": [str, ...], "why"?: str,
    "fallback"?: str}``. The framework keeps no built-in method vocabulary
    and never infers a method from a strategy id — it only normalizes the
    shape so the planned and the actually-performed method share one form
    and can be compared honestly.

    Rules: an absent/empty/blank input is ``None`` (UNKNOWN, never an empty
    method that reads as "ran nothing"); a BARE STRING is read as the method
    NAME (``"assignment MILP"`` -> ``{"name": "assignment MILP", "steps":
    []}``) — a hand-written candidate commonly names its approach as a
    string, and rejecting it silently dropped a real method description;
    ``steps`` is coerced to a list of non-empty strings (a bare string
    becomes a one-element list); a step list with no substance (name AND
    steps both empty) is still ``None``.
    Unrecognized keys are kept under ``extra``, never dropped.

    IDEMPOTENT: normalizing an already-normalized method returns it
    unchanged. An EXISTING ``extra`` is carried over as-is rather than being
    re-wrapped as an unknown key — otherwise every round trip nested it one
    level deeper (``extra.artifact_ref`` becoming
    ``extra.extra.extra.artifact_ref``), moving the path of an artifact
    reference each time the record was read and written.
    """
    if isinstance(raw, str):
        # A bare string is the method NAME. Reading it is strictly better
        # than dropping it: the predicate below then decides whether it has
        # any substance (a blank string still yields None).
        raw = {"name": raw}
    if not isinstance(raw, dict) or not raw:
        return None
    name = raw.get("name")
    name = str(name).strip() if name is not None else ""
    raw_steps = raw.get("steps")
    if isinstance(raw_steps, str):
        raw_steps = [raw_steps]
    steps = [str(s).strip() for s in (raw_steps or []) if str(s).strip()]
    why = raw.get("why")
    why = str(why).strip() if why is not None and str(why).strip() else None
    fallback = raw.get("fallback")
    fallback = (str(fallback).strip()
                if fallback is not None and str(fallback).strip() else None)
    source = raw.get("source")
    source = str(source).strip() if source is not None and str(source).strip() \
        else None
    # An EXISTING ``extra`` is the container, not a key inside it: reuse it
    # so a second pass is a no-op. Any OTHER unrecognized key is added to it.
    existing_extra = raw.get("extra")
    extra: Dict[str, Any] = (dict(existing_extra)
                             if isinstance(existing_extra, dict) else {})
    for key, value in raw.items():
        if key not in METHOD_KEYS and key != "extra":
            extra[str(key)] = value
    if not name and not steps:
        # A method with neither a name nor any step is not a method — it is
        # an empty claim, and treating it as "performed nothing" would let
        # it masquerade as evidence.
        return None
    out: Dict[str, Any] = {"name": name, "steps": steps}
    if why is not None:
        out["why"] = why
    if fallback is not None:
        out["fallback"] = fallback
    if source is not None:
        out["source"] = source
    if extra:
        out["extra"] = extra
    return out


def compare_methods(planned: Any,
                    actual: Any) -> Optional[Dict[str, Any]]:
    """Report how a planned method and the performed one differ, in prose.

    Returns ``None`` when EITHER side is unknown (an absent plan or an
    unobserved performance is simply not comparable). Otherwise returns an
    observation record naming both sides plus a DESCRIPTIVE verdict:

    * ``identical`` — the same normalized steps, in order;
    * ``differs`` — both sides carry steps and they are not the same text;
    * ``unknown`` — one side carries no comparable step content.

    This is a REPORT, not a verdict about identity. The text is prose the
    outer agent and the solve script each wrote in their own words, so
    "``differs``" means exactly that — the wording differs. It never means
    "a different method ran", and nothing downstream blocks a comparison on
    it: identity is decided by the structured fields (strategy, solver,
    config, task, timing), which the binding checks separately. Deciding
    identity from a prose match systematically misfires in symbol-dense
    domains (``x1`` vs ``x_j``, ``mip_gap`` vs "mip gap"), and it would let
    a re-worded receipt invalidate a run whose identity all matched.

    Step comparison normalizes case, punctuation and whitespace only.
    """
    p = normalize_method(planned)
    a = normalize_method(actual)
    if p is None or a is None:
        return None

    def _norm(text: str) -> str:
        cleaned = re.sub(r"[^\w\s]", " ", str(text).lower())
        return " ".join(cleaned.split())

    p_name = _norm(p["name"])
    a_name = _norm(a["name"])
    p_steps = [_norm(s) for s in p["steps"]]
    a_steps = [_norm(s) for s in a["steps"]]
    name_known = bool(p_name) and bool(a_name)
    steps_known = bool(p_steps) and bool(a_steps)
    observation: Dict[str, Any] = {
        "planned_name": p["name"], "actual_name": a["name"],
        "planned_steps": list(p["steps"]), "actual_steps": list(a["steps"]),
    }
    if not steps_known:
        # Without comparable steps there is nothing to compare — a name
        # alone is a label, not a method.
        observation["verdict"] = ("unknown" if not (p_name and a_name)
                                  else "identical" if p_name == a_name
                                  else "differs")
        observation["reason"] = (
            "one side reports no steps: only the label can be compared, and "
            "a label is not a method"
            if name_known else
            "neither side reports a comparable name or step list")
        return observation
    if p_steps == a_steps and (not name_known or p_name == a_name):
        observation["verdict"] = "identical"
        observation["reason"] = ("the performed steps are the plan's steps, "
                                 "in order")
        return observation
    if p_steps == a_steps:
        # Same steps, different label: still the same work.
        observation["verdict"] = "identical"
        observation["name_differs"] = True
        observation["reason"] = ("the performed steps are the plan's steps "
                                 "in order, under a different label")
        return observation
    observation["verdict"] = "differs"
    observation["reason"] = (
        "the performed step text differs from the plan's. This is a "
        "DESCRIPTION difference: it does not by itself mean a different "
        "method ran, and nothing blocks a comparison on it")
    return observation


@dataclass
class TrajectoryStep:
    action: str
    outcome: str
    duration_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action, "outcome": self.outcome,
                "duration_s": float(self.duration_s)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrajectoryStep":
        return cls(action=str(data.get("action", "")),
                   outcome=str(data.get("outcome", "")),
                   duration_s=float(data.get("duration_s", 0.0)))


@dataclass
class FailureRecord:
    attempt: int
    error: str
    recovery_action: Optional[str] = None
    #: "environment" (solver/stack cannot run here: sandbox policy, missing
    #: module) vs "model" (the harness's own code failed). Computed once at
    #: record time and persisted — a first-class fact, not a re-derived view.
    error_class: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"attempt": int(self.attempt), "error": self.error,
                "recovery_action": self.recovery_action,
                "error_class": self.error_class}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FailureRecord":
        return cls(attempt=int(data.get("attempt", 0)),
                   error=str(data.get("error", "")),
                   recovery_action=data.get("recovery_action"),
                   error_class=data.get("error_class"))


@dataclass
class ExecutionRecord:
    """One execution episode — the Execution Evidence unit. Append-only fact:
    records what actually happened, never what will happen. Facts are
    permanently neutral — disposal applies only to the derived layer
    (Strategic Knowledge).

    Field discipline (do not blur):
      - ``strategy_id`` is the strategy ACTUALLY used in this episode. It
        makes no generalization claim.
      - ``quality`` / ``cost`` are ACTUAL observations (alias properties
        ``actual_quality`` / ``actual_cost`` make this explicit).
      - ``solver`` and ``execution_features`` hold implementation artifacts
        (model/solver outputs). Artifacts are evidence, not a separate
        memory class.
      - ``cir_snapshot`` preserves the coupling-aware representation that
        was actually solved (optional; pre-CIR records omit it).
    """

    execution_id: str
    task_id: str
    strategy_id: str
    profile_snapshot: ProblemProfile
    trajectory: List[TrajectoryStep] = field(default_factory=list)
    quality: Dict[str, Any] = field(default_factory=dict)
    cost: CostVector = field(default_factory=CostVector)
    failures: List[FailureRecord] = field(default_factory=list)
    solver: Dict[str, Any] = field(default_factory=dict)
    #: Post-strategy diagnostics — separate from the frozen pre-strategy
    #: signature (profile_snapshot). Carries solver diagnostics, model
    #: diagnostics, and other execution-time observations. Never modifies
    #: task identity; available to offline induction but not online retrieval.
    execution_features: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    source: str = "executed"
    #: Coupling-aware representation snapshot (the CIR that was actually
    #: solved). Optional: records from tasks without a supplied CIR omit it.
    #: Preserved so future induction can re-bin evidence by structural
    #: context beyond the four scalar coupling features.
    cir_snapshot: Optional[Dict[str, Any]] = None
    #: What ``cost`` covers: "attempt" (this single execution attempt) or a
    #: wider harness-declared scope (e.g. "task"). One record = one attempt
    #: by default; conditional statistics, predictions, task summaries and
    #: feedback all consume attempt-scope records only, so a task-scope
    #: record can never be re-labelled as an attempt prediction. Legacy
    #: payloads without the key load as "attempt" (pre-scope records were
    #: all single attempts).
    measurement_scope: str = "attempt"
    #: Provenance of ``cost.solver_runtime_s``: "reported" (the solve
    #: script's result.json runtime_seconds) or "wall_proxy" (wall-clock of
    #: the whole script — an explicit proxy, never to be read as precise
    #: solver runtime). None for legacy payloads.
    solver_runtime_provenance: Optional[str] = None
    #: The pre-execution prediction actually used for this attempt (strategy,
    #: expected cost with per-dimension mask, source, scope), frozen at
    #: record time. Feedback is computed against this snapshot — never
    #: against a post-hoc re-read of current estimates. None when no
    #: prediction was supplied.
    prediction_snapshot: Optional[PredictionSnapshot] = None
    #: The task-text VERSION this execution was produced under
    #: (``task_texts.text_digest``). It is the retrieval document's identity:
    #: the same ``task_id`` solved with different content yields different
    #: digests, so each execution stays linked to the text actually in force.
    #: None for LEGACY records and for tasks whose text was never captured —
    #: an absent link is never back-filled with a guess (the text cannot be
    #: recovered honestly, so the record is simply not vector-indexed and
    #: stays visible through profile-only retrieval and ``task_texts_for``).
    task_text_digest: Optional[str] = None
    #: The method the candidate PROPOSED for this attempt — the outer agent's
    #: own words (``{"name", "steps": [...], "why"?, "fallback"?}``). It is a
    #: PLAN, not an observation: it is copied verbatim from the candidate, and
    #: the record never promotes it to fact. ``None`` means the attempt was
    #: NOT predicted (no candidate) or the candidate carried no method — an
    #: absent plan is UNKNOWN, never fabricated.
    method_planned: Optional[Dict[str, Any]] = None
    #: The method ACTUALLY adopted in this attempt, as far as the run could
    #: observe it: the solve script's ``method_performed`` receipt (optional
    #: ``result.json`` key stamped with the attempt's ``action_id``), or a
    #: declaration the harness makes at ``record`` time. ``None`` means the
    #: method that really ran is UNKNOWN — the executor never copies the plan
    #: in as if it had been performed. Normalized by
    #: :func:`normalize_method` so both sides of a comparison share one shape
    #: (``{"name", "steps", "why"?, "fallback"?, "source"}``).
    method_actual: Optional[Dict[str, Any]] = None
    #: The unified action record this execution belongs to (world-model M1
    #: macro action). Not serialized into the fact payload — the linkage
    #: lives on the action side (``action_records.linked_execution_id``);
    #: this field is a transient handle for the caller.
    action_id: Optional[str] = None

    @staticmethod
    def new_id() -> str:
        return f"ex_{uuid.uuid4().hex[:12]}"

    @property
    def group_l1(self) -> str:
        """Evidence-set key of this record (its family).

        Name kept from the retired scope ladder because it is an on-disk
        column (``executions.group_l1``) with no migration mechanism — the
        value stored there is exactly :func:`group_key`.
        """
        return group_key(self.profile_snapshot)

    @property
    def actual_quality(self) -> Dict[str, Any]:
        """Alias for ``quality``: the quality ACTUALLY observed in this
        episode. Serialization key stays ``quality``."""
        return self.quality

    @property
    def actual_cost(self) -> CostVector:
        """Alias for ``cost``: the cost ACTUALLY paid in this episode.
        Serialization key stays ``cost``."""
        return self.cost

    def to_dict(self) -> Dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "task_id": self.task_id,
            "strategy_id": self.strategy_id,
            "profile_snapshot": self.profile_snapshot.to_dict(),
            "trajectory": [t.to_dict() for t in self.trajectory],
            "quality": self.quality,
            "cost": self.cost.to_dict(),
            "failures": [f.to_dict() for f in self.failures],
            "solver": self.solver,
            "execution_features": dict(self.execution_features),
            "created_at": self.created_at,
            "source": self.source,
            "cir_snapshot": (dict(self.cir_snapshot)
                             if self.cir_snapshot is not None else None),
            "cost_measured": (sorted(self.cost.measured)
                              if self.cost.measured is not None else None),
            "measurement_scope": self.measurement_scope,
            "solver_runtime_provenance": self.solver_runtime_provenance,
            "prediction_snapshot": (self.prediction_snapshot.to_dict()
                                    if self.prediction_snapshot is not None
                                    else None),
            "task_text_digest": self.task_text_digest,
            "method_planned": (copy.deepcopy(self.method_planned)
                               if self.method_planned is not None else None),
            "method_actual": (copy.deepcopy(self.method_actual)
                              if self.method_actual is not None else None),
        }

    def to_storage_dict(self,store=None) -> Dict[str, Any]:
        from or_harness.core.evidence_encoding import compact_payload
        return compact_payload(self.to_dict(),store)

    @classmethod
    def from_dict(cls, data: Dict[str, Any],store=None) -> "ExecutionRecord":
        if not isinstance(data, dict):
            raise ValueError("ExecutionRecord must be a JSON object")
        from or_harness.core.evidence_encoding import expand_payload
        data = expand_payload(data,store)
        for key in ("execution_id", "task_id", "strategy_id", "profile_snapshot"):
            if key not in data:
                raise ValueError(f"ExecutionRecord.{key} is required")
        source = str(data.get("source", "executed"))
        if source not in EXECUTION_SOURCES:
            # A legacy ``compacted`` row is not revived as a counting fact:
            # it maps to ``excluded``, which every read path already skips.
            source = LEGACY_EXECUTION_SOURCES.get(source, source)
        if source not in EXECUTION_SOURCES:
            raise ValueError(f"source must be one of {EXECUTION_SOURCES}")
        cost = CostVector.from_dict(data.get("cost") or {})
        raw_measured = data.get("cost_measured")
        if isinstance(raw_measured, list):
            cost.measured = {str(d) for d in raw_measured if d in COST_DIMENSIONS}
        raw_snapshot = data.get("prediction_snapshot")
        snapshot = (PredictionSnapshot.from_dict(raw_snapshot)
                    if isinstance(raw_snapshot, dict) else None)
        features = dict(data.get("execution_features") or {})
        created_at = data.get("created_at")
        if created_at is None:
            # A legacy export without work time must not become a "later"
            # execution merely because it was read today. Zero is only a
            # serialization sentinel; consumers use the explicit marker.
            features["created_at_unknown"] = True
        return cls(
            execution_id=str(data["execution_id"]),
            task_id=str(data["task_id"]),
            strategy_id=str(data["strategy_id"]),
            profile_snapshot=ProblemProfile.from_dict(data["profile_snapshot"]),
            trajectory=[TrajectoryStep.from_dict(t) for t in (data.get("trajectory") or [])],
            quality=dict(data.get("quality") or {}),
            cost=cost,
            failures=[FailureRecord.from_dict(f) for f in (data.get("failures") or [])],
            solver=dict(data.get("solver") or {}),
            execution_features=features,
            created_at=float(created_at) if created_at is not None else 0.0,
            source=source,
            cir_snapshot=(dict(data["cir_snapshot"])
                          if data.get("cir_snapshot") else None),
            measurement_scope=str(data.get("measurement_scope", "attempt")),
            solver_runtime_provenance=data.get("solver_runtime_provenance"),
            prediction_snapshot=snapshot,
            method_planned=normalize_method(data.get("method_planned")),
            method_actual=normalize_method(data.get("method_actual")),
            task_text_digest=(str(data["task_text_digest"])
                              if data.get("task_text_digest") else None),
        )


# ---------------------------------------------------------------------------
# Strategic entry (Strategic Knowledge storage unit)
# ---------------------------------------------------------------------------

#: Hot-store lifecycle states. ``retired`` is terminal: the entry moves to the
#: cold archive and leaves the hot store entirely.
ENTRY_STATUSES = ("candidate", "validated", "suspect", "dormant")

#: Honest interval floor by supporting sample size: with n=2 you may not claim
#: [0.95, 1.00]-style narrow intervals (pretending to be more certain than the
#: data). Maps max(n) -> minimum allowed interval width.
MIN_INTERVAL_WIDTH = {2: 0.50, 3: 0.35, 4: 0.25, 5: 0.15}


def min_interval_width(n: int) -> float:
    """Minimum allowed prediction-interval width for n supporting samples."""
    for threshold in sorted(MIN_INTERVAL_WIDTH):
        if n <= threshold:
            return MIN_INTERVAL_WIDTH[threshold]
    return 0.0


@dataclass
class PredictionTrack:
    """Forward-validation bookkeeping: how this entry's predictions fared
    against *future* executions. Promotion: n_predictions >= 5 and
    hit_rate >= 0.7 (candidate -> validated). Demotion: 3 consecutive misses
    (-> suspect, score x0.5). Both are applied by the offline induction pass
    from the frozen checks recorded on facts — never online.

    Quality only. Cost deviations are recorded PER EXECUTION as evidence
    (``execution_features.cost_feedback``, with per-dimension log errors);
    they never accumulate here, so there is no second lifecycle to keep in
    sync. Anyone wanting a cost-calibration view aggregates that evidence on
    demand, the way solver advisories do."""

    n_predictions: int = 0
    n_hits: int = 0
    consecutive_misses: int = 0
    calibration_error: float = 0.0
    #: Explicit ADOPTIONS of the entry (a record that DECLARED it used this
    #: entry id). It is deliberately SEPARATE from ``n_predictions``: an
    #: adoption is a usage fact, not a prediction-calibration sample, and it
    #: must never be mixed into the hit/miss track (a default interval would
    #: otherwise read as a hit). A claim-only entry with no declared quality
    #: prediction still accumulates adoptions, so its real use is visible even
    #: though it can never be calibrated. Adoption NEVER promotes an entry by
    #: itself — see ``apply_transitions``.
    n_adoptions: int = 0

    @property
    def hit_rate(self) -> float:
        return self.n_hits / self.n_predictions if self.n_predictions else 0.0

    def record_adoption(self) -> None:
        """Count ONE explicit adoption. Never touches the hit/miss track."""
        self.n_adoptions += 1

    def record(self, hit: bool, calibration_err: float = 0.0) -> None:
        self.n_predictions += 1
        if hit:
            self.n_hits += 1
            self.consecutive_misses = 0
        else:
            self.consecutive_misses += 1
        n = self.n_predictions
        self.calibration_error = ((self.calibration_error * (n - 1)) + calibration_err) / n

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_predictions": self.n_predictions,
            "n_hits": self.n_hits,
            "hit_rate": round(self.hit_rate, 4),
            "consecutive_misses": self.consecutive_misses,
            "calibration_error": round(self.calibration_error, 4),
            "n_adoptions": self.n_adoptions,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictionTrack":
        data = data or {}
        return cls(
            n_predictions=int(data.get("n_predictions", 0)),
            n_hits=int(data.get("n_hits", 0)),
            consecutive_misses=int(data.get("consecutive_misses", 0)),
            calibration_error=float(data.get("calibration_error", 0.0)),
            n_adoptions=int(data.get("n_adoptions", 0)),
        )


@dataclass
class StrategicEntry:
    """A reusable rule or historical calibrated commitment.

    New v2 rows hold active/candidate version pointers. Canonical short bodies
    and decisive evidence are immutable values; checks, uses and effects live
    separately and identify exact versions. A pending revision preserves the
    active body until independent transfer, boundary and affected regression
    checks pass. Source identity, premise assessment and effect scope are
    explicit; a structural match never proves applicability.

    Unversioned legacy rows retain their original claim, statistical fields,
    verification and lifecycle semantics. Optional method vocabulary and
    applicability notes remain authored facts, never inferred from an ID.
    """

    #: The entry's identity: a POSITIVE INTEGER NUMBER assigned by the
    #: framework (rendered as its decimal string, e.g. ``"1"``, ``"2"``). It
    #: is the ONE identifier for the entry — the agent never invents one, and
    #: a retired entry's number is never reused or resequenced. Callers that
    #: hold an ``entry_id`` compare it as an opaque string.
    entry_id: str
    strategy_id: str
    pattern: Dict[str, Any]  # {"predicates": {"family": ..., "<dim>": [lo, hi]}}
    #: Whether this entry carries an explicitly DECLARED quality prediction
    #: (a point estimate AND an interval the agent stated BEFORE the run).
    #: A claim-only entry, or any entry whose prediction was never declared,
    #: leaves this False: its default ``expected_quality_hat`` / interval are
    #: NOT a prediction, and no hit/miss may be computed against them. This
    #: is what keeps "no prediction" from reading as a successful forecast.
    quality_estimated: bool = False
    expected_quality_hat: float = 0.5
    quality_interval: Tuple[float, float] = (0.0, 1.0)
    #: The agent's OWN attributions of how this entry's USE turned out.
    #: SEPARATE from ``verification_state`` (which says how far the entry's
    #: CLAIM was checked, not whether using it helped). Each entry is
    #: ``{"by": "agent", "execution_id": str, "verdict":
    #: "helped"|"neutral"|"unrelated"|"refuting", "note": str, "at": float}``.
    #: ONLY the agent writes these (``by`` must be ``"agent"`` — the
    #: framework never fabricates an effect judgement); a ``refuting``
    #: verdict can drive the EXISTING demotion transition, and the other
    #: verdicts are reported only. This is the channel that lets a
    #: qualitative technique (one that declares no numeric prediction) carry
    #: a real judgement of its effect without a second scoring system.
    effect_attribution: List[Dict[str, Any]] = field(default_factory=list)
    expected_cost_hat: CostVector = field(default_factory=CostVector)
    #: Per-dimension multiplicative cost interval: actual cost is expected
    #: within [lo * hat, hi * hat] per dimension. v1 uses a fixed 2x band
    #: ([0.5, 2.0]); the interval is checked (not just the point estimate)
    #: by the record chain's cost validation. Only dimensions that were
    #: actually measured carry an interval — the key set doubles as the
    #: entry's measured-dimension mask for ``expected_cost_hat``.
    cost_interval: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    #: Per-dimension effective sample size behind ``expected_cost_hat``
    #: (records that actually measured the dimension). Total ``support_n``
    #: never masquerades as per-dimension cost support. Empty dict for
    #: pre-upgrade entries (per-dimension support unknown there).
    cost_support_n: Dict[str, int] = field(default_factory=dict)
    #: Expected failure risk (alias: ``expected_failure_risk``).
    failure_prob: float = 0.5
    #: Harness-written applicability notes (free text). Displayed by
    #: ``inspect``; never scored, never validated — the framework cannot
    #: check a sentence, and pretending to would be theatre.
    applicability: List[str] = field(default_factory=list)
    risk_conditions: List[str] = field(default_factory=list)
    fallback_strategy_id: Optional[str] = None
    status: str = "candidate"
    prediction_track: PredictionTrack = field(default_factory=PredictionTrack)
    provenance: List[str] = field(default_factory=list)  # execution_ids
    last_consulted_at: Optional[float] = None
    created_at: float = field(default_factory=time.time)
    support_n: int = 0
    #: Strategy type — free-form string (e.g. "modeling", "decomposition",
    #: "solver_selection", "execution", "recovery"). No rigid taxonomy;
    #: multiple types coexist inside one Strategic Knowledge Bank.
    strategy_type: Optional[str] = None
    #: Recommended actions/adaptations — harness-supplied free text. The
    #: framework never fills this in from a directory.
    actions: List[str] = field(default_factory=list)
    #: Admission verification (offline only). ``state`` gates publishing: a
    #: candidate with ``state != "verified"`` is not published as strategic
    #: knowledge (see ``Selector`` / ``ORHarness.predict_cost``). The rest of
    #: the block is the audit trail: what claim was checked, which executions
    #: were used, what check was applied, and why that conclusion followed.
    #: Never a bare boolean — a claim is only ever backed by a readable check.
    #: This block is the entry's ONE verdict; it covers whatever the entry
    #: claims (its statistical interval AND/OR its ``claim`` block). A
    #: passed check means only that the DECLARED checks held on the listed
    #: samples — it is never a proof the whole prose claim is true, causal,
    #: or general.
    verification: Dict[str, Any] = field(default_factory=dict)
    #: The stated knowledge claim (see :func:`validate_claim`): the method
    #: knowledge this entry asserts — ``{text, kind?, subject?,
    #: conditions?, evidence, method?}``. ``evidence`` is a list of
    #: ``{execution_id, role}`` references that GROUND the claim; those
    #: references are historical and MAY expire (the evidence window), which
    #: never by itself retracts the claim — the claim text, conditions,
    #: expected effect (``expected_quality_hat`` / ``expected_cost_hat`` /
    #: ``failure_prob``) and the verification's scope live on THIS entry.
    #: The text and conditions are the claim; the numeric fields are the
    #: expected effect; ``verification.scope`` bounds what was checked.
    claim: Optional[Dict[str, Any]] = None

    #: v2 rule pointers. Immutable bodies/checks and use events live in the
    #: existing SQLite store; this field never embeds their growing logs.
    rule: Optional[Dict[str, Any]] = None

    @property
    def is_claim_only(self) -> bool:
        """True when the entry carries a stated claim but no statistical
        support (``support_n == 0``) — a knowledge entry whose
        ``strategy_id`` is a free-form subject rather than a strategy id.
        Such an entry makes no quality/cost/failure claim, and its
        publication follows its version state, or historical semantics."""
        return (self.claim is not None or self.rule is not None) and self.support_n == 0

    @property
    def is_published(self) -> bool:
        """The shared normal-recall predicate for v2 and historical rows.

        V2 offers the exact version explicitly selected by the agent (or a
        preserved original legacy version). An unversioned old row keeps its previous
        publication semantics; its audit state remains separately visible.
        """
        if self.rule:
            return (self.rule.get("state") == "active"
                    and self.rule.get("active_version") is not None
                    and self.rule.get("view_version") == self.rule.get("active_version")
                    and (self.rule.get("version_state") == "active" or self.rule.get("legacy_version") is True))
        return True

    @property
    def verification_state(self) -> str:
        """Admission state, defaulting to ``unverified`` for legacy entries
        written before the block existed (absence of evidence is never
        treated as verification)."""
        return str((self.verification or {}).get("state", "unverified"))

    @property
    def entry_number(self) -> int:
        """The entry's number as an int (its ``entry_id`` is its decimal
        string). A non-numeric id (only possible for a hand-built fixture)
        reads as 0 — a NEVER-negotiable identity is not fabricated here."""
        try:
            return int(self.entry_id)
        except (TypeError, ValueError):
            return 0

    @property
    def expected_quality(self) -> float:
        """Alias for ``expected_quality_hat`` (serialization key unchanged)."""
        return self.expected_quality_hat

    @property
    def expected_cost(self) -> CostVector:
        """Alias for ``expected_cost_hat`` (serialization key unchanged)."""
        return self.expected_cost_hat

    @property
    def expected_failure_risk(self) -> float:
        """Alias for ``failure_prob``: the expected failure probability."""
        return self.failure_prob

    @property
    def predicates(self) -> Dict[str, Any]:
        return dict(self.pattern.get("predicates") or {})

    def matches(self, profile: ProblemProfile) -> bool:
        """Whether the MACHINE-checkable structural conditions are satisfied.

        This is not semantic applicability: a rule's full condition is its
        ``when`` paragraph, which the agent assesses. An empty predicate set
        is NOT a match (no machine condition was recorded)."""
        from or_harness.strategy.applicability import machine_matched
        return machine_matched(profile, self.predicates)

    def to_dict(self) -> Dict[str, Any]:
        raw = {
            "entry_id": self.entry_id,
            "strategy_id": self.strategy_id,
            "pattern": {"predicates": self.predicates},
            "expected": {
                # Whether a quality prediction was DECLARED (see the field
                # docstring). Absent in a payload reads as False — an
                # undeclared prediction never counts as one.
                "quality_estimated": bool(self.quality_estimated),
                "quality_hat": self.expected_quality_hat,
                "quality_interval": [self.quality_interval[0], self.quality_interval[1]],
                # The agent's OWN use-effect attributions (see the field
                # docstring). Empty when the agent has attributed nothing.
                "effect_attribution": [dict(e) for e in
                                       self.effect_attribution],
                "cost_hat": self.expected_cost_hat.to_dict(),
                "cost_interval": {d: [lo, hi] for d, (lo, hi)
                                  in self.cost_interval.items()},
                # Measured-dimension mask for the cost estimate. Written only
                # when known (None = unknown provenance, e.g. entries induced
                # before this field existed) — legacy payloads are NOT
                # retroactively granted a mask.
                "cost_measured": (sorted(self.expected_cost_hat.measured)
                                  if self.expected_cost_hat.measured is not None
                                  else None),
                "failure_prob": self.failure_prob,
            },
            "applicability": list(self.applicability),
            "risk_conditions": list(self.risk_conditions),
            "fallback_strategy_id": self.fallback_strategy_id,
            "status": self.status,
            "prediction_track": self.prediction_track.to_dict(),
            "provenance": list(self.provenance),
            "support_n": self.support_n,
            "cost_support_n": {d: int(n) for d, n in
                                self.cost_support_n.items()},
            "strategy_type": self.strategy_type,
            "actions": list(self.actions),
            "verification": (dict(self.verification)
                             if self.verification else None),
            "claim": (normalize_claim(self.claim)
                      if self.claim is not None else None),
            "last_consulted_at": self.last_consulted_at,
            "created_at": self.created_at,
            **({"rule": copy.deepcopy(self.rule)} if self.rule else {}),
        }
        if self.rule and not self.rule.get('legacy_version'):
            if (raw.get('verification') or {}).get('claim')==(self.rule.get('body') or {}).get('expect') and (raw.get('verification') or {}).get('claim') is not None:
                raw['verification'].pop('claim')
                raw['verification']['claim_ref']={'value_ref':self.rule.get('body_ref'),'field':'expect'}
            expected=raw['expected']
            if not self.quality_estimated and not self.support_n:
                for key in ('quality_estimated','quality_hat','quality_interval'):
                    expected.pop(key,None)
            if not self.effect_attribution:expected.pop('effect_attribution',None)
            if self.expected_cost_hat.measured is not None:
                expected['cost_hat']={d:expected['cost_hat'][d] for d in self.expected_cost_hat.measured}
            if not expected['cost_hat']:
                for key in ('cost_hat','cost_measured','cost_interval'):expected.pop(key,None)
            if not self.support_n and self.failure_prob==0.5:expected.pop('failure_prob',None)
            if not expected:raw.pop('expected')
            for key in ('claim','last_consulted_at','fallback_strategy_id','strategy_type','verification'):
                if raw.get(key) is None:raw.pop(key,None)
            for key in ('applicability','risk_conditions','actions','cost_support_n','provenance'):
                if not raw[key]:raw.pop(key,None)
            if self.prediction_track==PredictionTrack():raw.pop('prediction_track',None)
            if not self.support_n:raw.pop('support_n',None)
        return raw

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StrategicEntry":
        if not isinstance(data, dict):
            raise ValueError("StrategicEntry must be a JSON object")
        for key in ("entry_id", "strategy_id", "pattern"):
            if key not in data:
                raise ValueError(f"StrategicEntry.{key} is required")
        pattern = dict(data["pattern"])
        # Canonical form: predicates are the only content of a pattern.
        predicates = dict(pattern.get("predicates") or {})
        status = data.get("status", "candidate")
        if status not in ENTRY_STATUSES:
            raise ValueError(f"status must be one of {ENTRY_STATUSES}")
        expected = data.get("expected") or {}
        interval = expected.get("quality_interval") or [0.0, 1.0]
        cost_interval = {d: (float(lo), float(hi))
                         for d, (lo, hi) in
                         (expected.get("cost_interval") or {}).items()}
        cost_hat = CostVector.from_dict(expected.get("cost_hat") or {})
        # Measured-dimension mask comes ONLY from the explicit serialized
        # key. It is deliberately NOT inferred from the cost_interval key
        # set: legacy entries were given a fixed interval for all five
        # dimensions (including never-backfilled llm_tokens), so the keys
        # cannot prove measurement. Without the key the vector stays
        # maskless and falls back to value-level legacy inference — an
        # unconfirmed legacy zero stays unknown.
        raw_measured = expected.get("cost_measured")
        if isinstance(raw_measured, list):
            cost_hat.measured = {str(d) for d in raw_measured
                                 if d in COST_DIMENSIONS}
        elif data.get('rule') and 'cost_hat' not in expected:
            cost_hat.measured=set()  # omitted means unestimated, not a zero vector
        return cls(
            entry_id=str(data["entry_id"]),
            strategy_id=str(data["strategy_id"]),
            pattern={"predicates": predicates},
            quality_estimated=bool(expected.get("quality_estimated", False)),
            expected_quality_hat=float(expected.get("quality_hat", 0.5)),
            quality_interval=(float(interval[0]), float(interval[1])),
            effect_attribution=[dict(e) for e in
                                (expected.get("effect_attribution") or [])
                                if isinstance(e, dict)],
            expected_cost_hat=cost_hat,
            cost_interval=cost_interval,
            failure_prob=float(expected.get("failure_prob", 0.5)),
            applicability=_applicability_notes(data.get("applicability")),
            risk_conditions=[str(r) for r in (data.get("risk_conditions") or [])],
            fallback_strategy_id=data.get("fallback_strategy_id"),
            status=status,
            prediction_track=PredictionTrack.from_dict(data.get("prediction_track")),
            provenance=[str(p) for p in (data.get("provenance") or [])],
            support_n=int(data.get("support_n", 0)),
            cost_support_n={str(d): int(n) for d, n in
                            (data.get("cost_support_n") or {}).items()},
            strategy_type=data.get("strategy_type"),
            actions=[str(a) for a in (data.get("actions") or [])],
            verification=(_verification_block(data["verification"])
                          if data.get("verification") is not None else {}),
            claim=(normalize_claim(data["claim"])
                   if data.get("claim") is not None else None),
            last_consulted_at=data.get("last_consulted_at"),
            created_at=float(data.get("created_at", time.time())),
            rule=copy.deepcopy(data.get("rule")),
        )


#: Admission-verification outcomes. ``unverified`` is the honest default for
#: an entry that has not been through an offline check (including every entry
#: written before this field existed); ``insufficient_evidence`` covers "the
#: check ran but could not decide" — a failed execution is NOT a refutation.
#: ``fact_checked`` is WEAKER than ``verified``: the cited FACTS were read
#: (status, task check, code hash, failure classes, method basis) but no
#: computable assertion was declared, so it can publish only a single
#: observation (a ``conditional_fact``), never a transfer claim.
#: ``refuted`` means a DECLARED, COMPUTABLE ASSERTION did not hold on the
#: referenced evidence. It is NOT a verdict on the knowledge's validity: the
#: assertion may simply not match the claim (e.g. ``code_unchanged`` run
#: against a claim about CHANGING the formulation). A refuted state is a
#: signal to re-check assertion-vs-claim alignment, not to discard the
#: claim.
VERIFICATION_STATES = ("unverified", "verified", "fact_checked",
                       "insufficient_evidence", "refuted")


def _verification_block(raw: Any) -> Dict[str, Any]:
    """Normalize the verification block (compact, one dict).

    Shape: ``{"state", "purpose", "claim", "checks", "assertions",
    "evidence", "conclusion", "scope", "verified_at"}``. Only ``state`` is
    load-bearing for admission; the rest is the audit trail the harness reads
    back — ``scope`` in particular bounds WHAT was checked (the executions /
    tasks the declared checks actually covered), so a passing verdict is
    never read as a proof of the whole prose claim."""
    data = dict(raw) if isinstance(raw, dict) else {}
    state = str(data.get("state", "unverified"))
    if state not in VERIFICATION_STATES:
        state = "unverified"
    return {
        "state": state,
        "purpose": data.get("purpose"),
        "claim": data.get("claim"),
        "checks": copy_any_list(data.get("checks")),
        "assertions": copy_any_list(data.get("assertions")),
        "evidence": copy_any_list(data.get("evidence")),
        "conclusion": data.get("conclusion"),
        "scope": dict(data.get("scope") or {}),
        # What the verdict actually COVERED, and what it explicitly does NOT:
        # kept through round-trips so a passing verdict is never read as a
        # proof of the whole prose claim.
        "checked": _deep_normalize(data.get("checked"))
        if data.get("checked") is not None else None,
        "not_covered": data.get("not_covered"),
        "verified_at": data.get("verified_at"),
        # Substantive revision without a fresh verdict: the old verification
        # no longer covers the (changed) claim. Kept through round-trips so
        # is_publishable can hold the entry back until re-verification.
        "stale_after_revision": bool(data.get("stale_after_revision", False)),
        "stale_reason": data.get("stale_reason"),
    }


def empty_verification() -> Dict[str, Any]:
    """The honest default block for an entry nobody has verified yet."""
    return _verification_block(None)


def _applicability_notes(raw: Any) -> List[str]:
    """Harness notes: plain strings. Legacy payloads stored condition
    objects ``{text, verified, supporting_execution_ids}`` — the text is
    kept, the (never-populated) verification flags are dropped."""
    notes: List[str] = []
    for item in (raw or []):
        if isinstance(item, dict):
            text = str(item.get("text", "")).strip()
        else:
            text = str(item).strip()
        if text:
            notes.append(text)
    return notes


# ---------------------------------------------------------------------------
# Cold archive card
# ---------------------------------------------------------------------------


@dataclass
class ColdArchiveCard:
    """Compressed card (~200 B) for a retired entry — the cold archive
    record. Kept by default; consulted before induction so the same evidence
    cannot resurrect the same failed generalization (anti-resurrection).
    ``orx induce --force`` removes the card for this pattern (the harness
    judging the environment drifted), after which induction proceeds
    normally."""

    pattern_hash: str
    strategy_id: str
    predicates: Dict[str, Any]
    outcome: str
    reason: str
    #: The NUMBER the retired entry held. Kept so an archived entry's identity
    #: stays readable and its number is never handed out again.
    entry_id: Optional[str] = None
    evidence_summary: Dict[str, Any] = field(default_factory=dict)
    archived_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern_hash": self.pattern_hash,
            "strategy_id": self.strategy_id,
            "predicates": self.predicates,
            "outcome": self.outcome,
            "reason": self.reason,
            "entry_id": self.entry_id,
            "evidence_summary": self.evidence_summary,
            "archived_at": self.archived_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ColdArchiveCard":
        for key in ("pattern_hash", "strategy_id", "predicates"):
            if key not in data:
                raise ValueError(f"ColdArchiveCard.{key} is required")
        return cls(
            pattern_hash=str(data["pattern_hash"]),
            strategy_id=str(data["strategy_id"]),
            predicates=dict(data["predicates"]),
            outcome=str(data.get("outcome", "")),
            reason=str(data.get("reason", "")),
            entry_id=(str(data["entry_id"])
                      if data.get("entry_id") is not None else None),
            evidence_summary=dict(data.get("evidence_summary") or {}),
            archived_at=float(data.get("archived_at", time.time())),
        )
