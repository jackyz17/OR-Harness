"""Strategy-outcome contracts and raw historical prediction compatibility.

This module is the SINGLE AUTHORITY for the versioned prediction contracts.
It adds no prediction service, no model call, and no new table: it defines
what a prediction IS, how it is validated, how it round-trips, and how
legacy payloads are read without being silently given new meaning.

Current strategy prediction over a shared frame
--------------------------------------------

- :class:`StrategyOutcomePrediction` — *OR strategy consequence prediction*:
  from the current problem (P), solving context (X) and harness capability
  condition, what benefit G, resource cost c, risk/loss L and uncertainty
  would a CANDIDATE strategy produce? Its benefit carries an explicit
  metric, unit and baseline, because "benefit" is not one arbitrary 0-1
  score: a validated task completion, a qualified solution quality, valid
  progress and a correct infeasibility diagnosis are different currencies.
Retired capability-evolution records are read as raw payloads. This module
does not build, validate or generate them. The strategy contract retains its
shared trace and same-call capability_gain data.

Three separations this module enforces
--------------------------------------

1. **Prediction != fact != verified effect.** ``status`` distinguishes
   "contract built, no prediction service attached" (``contract_only``)
   from a real prediction (``valid``) and from an explicit refusal
   (``unsupported`` / ``invalid``). Adding knowledge entries, accumulating
   evidence, or a model asserting an improvement never confirms a
   capability gain; :class:`VerificationCondition` records what WOULD
   confirm it.
2. **H evidence != H.** :class:`HarnessCapabilityEvidence` holds the five
   interacting sources (M / W_OR / Pi / R / T) with an explicit evidence
   STATUS per source and no numeric score. The old ``harness_state``
   knowledge refs, experience counts and tool config are *evidence about*
   H, not measured H — renaming them would be a measurement claim nobody
   made.
3. **Attempt != strategy execution window.** A prediction's ``scope`` is
   ``"attempt"`` or ``"strategy_window"``, and only a window that really
   corresponds to recorded actions may be marked comparable
   (see :mod:`or_harness.world_model.execution_window`).

``B`` is deliberately NOT a predicted world-state object here: budget
declarations, execution limits and the real resource ledger stay in
:class:`~or_harness.world_model.budget.BudgetLedger`. Cost appears in these
contracts as the resource consequence of a candidate (predicted) or as the
measured spend of the prediction call itself — two separate carriers, never
summed into one number.

History is not a capability term: there is no ``E_hist`` component. H's five
sources are M (execution evidence / strategic knowledge and how usable it
actually is), W_OR (consequence prediction and reliability judgement for OR
solving), Pi (strategy generation, composition, comparison, selection,
switching, stopping), R (knowledge retrieval, applicability matching,
context adaptation — not the final strategy decision), and T (tool/solver
selection, composition, invocation, result handling).
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from or_harness.core.schema import (
    COST_DIMENSIONS, PREDICTED_COST_DIMENSIONS, CostVector,
)
from or_harness.core.schema import (
    is_finite_number as _finite,
    is_probability as _prob,
    normalize_method,
)

R_FORMAL_OBSERVATION_VERSION = "wm-r-technical/1"
R_FORMAL_SCORING_VERSION = "wm-r-max-event/1"
R_OBSERVATION_VERSION = "wm-r-implementation-window/2"

#: The RISK EVENTS that may supply the U risk term. Implementation uses the
#: selected candidate window for implementation/timeout; environment uses the formal attempt.
#: Business risks (task-check failure, reported
#: infeasibility, budget exhaustion) stay diagnostics and NEVER enter U.
R_EVENTS: Tuple[str, ...] = ("implementation_failure", "timeout",
                             "environment_failure")

# The model-facing payload vocabulary, shared by request guidance and the
# optional HTTP schema. These are not stored Prediction fields.
STRATEGY_OUTCOME_PAYLOAD_FIELDS = (
    "benefit", "cost", "cost_basis", "risk", "uncertainty", "capability_gain",
    "evidence_basis", "unsupported_fields",
)
MAX_RISK_EVENTS = 20
MAX_EVIDENCE_BASIS = 40

#: What each R event means. ONE definition shared by the prompt, the parser
#: and the observers, so the words the model is given and the label the
#: framework records cannot drift apart.
#:
#: - ``implementation_failure``: a confirmed substantive defect within the
#:   selected candidate's implementation window, including repaired defects.
#: - ``timeout``: the open candidate was forcibly stopped by its applicable
#:   wall-clock budget before normal completion, including pre/post-execute work.
#: - ``environment_failure``: the environment blocks the attempt (missing
#:   dependency/import, licence, permission, sandbox policy, unavailable
#:   external service). An ordinary code/API error is an implementation
#:   failure, not an environment failure.
R_EVENT_DEFINITIONS: Dict[str, str] = {
    "implementation_failure": (
        "the selected candidate encounters an evidenced substantive code/API, "
        "model-implementation or result-delivery defect within its implementation, "
        "execution and necessary technical verification window, even if repaired; "
        "not mathematical strategy inadequacy or a confirmed environment/framework fault"),
    "timeout": (
        "the current candidate is forcibly terminated within its implementation window "
        "by exhaustion of an applicable wall-clock budget before normal completion, "
        "including analysis, modelling, coding and necessary verification; not mathematical "
        "infeasibility. An independent Execute timeout, OOM, cancellation or a solver's "
        "internal time limit with a usable result is not automatically this candidate event"),
    "environment_failure": (
        "the attempt is blocked by its environment: a missing dependency or "
        "import, a licence, a permission, unavailable sandbox isolation, or an unavailable "
        "external service/backend; an ordinary code/API error is "
        "implementation_failure, not environment_failure; violating the "
        "documented script contract is also an implementation failure; "
        "a framework rejection with unconfirmed responsibility stays unknown"),
}

#: The R SCORING convention (not an observation rule). R = MAXIMUM
#: single-event probability over the events that ALL ranked candidates
#: supplied validly. It is a maximum single-item RISK SCORE, NOT a joint
#: failure probability: no joint, summed or maxed event is ever scored as a
#: probability of its own.
R_SCORING_VERSION = "wm-r-max-event/2"

#: The LEGACY scoring convention: only ``implementation_failure`` supplied
#: R. A prediction archived under it keeps that ORIGINAL single-event
#: meaning; it is never retro-fitted with the new events.
R_LEGACY_SCORING_VERSION = "wm-r-technical/1"

#: Which events may supply R under a declared scoring convention.
R_EVENTS_BY_SCORING_VERSION: Dict[str, Tuple[str, ...]] = {
    R_LEGACY_SCORING_VERSION: ("implementation_failure",),
    R_FORMAL_SCORING_VERSION: R_EVENTS,
    R_SCORING_VERSION: R_EVENTS,
}

#: The compact R convention stamped into every prediction trace and request.
#: Deliberately small: it is copied into execution receipts too. The
#: human-readable event definitions travel in the request block only.
R_CONVENTION = {
    "events": list(R_EVENTS),
    "unit": "selected_candidate",
    "scope": "per_event",
    "event_scopes": {"implementation_failure": "selected_candidate_implementation_window",
                     "timeout": "selected_candidate_implementation_window",
                     "environment_failure": "first_formal_execution"},
    "aggregation": "max_common_event",
    "observation_rule_version": R_OBSERVATION_VERSION,
    "scoring_rule_version": R_SCORING_VERSION,
}

# Formal executor receipts retain their original diagnostic meaning. In
# particular a successful receipt is never a new implementation-window zero.
R_FORMAL_CONVENTION = {
    "events": list(R_EVENTS), "unit": "execution", "scope": "attempt",
    "aggregation": "max_common_event",
    "observation_rule_version": R_FORMAL_OBSERVATION_VERSION,
    "scoring_rule_version": R_FORMAL_SCORING_VERSION,
}

#: The one-line meaning of the aggregation, shared by request, planner and
#: documentation so "max" is never read as a joint failure probability.
R_AGGREGATION_NOTE = ("maximum single-event risk score over the events "
                      "every ranked candidate supplied; NOT a joint failure "
                      "probability")


def is_risk_event_probability(value: Any) -> bool:
    """A finite JSON number in [0,1], including explicit zero.

    No strings, no booleans, no NaN/inf, no out-of-range values: an illegal
    probability is UNUSABLE (unknown), never coerced or clamped.
    """
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and 0 <= value <= 1 and _prob(value))


def is_implementation_probability(value: Any) -> bool:
    """Backward-compatible name for the same strict R probability rule."""
    return is_risk_event_probability(value)


#: The current contract version. Bumped when the shape changes; a stored
#: payload is always interpretable through the version it names.
CONTRACT_VERSION = "wm-contract/1"

#: The version label for payloads written BEFORE versioning existed. They
#: are read through the legacy view, never silently upgraded.
LEGACY_CONTRACT_VERSION = "legacy/unversioned"

#: Versions this build can read. An unknown version is reported as
#: unsupported — never guessed at.
SUPPORTED_CONTRACT_VERSIONS = (CONTRACT_VERSION,)

#: Prediction module kinds.
PREDICTION_KINDS = ("strategy_outcome",)

#: Which prediction kinds this build has a real SERVICE for. A kind can have
#: a fully implemented CONTRACT and no service — that is the whole point of
#: the ``contract_only`` status, and the two must never be conflated:
#: configuring a provider alone does not produce a prediction.
SERVICE_IMPLEMENTED_KINDS: Tuple[str, ...] = ("strategy_outcome",)

#: Which direction of an :class:`ExpectedChange` counts as an IMPROVEMENT
#: for its metric. Fixed when the change is declared, never re-read after
#: the result was seen: a lower runtime is a ``decrease`` and an
#: improvement, a higher completion rate is an ``increase`` and an
#: improvement. ``either`` exists for a metric whose sign carries no
#: quality meaning.
BENEFICIAL_DIRECTIONS = ("increase", "decrease", "either")

#: How an :class:`ExpectedChange` value is expressed. ``absolute`` is the
#: metric's own unit, ``relative`` is a ratio/percentage of the baseline.
#: Recorded because adding a percentage to a unit count is meaningless.
CHANGE_VALUE_KINDS = ("absolute", "relative")
CHANGE_DIRECTIONS = ("increase", "decrease", "unchanged", "unknown")

#: How a completed legacy ``OutcomePrediction`` status maps onto a contract
#: status. Only ``valid`` (a real prediction, produced and validated) yields
#: ``valid``: a contract may never claim to be a prediction merely because a
#: provider object is configured.
LEGACY_STATUS_TO_CONTRACT_STATUS: Dict[str, str] = {
    "valid": "valid",
    "not_configured": "contract_only",
    "unsupported_action": "unsupported",
    "invalid_output": "invalid",
    "provider_error": "invalid",
}

#: Lifecycle of a contract object.
#:
#: - ``draft``: being built, not yet validated.
#: - ``contract_only``: the contract is implemented but NO prediction
#:   service is attached (or none is deployed) — the honest "schema done,
#:   service not wired" state. It never carries fabricated numbers.
#: - ``valid``: a real prediction, produced and validated.
#: - ``unsupported``: the request is outside what this build's prediction
#:   path supports; nothing was predicted.
#: - ``invalid``: a prediction was attempted and failed validation.
CONTRACT_STATUSES = ("draft", "contract_only", "valid", "unsupported",
                     "invalid")

#: What a benefit number MEANS. Benefit is not one universal 0-1 score.
BENEFIT_KINDS = ("effective_completion", "solution_quality",
                 "valid_progress", "correct_infeasibility_diagnosis")

# A distinct currency and observation rule; old completion/gap predictions
# keep their declared meaning, including when read from an unversioned bank.
FAITHFUL_G_METRIC = "task_check_passed_given_faithful_execution"
LEGACY_FAITHFUL_G_OBSERVATION_VERSION = "wm-g-faithful/1"
FAITHFUL_G_OBSERVATION_VERSION = "wm-g-faithful/2"
FAITHFUL_G_OBSERVATION_VERSIONS = (
    LEGACY_FAITHFUL_G_OBSERVATION_VERSION, FAITHFUL_G_OBSERVATION_VERSION,
)
FAITHFUL_G_CONVENTION = {
    "kind": "effective_completion", "metric": FAITHFUL_G_METRIC,
    "unit": "probability",
    "observation_rule_version": FAITHFUL_G_OBSERVATION_VERSION,
    "observed_from": "effective original-task completion and sufficient verification by the current Agent after faithful execution",
}


def is_g_probability(value: Any) -> bool:
    """G is a JSON number, never a boolean or a numeric string."""
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and _prob(value)
    except (OverflowError, ValueError, TypeError):
        return False

#: How a baseline was established.
BASELINE_KINDS = ("no_knowledge", "conditional_stats", "current_entry",
                  "current_solution", "declared", "unknown")

#: What an interval AROUND a benefit value MEANS, so a success-probability
#: interval is never read as a single-execution label's interval and vice
#: versa.
#:
#: - ``outcome``: a PREDICTIVE interval for ONE execution's observed value
#:   (e.g. "this attempt's normalized quality lands in [0.7, 0.9]").
#: - ``mean``: an interval for the MEAN of that value over repeated runs
#:   (narrower than an outcome interval by construction; covering a single
#:   observation is NOT its claim).
#:
#: ``None`` (the default) preserves the ORIGINAL semantics: a bare
#: ``[lo, hi]`` range whose kind was never stated. It is never silently
#: relabelled — an old prediction that carried no kind keeps ``None``.
INTERVAL_KINDS = ("outcome", "mean")

#: Where an uncertainty estimate came from. A model's self-reported
#: confidence is recorded as such and is NEVER a calibrated probability.
UNCERTAINTY_SOURCES = ("not_estimated", "framework_heuristic",
                       "measured", "model_self_report")

#: Evidence status of one capability source. Deliberately ordinal words,
#: never a number: an unreviewed count of knowledge refs is not a score.
CAPABILITY_EVIDENCE_STATUSES = ("no_evidence", "indirect_evidence",
                                "direct_evidence")

#: The five interacting capability sources of H = F(M, W_OR, Pi, R, T).
CAPABILITY_SOURCES = ("m", "w_or", "pi", "r", "t")

#: What a learning operation does (the offline candidate vocabulary).

#: Measurement scopes a prediction may declare.
PREDICTION_SCOPES = ("attempt", "strategy_window")

#: Which SPAN a predicted cost covers (``ExpectedCost.scope``), so the
#: close-out observes the SAME span. ``remaining_to_task_end`` is the
#: build's default: the cost from the decision's anchor to the END of the
#: task, covering later modelling, coding, tool calls, solving, checking,
#: repair and retries. Comparing a remaining-cost prediction against a
#: single attempt (or the reverse) is a unit error and is refused.
COST_CANDIDATE_SCOPE = "remaining_to_candidate_end"
COST_SCOPE_KINDS = (COST_CANDIDATE_SCOPE, "remaining_to_task_end", "attempt", "strategy_window")

#: Contract marker on a wm-so/1 ``ExpectedCost`` produced under the
#: four-dimensional remaining-task C contract. ``None`` on old records means
#: "read as historical", never "convert to the new contract".
COST_PREDICTION_CONTRACT_VERSION = "wm-c-predict/6"
COST_REMAINING_SYSTEM_WINDOW_VERSION = "wm-c-window/2"
COST_SYSTEM_WINDOW_VERSION = "wm-c-window/3"
# Raw attempt increments and remaining predicted counts are different facts.
RETRIES_INCREMENT_VERSION = "or-retry-increment/1"
RETRIES_FORMAL_VERSION = "wm-retry-additional-attempts/1"
RETRIES_FUTURE_VERSION = "wm-retry-corrective-rounds/1"
RETRIES_LEGACY_VERSION = "wm-retry-window-increments/legacy"

#: Legacy ``measurement_scope`` values with NO contract equivalent. Reading
#: one must report it as UNSUPPORTED: silently shrinking a whole-task
#: measurement to a single attempt would compare two different units while
#: claiming they are the same thing.
LEGACY_UNMAPPABLE_SCOPES: Dict[str, str] = {
    "task": (
        "a legacy 'task' scope covers the WHOLE task (every attempt plus its "
        "auxiliary work), which is neither one attempt nor one strategy "
        "execution window; this contract cannot express it"),
}

#: The two legacy contract generations this module knows how to identify.
PAYLOAD_VERSION_UNKNOWN_PREFIX = "unknown/"

#: Legacy field -> new-contract field, for the migration table in the docs
#: and for :func:`legacy_prediction_view`. Only MECHANICAL mappings appear
#: here; anything requiring a measurement nobody made is in
#: :data:`LEGACY_UNMAPPABLE`.
LEGACY_FIELD_MIGRATION: Dict[str, str] = {
    "action_spec": "candidate (CandidateRef)",
    "predicted.outcome_status": "candidate.expected_status",
    "predicted.feasible": "benefit.feasible",
    "predicted.quality": "benefit.value (kind=solution_quality)",
    "predicted.failure_prob": "risk.events[event=task_failure].probability",
    "predicted.cost": "cost.expected (CostVector)",
    "predicted.cost_measured": "cost.expected_measured",
    "predicted.state_changes": "benefit.progress_shape (X only, no values)",
    "predicted.knowledge_changes": "capability_evolution.expected_changes",
    "predicted.candidate_formation_prob": "capability_evolution.expected_changes",
    "predicted.expected_reuse_benefit": "capability_evolution.expected_changes",
    "predicted.generalization_risk": "capability_evolution.degradation_risk",
    "confidence": "uncertainty (source=model_self_report, uncalibrated)",
    "evidence_basis": "trace.evidence_basis",
    "unsupported_fields": "trace.unsupported_fields",
    "call_cost": "trace.call_cost (the model call's OWN spend)",
    "input_snapshot_id": "trace.input_snapshot_id",
    "created_at": "trace.created_at",
    "model_info": "trace.model_info",
}

#: Legacy content that has NO honest new-contract equivalent. Reading it
#: must not invent a measurement.
LEGACY_UNMAPPABLE: Dict[str, str] = {
    "harness_state.knowledge": (
        "knowledge REFERENCES and their counts are evidence ABOUT H, not a "
        "measured capability level or increment"),
    "harness_state.experience.task_execution_count": (
        "an experience count is evidence volume, not capability"),
    "harness_state.tool_config": (
        "tool AVAILABILITY is a precondition for T, not a measured T level"),
    "budget_state": (
        "budget declarations/consumption stay in BudgetLedger; B is not a "
        "predicted world-state object"),
    "state_changes (field-level detail)": (
        "the legacy fine-grained successor-state detail is read as an X "
        "progress SHAPE only; per-field values are not carried forward as "
        "predictions"),
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _digest(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def new_prediction_id(prefix: str = "cp") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def normalize_text_list(value: Any, *, field: str = "value") -> List[str]:
    """Normalize ONE free-text list field; a bare string is ONE entry.

    Models routinely answer a ``[text, ...]`` field with a single string
    (``"basis": "standard method"``). Iterating that string silently
    produced one entry PER CHARACTER and stored the nonsense as if the
    model had stated a list. This is the ONE normalization used by the
    contract's text-list fields, so a single string means one complete
    element everywhere.

    - ``None`` is an empty list (an absent field, not an empty claim);
    - a single string is kept whole, never split into characters;
    - list entries keep their content and order; blank entries are dropped
      (an empty string already means "nothing stated", so it never becomes
      an empty element);
    - a JSON object or number is NOT a text list: it is refused with the
      field named, never iterated (a dict would become its keys) and never
      flattened into one prose string.

    Structured lists (``verification_conditions``, evidence objects,
    ``risk.events``, cost dimensions) are deliberately NOT passed through
    here: they carry objects/identifiers, not free text, and their own
    parsers own their shape.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        items: List[str] = []
        for index, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(
                    f"{field}[{index}] must be text, got "
                    f"{type(item).__name__}; structured or numeric entries "
                    "are not converted to text")
            if item.strip():
                items.append(item)
        return items
    raise ValueError(
        f"{field} must be text (a string or a list of strings), got "
        f"{type(value).__name__}; a single string is one entry, and an "
        "object or number is not a text list")


# ---------------------------------------------------------------------------
# shared traceability
# ---------------------------------------------------------------------------


@dataclass
class EvidenceRef:
    """One piece of evidence a prediction rests on (a reference, not a copy).

    ``ref_type`` is deliberately open-ended (execution / entry / snapshot /
    prediction / action / task / external) so a new evidence producer does
    not require a schema change; ``ref_id`` is what the reader resolves.
    """

    ref_type: str
    ref_id: str
    note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"ref_type": self.ref_type, "ref_id": self.ref_id,
                "note": self.note}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceRef":
        if not isinstance(data, dict):
            raise ValueError("EvidenceRef must be a JSON object")
        ref_type = str(data.get("ref_type", "")).strip()
        ref_id = str(data.get("ref_id", "")).strip()
        if not ref_type or not ref_id:
            raise ValueError("EvidenceRef requires ref_type and ref_id")
        return cls(ref_type=ref_type, ref_id=ref_id,
                   note=(str(data["note"]) if data.get("note") else None))


def parse_cost_basis(data: Any, *, predicted_dimensions=None
                     ) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    """Read explanatory C annotations without invalidating numeric signals.

    ``None`` for predicted_dimensions means an archived trace is being read;
    it must not acquire new missing-basis requirements retroactively.
    """
    basis: Dict[str, str] = {}
    diagnostics: List[Dict[str, str]] = []
    if data is not None and not isinstance(data, dict):
        diagnostics.append({"code": "invalid_object", "field": "cost_basis",
                            "detail": "expected an object of dimension -> nonempty text"})
    elif isinstance(data, dict):
        for dim, text in data.items():
            if dim not in PREDICTED_COST_DIMENSIONS:
                diagnostics.append({"code": "unknown_dimension", "field": f"cost_basis.{dim}"})
            elif not isinstance(text, str) or not text.strip():
                diagnostics.append({"code": "invalid_text", "field": f"cost_basis.{dim}",
                                    "detail": "expected nonempty text"})
            else:
                basis[dim] = text.strip()
    if predicted_dimensions is not None:
        predicted = set(predicted_dimensions)
        diagnosed = {item["field"] for item in diagnostics}
        for dim in PREDICTED_COST_DIMENSIONS:
            if dim in predicted and dim not in basis and f"cost_basis.{dim}" not in diagnosed:
                diagnostics.append({"code": "missing", "field": f"cost_basis.{dim}"})
            elif dim in basis and dim not in predicted:
                diagnostics.append({"code": "unpredicted_dimension", "field": f"cost_basis.{dim}"})
    return basis, diagnostics


@dataclass
class PredictionTrace:
    """The traceability block shared by both prediction modules.

    Everything a later reader needs to interpret a prediction WITHOUT
    re-deriving it: which version of the contract produced it, what it was
    conditioned on, when, on what evidence, what it refused to predict, and
    what the prediction call itself cost.
    """

    prediction_kind: str
    #: The frozen input snapshot this prediction was conditioned on. Empty
    #: string when the contract was built without one (a schema-level
    #: object, not a prediction).
    input_snapshot_id: str = ""
    #: Version/digest of the input, when the caller has one (e.g. the task
    #: digest recorded on the snapshot).
    input_version: Optional[str] = None
    #: Version of the prediction SERVICE/adapter, when one exists.
    prediction_version: Optional[str] = None
    #: Prompt/template version, when a model produced the payload.
    prompt_template_version: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    evidence_basis: List[EvidenceRef] = field(default_factory=list)
    #: Field -> why it was not predicted. An absent field is unknown, and
    #: saying WHY is part of the contract, not an afterthought.
    unsupported_fields: Dict[str, str] = field(default_factory=dict)
    #: The prediction CALL's own measured spend (provider usage), never the
    #: predicted cost of the target action.
    call_cost: Optional[CostVector] = None
    model_info: Dict[str, Any] = field(default_factory=dict)
    #: Whether this prediction corresponds to a real, completed scope and
    #: may therefore be scored. Defaults to False: an unproven scope is not
    #: comparable, and the reasons say why.
    comparable: bool = False
    not_comparable_reasons: List[str] = field(default_factory=list)
    #: Candidate-specific explanations only. Never part of ExpectedCost,
    #: normalization, utility, or historical feedback material.
    cost_basis: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "prediction_kind": self.prediction_kind,
            "input_snapshot_id": self.input_snapshot_id,
            "input_version": self.input_version,
            "prediction_version": self.prediction_version,
            "prompt_template_version": self.prompt_template_version,
            "created_at": self.created_at,
            "evidence_basis": [e.to_dict() for e in self.evidence_basis],
            "unsupported_fields": dict(self.unsupported_fields),
            "call_cost": (self.call_cost.to_dict()
                          if self.call_cost is not None else None),
            "call_cost_measured": (
                sorted(self.call_cost.measured_dims())
                if self.call_cost is not None else None),
            "model_info": copy.deepcopy(self.model_info),
            "comparable": bool(self.comparable),
            "not_comparable_reasons": list(self.not_comparable_reasons),
        }
        # Preserve the serialized shape of pre-basis records when absent.
        if self.cost_basis:
            out["cost_basis"] = dict(self.cost_basis)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictionTrace":
        raw_cost = data.get("call_cost")
        call_cost = (CostVector.from_dict(raw_cost)
                     if isinstance(raw_cost, dict) else None)
        if call_cost is not None:
            raw_measured = data.get("call_cost_measured")
            if isinstance(raw_measured, list):
                call_cost.measured = {str(d) for d in raw_measured
                                      if d in COST_DIMENSIONS}
        kind = str(data.get("prediction_kind", ""))
        if kind not in PREDICTION_KINDS:
            raise ValueError(
                f"trace.prediction_kind must be one of {PREDICTION_KINDS}")
        cost_basis, basis_diagnostics = parse_cost_basis(data.get("cost_basis"))
        model_info = copy.deepcopy(dict(data.get("model_info") or {}))
        if basis_diagnostics:
            previous = model_info.get("cost_basis_diagnostics")
            model_info["cost_basis_diagnostics"] = (
                previous if isinstance(previous, list) else []) + basis_diagnostics
        return cls(
            prediction_kind=kind,
            input_snapshot_id=str(data.get("input_snapshot_id") or ""),
            input_version=(str(data["input_version"])
                           if data.get("input_version") else None),
            prediction_version=(str(data["prediction_version"])
                                if data.get("prediction_version") else None),
            prompt_template_version=(
                str(data["prompt_template_version"])
                if data.get("prompt_template_version") else None),
            created_at=float(data.get("created_at", time.time())),
            evidence_basis=[EvidenceRef.from_dict(e)
                            for e in (data.get("evidence_basis") or [])],
            unsupported_fields={str(k): str(v) for k, v in
                                (data.get("unsupported_fields") or {}).items()},
            call_cost=call_cost,
            model_info=model_info,
            comparable=bool(data.get("comparable", False)),
            not_comparable_reasons=normalize_text_list(
                data.get("not_comparable_reasons"),
                field="PredictionTrace.not_comparable_reasons"),
            cost_basis=cost_basis,
        )


# ---------------------------------------------------------------------------
# capability evidence (about H — not a measured H)
# ---------------------------------------------------------------------------


@dataclass
class PredictionServiceStatus:
    """The three DIFFERENT facts a caller keeps conflating.

    "A provider is configured", "this build implements a service for this
    prediction kind" and "a prediction actually completed" are three
    independent facts, and a contract may only be ``valid`` when all three
    hold. Reporting the first as the third is how an empty contract came to
    be labelled a forecast.
    """

    kind: str
    #: A provider object is attached to the instance (not the no-op
    #: :class:`~or_harness.world_model.provider.NotConfiguredProvider`).
    provider_configured: bool = False
    #: This build has a real service implementation for this kind. A kind
    #: can have a complete CONTRACT and no service at all.
    service_implemented: bool = False
    #: A prediction really completed and passed validation.
    prediction_completed: bool = False
    #: Version label of the attached provider (never credentials).
    provider_name: str = "not-attached"

    def __post_init__(self) -> None:
        if self.kind not in PREDICTION_KINDS:
            raise ValueError(f"unknown prediction kind {self.kind!r}")

    @property
    def service_available(self) -> bool:
        """A usable prediction SERVICE exists for this kind.

        Requires BOTH a configured provider and an implementation for the
        kind: a configured provider alone does not make an unimplemented
        service available.
        """
        return bool(self.provider_configured and self.service_implemented)

    @property
    def status(self) -> str:
        """The contract status this service state justifies.

        Only a completed prediction yields ``valid``. Everything else is
        ``contract_only``: the schema is implemented, no forecast was made.
        """
        if self.prediction_completed and self.service_available:
            return "valid"
        return "contract_only"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "provider_configured": bool(self.provider_configured),
            "service_implemented": bool(self.service_implemented),
            "service_available": self.service_available,
            "prediction_completed": bool(self.prediction_completed),
            "provider_name": self.provider_name,
            "status_justified": self.status,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PredictionServiceStatus":
        data = data or {}
        return cls(
            kind=str(data.get("kind", "")),
            provider_configured=bool(data.get("provider_configured", False)),
            service_implemented=bool(data.get("service_implemented", False)),
            prediction_completed=bool(data.get("prediction_completed",
                                              False)),
            provider_name=str(data.get("provider_name", "not-attached")),
        )


def contract_status_from_legacy_status(legacy_status: str) -> str:
    """Map a completed legacy prediction's status onto a contract status.

    Only ``valid`` becomes ``valid``: that is the one legacy status that
    means "a prediction was produced and validated". Everything else is a
    refusal of one kind or another and must not be dressed up as a
    forecast.
    """
    return LEGACY_STATUS_TO_CONTRACT_STATUS.get(
        str(legacy_status), "invalid")


#: Service-side failure statuses that older records may carry as their
#: ``status``. They are NOT a second vocabulary: a stored record is
#: NORMALIZED to a contract status on read (see :func:`normalize_stored_status`)
#: and the original string is preserved under ``legacy_status`` so nothing is
#: lost. Writing new records always uses a contract status, so a reader never
#: has to accept an unknown word.
STORED_STATUS_ALIASES: Dict[str, str] = {
    "provider_error": "invalid",
    "invalid_output": "invalid",
    "not_configured": "contract_only",
    "unsupported_action": "unsupported",
}


def normalize_stored_status(status: Any) -> Tuple[str, Optional[str]]:
    """``(contract_status, legacy_alias_or_None)`` for a STORED status.

    A record written before the vocabularies were unified may carry a
    service-side failure word (``provider_error`` and friends). Reading it
    must not fail — the failure really happened and its cost is real — but
    it must also not be laundered into a different meaning. So the word is
    mapped onto the contract status that says the same thing and the
    ORIGINAL is returned for the caller to keep.

    An unknown word is NOT swallowed: it is returned with ``None`` so the
    schema still rejects a genuinely corrupt record.
    """
    text = str(status)
    if text in CONTRACT_STATUSES:
        return text, None
    alias = STORED_STATUS_ALIASES.get(text)
    if alias is None:
        return text, None
    return alias, text


def _trace_with_legacy_status(data: Dict[str, Any],
                              legacy_status: Optional[str]) -> PredictionTrace:
    """Rebuild a trace, keeping the ORIGINAL status/error of an old record.

    The contract status is normalized on read, so without this the reason
    an old prediction failed would survive only in its notes. The alias and
    the error string are put back into ``model_info`` — where every
    diagnostic already lives — so a reader can still tell a provider
    timeout from a malformed payload.
    """
    trace = PredictionTrace.from_dict(data.get("trace") or {})
    if legacy_status is not None:
        trace.model_info.setdefault("legacy_status", legacy_status)
        error = data.get("error")
        if error:
            trace.model_info.setdefault("error", str(error))
    return trace


@dataclass
class CapabilitySourceEvidence:
    """Evidence about ONE capability source, with an explicit status.

    No number, on purpose. ``status`` is the honest ordinal claim:
    ``no_evidence`` (nothing observed), ``indirect_evidence`` (a proxy
    exists — a knowledge reference, a tool listing, an execution count),
    ``direct_evidence`` (a measured outcome that speaks to this source).
    ``detail`` carries the raw observations the caller already has; it is
    never converted into a score here.
    """

    source: str
    status: str = "no_evidence"
    evidence: List[EvidenceRef] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.source not in CAPABILITY_SOURCES:
            raise ValueError(
                f"capability source must be one of {CAPABILITY_SOURCES}")
        if self.status not in CAPABILITY_EVIDENCE_STATUSES:
            raise ValueError("capability evidence status must be one of "
                             f"{CAPABILITY_EVIDENCE_STATUSES}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "status": self.status,
            "evidence": [e.to_dict() for e in self.evidence],
            "detail": copy.deepcopy(self.detail),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CapabilitySourceEvidence":
        if not isinstance(data, dict):
            raise ValueError("CapabilitySourceEvidence must be a JSON object")
        return cls(
            source=str(data.get("source", "")),
            status=str(data.get("status", "no_evidence")),
            evidence=[EvidenceRef.from_dict(e)
                      for e in (data.get("evidence") or [])],
            detail=copy.deepcopy(dict(data.get("detail") or {})),
            notes=normalize_text_list(data.get("notes"),
                                      field="CapabilitySourceEvidence.notes"),
        )


@dataclass
class HarnessCapabilityEvidence:
    """Observable evidence about the harness's latent capability state H.

    ``H = F(M, W_OR, Pi, R, T)`` — five INTERACTING sources, deliberately
    not a fixed five-dimensional score and not a sum. This object carries
    what was OBSERVED about each source plus the honest status of that
    evidence. It never produces a composite number: ``composite_score``
    does not exist as a field, and :func:`validate_capability_evidence`
    rejects any payload that tries to smuggle one in.

    The legacy ``harness_state`` (knowledge references, experience counts,
    tool configuration) maps onto these sources as ``indirect_evidence``
    only — see :func:`capability_evidence_from_legacy_harness_state`.
    """

    as_of: float = field(default_factory=time.time)
    #: Version/digest of the capability snapshot this evidence describes.
    version: Optional[str] = None
    sources: Dict[str, CapabilitySourceEvidence] = field(default_factory=dict)
    #: Anything observed that does not belong to a single source.
    notes: List[str] = field(default_factory=list)
    #: Explicitly recorded so a reader never has to guess whether a score
    #: exists: it does not, by design.
    score_scheme: str = "no_composite_score"

    def __post_init__(self) -> None:
        for key in list(self.sources):
            if key not in CAPABILITY_SOURCES:
                raise ValueError(
                    f"capability source {key!r} not in "
                    f"{CAPABILITY_SOURCES}")

    def source(self, name: str) -> CapabilitySourceEvidence:
        """The evidence record for one source (created empty on demand)."""
        if name not in CAPABILITY_SOURCES:
            raise ValueError(f"unknown capability source {name!r}")
        if name not in self.sources:
            self.sources[name] = CapabilitySourceEvidence(source=name)
        return self.sources[name]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "as_of": self.as_of,
            "version": self.version,
            "score_scheme": self.score_scheme,
            "sources": {k: v.to_dict() for k, v in self.sources.items()},
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HarnessCapabilityEvidence":
        if not isinstance(data, dict):
            raise ValueError("HarnessCapabilityEvidence must be a JSON object")
        raw = data.get("sources") or {}
        if not isinstance(raw, dict):
            raise ValueError("capability evidence sources must be an object")
        return cls(
            as_of=float(data.get("as_of", time.time())),
            version=(str(data["version"]) if data.get("version") else None),
            sources={str(k): CapabilitySourceEvidence.from_dict(v)
                     for k, v in raw.items()},
            notes=normalize_text_list(data.get("notes"),
                                      field="HarnessCapabilityEvidence.notes"),
            score_scheme=str(data.get("score_scheme", "no_composite_score")),
        )


def validate_capability_evidence(evidence: HarnessCapabilityEvidence
                                 ) -> List[str]:
    """Structural validation, including the no-composite-score rule.

    A payload that carries ``composite_score`` / ``h_score`` / ``capability``
    as a number is rejected: this build has no measured H, and inventing one
    from counts would be exactly the mistake the contract exists to prevent.
    """
    problems: List[str] = []
    if evidence.score_scheme != "no_composite_score":
        problems.append(
            f"score_scheme {evidence.score_scheme!r} is not supported: this "
            "build defines no composite capability score")
    for name in CAPABILITY_SOURCES:
        item = evidence.sources.get(name)
        if item is None:
            continue
        if item.status == "direct_evidence" and not item.evidence:
            problems.append(
                f"source {name!r} claims direct_evidence but carries no "
                "evidence reference")
    return problems


def capability_evidence_from_legacy_harness_state(
        harness_state: Dict[str, Any], *,
        coverage: Optional[Dict[str, Any]] = None,
        as_of: Optional[float] = None) -> HarnessCapabilityEvidence:
    """Read a legacy ``harness_state`` (+coverage) as capability EVIDENCE.

    The mapping is deliberately conservative and label-preserving:

    - knowledge references (verified / legacy / unverified counts, and the
      coverage cell statistics) -> ``M`` as ``indirect_evidence``: how much
      knowledge is REFERENCED, never how capable the harness is;
    - available solver families / executor limits -> ``T`` as
      ``indirect_evidence``: availability is a precondition, not a level;
    - recent execution ids -> ``M`` evidence volume, still indirect.

    ``W_OR``, ``Pi`` and ``R`` are left at ``no_evidence``: nothing in the
    legacy state observed consequence-prediction reliability, strategy
    selection quality, or retrieval adaptation. Filling them with a count
    would be the fabrication this function exists to avoid.
    """
    state = dict(harness_state or {})
    knowledge = dict(state.get("knowledge") or {})
    experience = dict(state.get("experience") or {})
    tools = dict(state.get("tool_config") or {})
    coverage = dict(coverage or {})
    # New snapshots keep the ONE knowledge copy in the coverage view; an
    # older snapshot that still carries ``harness_state.knowledge`` is read
    # from there. Coverage wins when both exist.
    if not knowledge:
        knowledge = dict(coverage.get("knowledge_layers") or {})
    out = HarnessCapabilityEvidence(as_of=as_of if as_of is not None
                                    else time.time())
    out.notes.append(
        "derived from a legacy harness_state: every item is evidence ABOUT "
        "H, not a measured capability level")

    m = out.source("m")
    layers = {k: len(v or []) for k, v in knowledge.items()}
    cells = coverage.get("cell_statistics") or {}
    if layers or experience or cells:
        m.status = "indirect_evidence"
        m.detail = {
            "knowledge_ref_counts": layers,
            "experience": {
                "task_execution_count": experience.get("task_execution_count"),
                "total_executions": experience.get("total_executions"),
            },
            "cells_with_evidence": len(cells),
        }
        m.notes.append(
            "knowledge REFERENCES and experience VOLUME: usable knowledge "
            "is not the same as referenced knowledge")
        for layer, count in sorted(layers.items()):
            if count:
                m.evidence.append(EvidenceRef(
                    ref_type="knowledge_layer", ref_id=layer,
                    note=f"{count} reference(s)"))

    t = out.source("t")
    families = tools.get("available_solver_families")
    if families:
        t.status = "indirect_evidence"
        t.detail = {"available_solver_families": copy.deepcopy(families),
                    "executor_timeout_seconds":
                        tools.get("executor_timeout_seconds")}
        t.notes.append(
            "tool AVAILABILITY and configuration: a precondition for using "
            "tools, not a measured ability to choose or combine them")

    for name in ("w_or", "pi", "r"):
        out.source(name).notes.append(
            "no observation of this source exists in the legacy state: left "
            "at no_evidence rather than inferred from unrelated counts")
    return out


# ---------------------------------------------------------------------------
# candidate and scope
# ---------------------------------------------------------------------------


@dataclass
class BaselineStatement:
    """What the predicted change is measured AGAINST.

    A predicted improvement with no baseline is not a prediction — it is an
    advertisement. ``kind`` names how the baseline was established and
    ``ref`` points at it when one exists.

    ``metric`` names WHICH metric the reference describes. It matters
    because a reference is only meaningful for the metric it was taken on:
    a mean quality of 0.72 says nothing about solver seconds, and silently
    reusing it for a cost change would compare two different quantities.
    The FRAMEWORK freezes a baseline per metric; a model may cite one, never
    set one.
    """

    kind: str = "unknown"
    value: Optional[float] = None
    ref: Optional[EvidenceRef] = None
    note: Optional[str] = None
    #: The metric this reference was taken on (e.g.
    #: ``normalized_solution_quality``, ``resource_cost``). ``None`` means
    #: the statement did not say, which is a weaker claim than naming one.
    metric: Optional[str] = None
    #: The unit the reference value is expressed in, when it has one.
    unit: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in BASELINE_KINDS:
            raise ValueError(f"baseline kind must be one of {BASELINE_KINDS}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "value": self.value,
            "ref": (self.ref.to_dict() if self.ref is not None else None),
            "note": self.note,
            "metric": self.metric,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaselineStatement":
        data = data or {}
        raw_ref = data.get("ref")
        return cls(
            kind=str(data.get("kind", "unknown")),
            value=(float(data["value"])
                   if data.get("value") is not None else None),
            ref=(EvidenceRef.from_dict(raw_ref)
                 if isinstance(raw_ref, dict) else None),
            note=(str(data["note"]) if data.get("note") else None),
            metric=(str(data["metric"]) if data.get("metric") else None),
            unit=(str(data["unit"]) if data.get("unit") else None),
        )


#: Candidate keys this module reads directly. Anything else on a candidate
#: payload is NOT a candidate field: the recognized method-bearing keys are
#: folded into ``method`` and the remaining unknown keys are preserved under
#: ``method.extra`` (never silently dropped — see
#: :func:`normalize_candidate_payload`).
_CANDIDATE_KEYS = frozenset({
    "action_type", "strategy_id", "solver", "method", "config",
    "preconditions", "expected_scope", "stop_conditions", "task_id",
    "episode_id", "scope", "scope_basis", "window_id",
})

#: Keys that NAME a method when they appear on the method mapping itself, and
#: the sibling spellings a caller may use at the top level of the candidate.
_METHOD_NAME_KEYS = ("name",)
_METHOD_STEP_KEYS = ("steps",)
_METHOD_WHY_KEYS = ("why", "key_insight", "key_idea", "rationale")
_METHOD_FALLBACK_KEYS = ("fallback",)

#: Sibling spellings for a method carried under its own top-level key.
_METHOD_ALIAS_KEYS = ("method_planned", "method_actual", "method_performed")

#: A candidate's free-text label (``id``) — deliberately NOT used as a
#: strategy id: a per-run label like ``cand1`` is not a stable identity.
_CANDIDATE_LABEL_KEYS = ("id",)


def _method_identity(method: Dict[str, Any]) -> str:
    """The ``cand_<hash8>`` id derived from a method's OWN content.

    Only the METHOD identity feeds the hash — ``name``, ``steps``, ``why``
    and ``fallback``. The solver and the execution config are deliberately
    EXCLUDED: the same method under a different solver or a different
    ``time_limit`` is the SAME method, and hashing the tooling would scatter
    one method's history across several ids. Deterministic, so re-parsing a
    candidate or re-ordering a candidate list yields the same id.
    """
    payload = json.dumps({
        "name": str(method.get("name") or ""),
        "steps": normalize_text_list(method.get("steps"),
                                     field="method.steps"),
        "why": str(method.get("why") or ""),
        "fallback": str(method.get("fallback") or ""),
    }, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"cand_{digest[:8]}"


def normalize_candidate_payload(raw: Any, *,
                                allocate_strategy_id: bool = True
                                ) -> Dict[str, Any]:
    """Normalize a candidate payload to the ONE canonical candidate shape.

    THE single entry-point discipline for candidates: ``plan-next`` and
    ``ORHarness.predict_strategy_outcome`` normalize raw proposals before building a
    :class:`CandidateRef` / ``ActionSpec``, so the same hand-written input is
    never interpreted two different ways.

    What it accepts and how it maps it (deterministic; the scope is
    deliberately small and there is NO guesswork):

    * a **top-level** ``name`` / ``steps`` (the minimal candidate format) is
      moved into ``method.name`` / ``method.steps``. A bare string ``steps``
      is read as ONE step.
    * a method under a sibling key (``method_planned`` / ``method_actual`` /
      ``method_performed``) is unified into ``method`` when the candidate
      does not already state one.
    * a bare-string ``method`` is read as the method NAME and a
      ``method.planned`` sub-key is unpacked — both handled by
      :func:`~or_harness.core.schema.normalize_method`, which also keeps any
      unrecognized method key under ``extra`` rather than dropping it.
    * a ``solver`` stated inside the method mapping is lifted to the
      candidate's own ``solver`` field (the solver is tooling, not method).
    * a method placed in ``config`` is re-homed through
      :func:`~or_harness.world_model.attribution.check_candidate_config`.
    * a missing ``action_type`` defaults to ``execute_strategy``.
    * a missing ``strategy_id`` is ALLOCATED from the method's own content
      (:func:`_method_identity`). This does NOT mean the framework believes
      the method equals a historical one, and it is never merged by name
      similarity.

    What it REFUSES (a correctable error, raised BEFORE any model call, with
    the offending field named):

    * the top-level ``name``/``steps`` CONTRADICT a stated ``method`` — two
      sources that disagree cannot be silently reconciled;
    * a method NAMES itself but carries no step at all (steps are never
      invented);
    * a method would be silently DROPPED (method content exists that cannot
      be mapped without losing it);
    * no ``strategy_id`` AND no method content to identify one.

    What it deliberately LEAVES ALONE: a LEGACY ``ActionSpec`` payload
    (``measurement_scope`` / ``budget_hint``) is returned unchanged so the
    legacy mapping keeps its own verbatim-preserving behaviour.
    """
    if not isinstance(raw, dict):
        raise ValueError("a candidate must be a JSON object")
    # LEGACY passthrough: the ActionSpec path preserves its config verbatim
    # and refuses an unmappable scope. Re-routing it here would be a second,
    # divergent interpretation of the same input.
    if "measurement_scope" in raw or "budget_hint" in raw:
        return copy.deepcopy(raw)
    data = copy.deepcopy(raw)
    if not data.get("action_type"):
        data["action_type"] = "execute_strategy"

    errors: List[str] = []
    notes: List[str] = []

    # -- method content, from every spelling ------------------------------
    stated = data.get("method")
    if isinstance(stated, str) and stated.strip():
        stated = {"name": stated}
    elif not isinstance(stated, dict):
        stated = {}
    else:
        stated = dict(stated)
    # A top-level ``steps`` given as a bare string is ONE step.
    if isinstance(data.get("steps"), str):
        data["steps"] = [data["steps"]]

    # A solver stated INSIDE the method belonged to the candidate all along:
    # the method is the approach, the solver is the tooling. Lift it before
    # the method is normalized (which would otherwise file it under extra).
    if stated.get("solver") not in (None, "", {}) and not data.get("solver"):
        data["solver"] = str(stated.pop("solver"))
        notes.append("the solver was read from candidate.method.solver and "
                     "moved to the candidate's own `solver` field")
    else:
        stated.pop("solver", None)

    def _first(source: Dict[str, Any], keys) -> Any:
        for key in keys:
            if source.get(key) not in (None, "", [], {}):
                return source[key]
        return None

    top_name = _first(data, _METHOD_NAME_KEYS)
    top_steps = _first(data, _METHOD_STEP_KEYS)
    top_why = _first(data, _METHOD_WHY_KEYS)
    top_fallback = _first(data, _METHOD_FALLBACK_KEYS)
    method_name = _first(stated, _METHOD_NAME_KEYS)
    method_steps = _first(stated, _METHOD_STEP_KEYS)
    method_why = _first(stated, _METHOD_WHY_KEYS)
    method_fallback = _first(stated, _METHOD_FALLBACK_KEYS)

    # CONFLICT: two spellings that disagree are refused with BOTH fields
    # named — never reconciled by picking one.
    if top_name is not None and method_name is not None \
            and str(top_name).strip() != str(method_name).strip():
        errors.append(
            f"candidate.name {top_name!r} and candidate.method.name "
            f"{method_name!r} disagree: state the method name in ONE place")
    if top_steps is not None and method_steps is not None:
        if _steps_of(top_steps) != _steps_of(method_steps):
            errors.append(
                "candidate.steps and candidate.method.steps disagree: state "
                "the steps in ONE place (top level OR method, not both)")

    # A sibling method key supplies the method only when none is stated.
    sibling = None
    for key in _METHOD_ALIAS_KEYS:
        if data.get(key) not in (None, "", [], {}):
            sibling = (key, data[key])
            break
    if sibling is not None:
        if method_name is None and top_name is None \
                and method_steps is None and top_steps is None:
            value = sibling[1]
            stated = value if isinstance(value, dict) else {"name": value}
            method_name = _first(stated, _METHOD_NAME_KEYS)
            method_steps = _first(stated, _METHOD_STEP_KEYS)
            method_why = _first(stated, _METHOD_WHY_KEYS)
            method_fallback = _first(stated, _METHOD_FALLBACK_KEYS)
            notes.append(
                f"the method was read from candidate.{sibling[0]} and "
                "unified into `method`")
        data.pop(sibling[0], None)

    # Build the ONE method mapping. ``normalize_method`` keeps any leftover
    # key (a solver hint, a formulation tag, a note) under ``extra`` so no
    # method content is silently dropped.
    merged: Dict[str, Any] = {}
    for key, value in stated.items():
        if key == "planned":
            continue
        merged[key] = value
    if top_name is not None:
        merged["name"] = top_name
    if top_steps is not None:
        merged["steps"] = top_steps
    if top_why is not None and merged.get("why") in (None, "", [], {}):
        merged["why"] = top_why
    if top_fallback is not None and merged.get("fallback") in (None, "", [], {}):
        merged["fallback"] = top_fallback
    # ``params`` is the legacy NAME for the execution parameters (the
    # ActionSpec field): it belongs in ``config``, not in the method. A
    # candidate that states it must not have that config silently dropped.
    if data.get("params") not in (None, "", {}):
        config = dict(data.get("config") or {})
        for key, value in dict(data["params"]).items():
            config.setdefault(key, value)
        data["config"] = config
        data.pop("params", None)
        notes.append("candidate.params was read as execution parameters and "
                     "merged into `config`")
    # Unknown TOP-LEVEL keys are method-relevant free text (a note, an
    # insight): preserved under ``extra`` rather than dropped, so nothing a
    # caller wrote about its method disappears. Keys already folded into the
    # method (name/steps/why/fallback/params), the per-run ``id`` label and
    # the solver are NOT echoed a second time under ``extra``.
    _folded = set(_METHOD_NAME_KEYS) | set(_METHOD_STEP_KEYS) \
        | set(_METHOD_WHY_KEYS) | set(_METHOD_FALLBACK_KEYS) \
        | set(_CANDIDATE_LABEL_KEYS)
    for key in list(data):
        if key in _CANDIDATE_KEYS or key in _METHOD_ALIAS_KEYS:
            continue
        if key in _folded or data[key] in (None, "", [], {}):
            data.pop(key, None)
            continue
        merged.setdefault("extra", {})
        if isinstance(merged["extra"], dict):
            merged["extra"][key] = data[key]
        data.pop(key, None)

    # ``config`` may still carry the method under a method-ish key.
    from or_harness.world_model.attribution import check_candidate_config
    entry = check_candidate_config(data.get("config") or {}, merged)
    errors.extend(entry["errors"])
    notes.extend(entry["notes"])
    data["config"] = entry["config"]
    # ``check_candidate_config`` may return the method as a bare STRING (a
    # ``config.method`` string that was folded in). Keep whatever it resolved
    # to — dropping it here is exactly the silent-loss this function exists
    # to prevent.
    resolved = entry["method"]
    if isinstance(resolved, dict):
        merged = resolved
    elif isinstance(resolved, str) and resolved.strip():
        merged = {"name": resolved} if not merged else merged
        merged.setdefault("name", resolved)

    normalized = normalize_method(merged)
    if normalized is not None:
        data["method"] = normalized
    else:
        # A method was stated in some form but normalizes to nothing: that
        # is exactly the silent-drop failure mode this function exists to
        # prevent, so it is REFUSED rather than written as ``{}``.
        if merged:
            errors.append(
                "the candidate stated method content ("
                + ", ".join(sorted(merged)) + ") that resolves to no method "
                "name or step; give `method` a `name` and at least one step")
        data["method"] = {}

    if errors:
        raise ValueError("candidate payload could not be normalized: "
                         + "; ".join(errors))

    # -- identity ---------------------------------------------------------
    if not data.get("strategy_id"):
        method = data.get("method") or {}
        if not method:
            raise ValueError(
                "candidate has no strategy_id and no method to identify it: "
                "give it a `method` with a `name` (and steps), or cite an "
                "existing `strategy_id`")
        if allocate_strategy_id:
            data["strategy_id"] = _method_identity(method)
            notes.append(
                f"no strategy_id was supplied, so the framework allocated "
                f"{data['strategy_id']} from the METHOD content "
                f"({method.get('name')!r}). This does NOT mean the framework "
                "holds this method to be the same as any historical one, and "
                "no two methods are merged by name similarity")
    # The normalization itself is REPORTED, never silent: what was moved and
    # which id was allocated travel with the payload so a reader can retrace
    # the original input against the normalized result.
    if notes:
        data["normalization_notes"] = notes
    return data


def _steps_of(raw: Any) -> List[str]:
    """The step list a value denotes, for conflict comparison only."""
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, (list, tuple)):
        return [str(s).strip() for s in raw if str(s).strip()]
    return []


@dataclass
class CandidateRef:
    """The candidate a strategy-outcome prediction is about.

    Carries what a caller can actually know BEFORE execution: the strategy
    method/identifier, the configuration that matters, preconditions, the
    expected execution scope, and the stop conditions. Step descriptions
    may be coarse — this is not a code generator, a mathematical model, or
    an action sequence.

    ``scope`` separates ONE execution attempt from a STRATEGY EXECUTION
    WINDOW (modeling + solve + repair + verify). The two are never silently
    interchanged; see :mod:`or_harness.world_model.execution_window`.
    """

    action_type: str
    strategy_id: Optional[str] = None
    solver: Optional[str] = None
    #: What the METHOD IS, in the caller's own words: a short name and the
    #: steps it takes. Supplied BY THE CALLER, never looked up in memory —
    #: a cold-start run has no history to read, and the whole point is that
    #: the agent may propose a method the framework has never seen. The
    #: solver/config stay OUT of this (they are their own fields): a method
    #: description is about the approach, not the tooling.
    #:
    #: Shape: ``{"name": str, "steps": [str, ...], "why": str?, 
    #: "fallback": str?}``. Every part is optional, and an empty value
    #: means the caller did not describe it — never that there is nothing
    #: to describe.
    method: Dict[str, Any] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)
    preconditions: List[str] = field(default_factory=list)
    expected_scope: List[str] = field(default_factory=list)
    stop_conditions: List[str] = field(default_factory=list)
    task_id: str = ""
    episode_id: Optional[str] = None
    scope: str = "attempt"
    #: Id of the recorded execution window this candidate maps to, when one
    #: exists. Without it a window-scope prediction cannot be comparable.
    window_id: Optional[str] = None
    #: How ``scope`` was established: ``declared`` (the caller said so),
    #: ``legacy_attempt`` (the legacy spec's ``measurement_scope`` was
    #: ``attempt``) or ``default``. Recorded because "one attempt" is a
    #: narrower claim than "the whole task", and a reader must be able to
    #: tell which one was actually made.
    scope_basis: str = "default"

    def __post_init__(self) -> None:
        if self.scope not in PREDICTION_SCOPES:
            raise ValueError(f"candidate scope must be one of "
                             f"{PREDICTION_SCOPES}")
        # ONE shape for a method, at EVERY entry point. ``method`` is the
        # outer agent's own description of how the strategy is carried out
        # (``{"name": ..., "steps": [...]}``); a bare string is a common
        # shape from a hand-written candidate, and leaving it un-normalized
        # made a SAVED prediction crash on read (``dict("assignment MILP")``).
        # Normalizing HERE covers a constructed candidate, a stored one and
        # one read back from JSON alike. ``config.method`` is re-homed at
        # the prediction ENTRY point (``api.predict_strategy_outcome``),
        # which also records the normalization as a note.
        self.method = normalize_method(self.method) or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "strategy_id": self.strategy_id,
            "solver": self.solver,
            "method": copy.deepcopy(self.method),
            "config": copy.deepcopy(self.config),
            "preconditions": list(self.preconditions),
            "expected_scope": list(self.expected_scope),
            "stop_conditions": list(self.stop_conditions),
            "task_id": self.task_id,
            "episode_id": self.episode_id,
            "scope": self.scope,
            "scope_basis": self.scope_basis,
            "window_id": self.window_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CandidateRef":
        if not isinstance(data, dict) or not data.get("action_type"):
            raise ValueError("CandidateRef.action_type is required")
        return cls(
            action_type=str(data["action_type"]),
            strategy_id=(str(data["strategy_id"])
                         if data.get("strategy_id") else None),
            solver=(str(data["solver"]) if data.get("solver") else None),
            method=copy.deepcopy(data.get("method")),
            config=copy.deepcopy(dict(data.get("config") or {})),
            preconditions=normalize_text_list(
                data.get("preconditions"),
                field="CandidateRef.preconditions"),
            expected_scope=normalize_text_list(
                data.get("expected_scope"),
                field="CandidateRef.expected_scope"),
            stop_conditions=normalize_text_list(
                data.get("stop_conditions"),
                field="CandidateRef.stop_conditions"),
            task_id=str(data.get("task_id", "")),
            episode_id=(str(data["episode_id"])
                        if data.get("episode_id") else None),
            scope=str(data.get("scope", "attempt")),
            scope_basis=str(data.get("scope_basis", "default")),
            window_id=(str(data["window_id"]) if data.get("window_id")
                       else None),
        )

    @classmethod
    def from_action_spec(cls, spec, *, scope: Optional[str] = None
                         ) -> "CandidateRef":
        """Build from the legacy :class:`ActionSpec` (mechanical mapping).

        Two things this mapping refuses to do silently:

        - **Lose execution-affecting configuration.** The legacy spec's
          ``params`` (a time limit, a MIP gap target, a seed, a solver
          family, ...) and its ``budget_hint`` are carried through
          VERBATIM. Dropping them would produce a contract that describes a
          *different* candidate than the one that was actually proposed — a
          ``time_limit=60, mip_gap=0.01, seed=42`` run is not the same
          candidate as an unbounded one.
        - **Shrink a measurement scope.** The legacy ``measurement_scope``
          only maps mechanically when it is ``attempt`` (or
          ``strategy_window``). A legacy ``"task"`` scope covers the whole
          task — every attempt plus auxiliary work — which is neither of
          this contract's scopes; passing it raises rather than quietly
          relabelling a task-wide measurement as one solve attempt.

        Pass ``scope=`` explicitly to declare the scope yourself (that is
        the caller taking responsibility for the narrowing).
        """
        params = copy.deepcopy(dict(getattr(spec, "params", None) or {}))
        budget_hint = getattr(spec, "budget_hint", None)
        if budget_hint:
            # The legacy budget hint is an execution limit, not decoration:
            # keep it under its own key so it stays distinguishable from
            # the strategy's own parameters.
            params.setdefault("budget_hint", copy.deepcopy(dict(budget_hint)))
        declared = getattr(spec, "measurement_scope", "attempt")
        declared = str(declared or "attempt")
        if scope is not None:
            resolved, basis = str(scope), "declared"
        elif declared in PREDICTION_SCOPES:
            resolved = declared
            basis = "legacy_attempt" if declared == "attempt" else "legacy"
        else:
            raise ValueError(
                f"legacy measurement_scope {declared!r} has no contract "
                f"equivalent: {LEGACY_UNMAPPABLE_SCOPES.get(declared, 'it is ' + 'not one of ' + str(PREDICTION_SCOPES))} "
                f"Pass scope=... explicitly to declare "
                f"{'/'.join(PREDICTION_SCOPES)} instead of silently "
                "shrinking it to one attempt")
        return cls(
            action_type=str(getattr(spec, "action_type", "")),
            strategy_id=getattr(spec, "strategy_id", None),
            solver=getattr(spec, "solver", None),
            # The METHOD travels as its own field. It is deliberately NOT
            # folded into ``config``: ``config`` is what the execution runs
            # with (a time limit, a gap target), while the method is what
            # the approach IS. Merging them would send solver settings as
            # prose and lose the method in the execution parameters.
            method=copy.deepcopy(getattr(spec, "method", None) or {}),
            config=params,
            task_id=str(getattr(spec, "task_id", "")),
            episode_id=getattr(spec, "episode_id", None),
            scope=resolved,
            scope_basis=basis,
            window_id=getattr(spec,'window_id',None),
            preconditions=list(getattr(spec,'preconditions',[]) or []),
            expected_scope=list(getattr(spec,'expected_scope',[]) or []),
            stop_conditions=list(getattr(spec,'stop_conditions',[]) or []),
        )


# ---------------------------------------------------------------------------
# benefit / cost / risk / uncertainty
# ---------------------------------------------------------------------------


@dataclass
class BenefitEstimate:
    """The predicted GAIN, with its metric, unit and baseline.

    ``kind`` says what currency the number is in. ``value`` of ``None``
    means unknown — never a placeholder zero, which would read as "no
    gain" when the truth is "not predicted".
    """

    kind: str
    metric: str
    unit: str = ""
    value: Optional[float] = None
    interval: Optional[Tuple[float, float]] = None
    #: WHAT the interval is about (see :data:`INTERVAL_KINDS`). ``None`` is
    #: the legacy case: a range whose kind was never stated. Never
    #: auto-filled, so an old prediction is not silently relabelled.
    interval_kind: Optional[str] = None
    #: The NOMINAL coverage level the interval claims (e.g. 0.9), when the
    #: model stated one. ``None`` = not stated, never a default.
    interval_coverage: Optional[float] = None
    baseline: Optional[BaselineStatement] = None
    feasible: Optional[bool] = None
    progress_shape: Optional[Dict[str, Any]] = None
    notes: List[str] = field(default_factory=list)
    observation_rule_version: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in BENEFIT_KINDS:
            raise ValueError(f"benefit kind must be one of {BENEFIT_KINDS}")
        if not self.metric:
            raise ValueError("benefit metric is required (what is measured)")
        if self.interval_kind is not None \
                and self.interval_kind not in INTERVAL_KINDS:
            raise ValueError(
                f"benefit interval_kind must be one of {INTERVAL_KINDS} "
                f"or None (unstated); got {self.interval_kind!r}")
        if self.interval_coverage is not None \
                and not (0.0 < float(self.interval_coverage) < 1.0):
            raise ValueError(
                "benefit interval_coverage must be a nominal level in "
                "(0, 1) when stated")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "metric": self.metric,
            "unit": self.unit,
            "value": self.value,
            "interval": (list(self.interval)
                         if self.interval is not None else None),
            "interval_kind": self.interval_kind,
            "interval_coverage": self.interval_coverage,
            "baseline": (self.baseline.to_dict()
                         if self.baseline is not None else None),
            "feasible": self.feasible,
            "progress_shape": copy.deepcopy(self.progress_shape),
            "notes": list(self.notes),
            "observation_rule_version": self.observation_rule_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenefitEstimate":
        if not isinstance(data, dict):
            raise ValueError("BenefitEstimate must be a JSON object")
        raw_interval = data.get("interval")
        raw_baseline = data.get("baseline")
        raw_kind = data.get("interval_kind")
        raw_coverage = data.get("interval_coverage")
        return cls(
            kind=str(data.get("kind", "solution_quality")),
            metric=str(data.get("metric", "")),
            unit=str(data.get("unit", "")),
            value=((data["value"] if data.get("metric") == FAITHFUL_G_METRIC else float(data["value"]))
                   if data.get("value") is not None else None),
            interval=((float(raw_interval[0]), float(raw_interval[1]))
                      if isinstance(raw_interval, (list, tuple))
                      and len(raw_interval) == 2 else None),
            # An UNKNOWN interval_kind string is preserved verbatim rather
            # than dropped: a reader can still see the model stated one,
            # and validation reports it instead of silently erasing it.
            interval_kind=(str(raw_kind) if raw_kind else None),
            interval_coverage=(float(raw_coverage)
                               if raw_coverage is not None else None),
            baseline=(BaselineStatement.from_dict(raw_baseline)
                      if isinstance(raw_baseline, dict) else None),
            feasible=data.get("feasible"),
            progress_shape=copy.deepcopy(data.get("progress_shape")),
            notes=normalize_text_list(data.get("notes"),
                                      field="BenefitEstimate.notes"),
            observation_rule_version=data.get("observation_rule_version"),
        )


@dataclass
class ExpectedCost:
    """The predicted resource cost of the candidate (CostVector + mask).

    Kept SEPARATE from :attr:`PredictionTrace.call_cost` — the prediction
    call's own real spend. Conflating the two would either hide the
    prediction's cost or bill the candidate for a call it never made.

    New token forecasts use ``output_tokens``: tokens generated by the
    execution model, not input tokens or the world-model call's usage.
    Historical ``llm_tokens`` declarations retain their input-plus-output
    meaning and are never converted into output-token predictions.

    For new remaining forecasts, ``retries`` means the expected additional
    solve attempts AFTER the bound baseline attempt. The framework freezes
    its observation version on ``trace.model_info``. Old predictions retain
    their original convention; execution costs remain 0/1 increments.

    ``scope`` names WHICH span the predicted values cover, so the close-out
    can observe the SAME span instead of defaulting to a single attempt:

    - ``"remaining_to_candidate_end"``: the active candidate implementation window,
      from planning completion to the next real planning start, confirmed host candidate stop or task termination.
    - ``"remaining_to_task_end"`` (historical): the cost from
      THIS decision's anchor to the END of the task, covering the later
      modelling, coding, tool calls, solving, checking, repair and retries.
      The observation is the SAME remaining span, not the first attempt.
    - ``"attempt"``: ONE solve attempt (a legacy/explicit narrow claim).
    - ``"strategy_window"``: the whole window of one selection round.

    The scope is DECLARED with the prediction, never re-chosen after the
    result is seen: comparing a remaining-cost prediction against a single
    attempt is a unit error, and so is the reverse.
    """

    expected: Optional[CostVector] = None
    measured: List[str] = field(default_factory=list)
    scope: str = COST_CANDIDATE_SCOPE
    notes: List[str] = field(default_factory=list)
    #: ``wm-c-predict/6`` when this cost was produced by the active
    #: four-dimensional candidate-window contract. ``None`` = an archived
    #: prediction written before that contract; its values stay READABLE but
    #: never enter new U/C calibration or normalization.
    prediction_contract: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "expected": (self.expected.to_dict()
                         if self.expected is not None else None),
            "expected_measured": list(self.measured),
            "scope": self.scope,
            "notes": list(self.notes),
        }
        if self.prediction_contract is not None:
            out["prediction_contract"] = self.prediction_contract
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExpectedCost":
        data = data or {}
        raw = data.get("expected")
        vector = (CostVector.from_dict(raw) if isinstance(raw, dict)
                  else None)
        measured = [str(d) for d in (data.get("expected_measured") or [])
                    if d in COST_DIMENSIONS]
        if vector is not None:
            vector.measured = set(measured)
        scope = str(data.get("scope") or "remaining_to_task_end")
        if scope not in COST_SCOPE_KINDS:
            # An unreadable scope is NOT silently coerced to a compatible
            # one: it is kept as-is so the close-out refuses to compare it.
            scope = str(data.get("scope") or "")
        return cls(expected=vector, measured=measured, scope=scope,
                   notes=normalize_text_list(data.get("notes"),
                                             field="ExpectedCost.notes"),
                   prediction_contract=(str(data["prediction_contract"])
                                        if data.get("prediction_contract")
                                        else None))


@dataclass
class RiskEvent:
    """One risk EVENT with its loss meaning, kept separate from cost.

    ``probability`` and ``severity`` are ``None`` when no basis exists —
    neither is invented. Rework cost is NOT modelled here: it belongs to the
    cost vector, so a decision layer cannot double-count it.
    """

    event: str
    probability: Optional[float] = None
    severity: Optional[float] = None
    severity_unit: str = ""
    basis: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event": self.event,
            "probability": self.probability,
            "severity": self.severity,
            "severity_unit": self.severity_unit,
            "basis": self.basis,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RiskEvent":
        if not isinstance(data, dict) or not data.get("event"):
            raise ValueError("RiskEvent.event is required")
        return cls(
            event=str(data["event"]),
            probability=data.get("probability"),
            severity=(float(data["severity"])
                      if data.get("severity") is not None else None),
            severity_unit=str(data.get("severity_unit", "")),
            basis=(str(data["basis"]) if data.get("basis") else None),
            notes=normalize_text_list(data.get("notes"),
                                      field="RiskEvent.notes"),
        )


@dataclass
class RiskStatement:
    """The predicted risk/loss of the candidate, as named events."""

    events: List[RiskEvent] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"events": [e.to_dict() for e in self.events],
                "notes": list(self.notes)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RiskStatement":
        data = data or {}
        return cls(events=[RiskEvent.from_dict(e)
                           for e in (data.get("events") or [])],
                   notes=normalize_text_list(data.get("notes"),
                                             field="RiskStatement.notes"))


@dataclass
class UncertaintyStatement:
    """Uncertainty, with execution randomness separated from evidence gaps.

    Two optional components, because they are different things and a caller
    need not produce both:

    - ``execution_randomness``: variance inherent to running the candidate
      (solver heuristics, timing).
    - ``knowledge_gap``: how little evidence the prediction rests on.

    ``source`` records where the numbers came from. A model's self-reported
    confidence is ``model_self_report`` and is explicitly NOT a calibrated
    probability; ``missing`` says which component could not be estimated and
    why, so an absent number is never read as "no uncertainty".
    """

    source: str = "not_estimated"
    execution_randomness: Optional[float] = None
    knowledge_gap: Optional[float] = None
    basis: List[str] = field(default_factory=list)
    missing: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.source not in UNCERTAINTY_SOURCES:
            raise ValueError(
                f"uncertainty source must be one of {UNCERTAINTY_SOURCES}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "execution_randomness": self.execution_randomness,
            "knowledge_gap": self.knowledge_gap,
            "basis": list(self.basis),
            "missing": dict(self.missing),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UncertaintyStatement":
        data = data or {}
        return cls(
            source=str(data.get("source", "not_estimated")),
            execution_randomness=(
                float(data["execution_randomness"])
                if data.get("execution_randomness") is not None else None),
            knowledge_gap=(float(data["knowledge_gap"])
                           if data.get("knowledge_gap") is not None
                           else None),
            basis=normalize_text_list(
                data.get("basis"), field="UncertaintyStatement.basis"),
            missing={str(k): str(v) for k, v in
                     (data.get("missing") or {}).items()},
            notes=normalize_text_list(
                data.get("notes"), field="UncertaintyStatement.notes"),
        )


# ---------------------------------------------------------------------------
# capability evolution: learning operation, change, verification
# ---------------------------------------------------------------------------


@dataclass
class ExpectedChange:
    """One predicted future-performance change, with its baseline.

    ``direction`` is ``increase`` / ``decrease`` / ``unchanged`` /
    ``unknown``. ``value`` is optional and, when present, is in the metric's
    own unit — the contract never forces every change into a 0-1 score.
    """

    metric: str
    direction: str = "unknown"
    value: Optional[float] = None
    interval: Optional[Tuple[float, float]] = None
    unit: str = ""
    baseline: Optional[BaselineStatement] = None
    #: Which direction is the IMPROVEMENT for this metric (see
    #: :data:`BENEFICIAL_DIRECTIONS`). Without it a negative value is
    #: ambiguous: a shorter runtime is good, a lower completion rate is
    #: not.
    beneficial_direction: str = "increase"
    #: ``absolute`` or ``relative`` (see :data:`CHANGE_VALUE_KINDS`).
    value_kind: str = "absolute"
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.direction not in CHANGE_DIRECTIONS:
            raise ValueError("direction must be increase/decrease/unchanged/"
                             "unknown")
        if self.beneficial_direction not in BENEFICIAL_DIRECTIONS:
            raise ValueError(f"beneficial_direction must be one of "
                             f"{BENEFICIAL_DIRECTIONS}")
        if self.value_kind not in CHANGE_VALUE_KINDS:
            raise ValueError(f"value_kind must be one of "
                             f"{CHANGE_VALUE_KINDS}")

    @property
    def is_improvement(self) -> Optional[bool]:
        """Whether the predicted change is an improvement, when known.

        ``None`` when the direction is unknown or the metric's sign
        carries no quality meaning: an unstated direction is not
        silently read as good news.
        """
        if self.direction == "unknown" or self.beneficial_direction == \
                "either":
            return None
        return self.direction == self.beneficial_direction

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "direction": self.direction,
            "value": self.value,
            "interval": (list(self.interval)
                         if self.interval is not None else None),
            "unit": self.unit,
            "baseline": (self.baseline.to_dict()
                         if self.baseline is not None else None),
            "beneficial_direction": self.beneficial_direction,
            "value_kind": self.value_kind,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExpectedChange":
        if not isinstance(data, dict) or not data.get("metric"):
            raise ValueError("ExpectedChange.metric is required")
        raw_interval = data.get("interval")
        raw_baseline = data.get("baseline")
        return cls(
            metric=str(data["metric"]),
            direction=str(data.get("direction", "unknown")),
            value=(float(data["value"])
                   if data.get("value") is not None else None),
            interval=((float(raw_interval[0]), float(raw_interval[1]))
                      if isinstance(raw_interval, (list, tuple))
                      and len(raw_interval) == 2 else None),
            unit=str(data.get("unit", "")),
            baseline=(BaselineStatement.from_dict(raw_baseline)
                      if isinstance(raw_baseline, dict) else None),
            beneficial_direction=str(data.get("beneficial_direction",
                                              "increase")),
            value_kind=str(data.get("value_kind", "absolute")),
            notes=normalize_text_list(data.get("notes"),
                                      field="ExpectedChange.notes"),
        )


@dataclass
class VerificationCondition:
    """What would actually CONFIRM the predicted capability change.

    Three separate things are recorded, because they are routinely confused:

    - ``prediction_made``: the prediction exists (this object);
    - ``fact_bound``: the real evidence landed and can be bound to it;
    - ``effect_verified``: the predicted improvement was observed.

    Only the third supports a claim that the harness got stronger. Adding
    knowledge entries, accumulating evidence, or a model asserting an
    improvement is none of the three.
    """

    condition: str
    evaluable: bool = False
    check_basis: Optional[str] = None
    prediction_made: bool = True
    fact_bound: bool = False
    effect_verified: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "condition": self.condition,
            "evaluable": bool(self.evaluable),
            "check_basis": self.check_basis,
            "prediction_made": bool(self.prediction_made),
            "fact_bound": bool(self.fact_bound),
            "effect_verified": bool(self.effect_verified),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VerificationCondition":
        if not isinstance(data, dict) or not data.get("condition"):
            raise ValueError("VerificationCondition.condition is required")
        return cls(
            condition=str(data["condition"]),
            evaluable=bool(data.get("evaluable", False)),
            check_basis=(str(data["check_basis"])
                         if data.get("check_basis") else None),
            prediction_made=bool(data.get("prediction_made", True)),
            fact_bound=bool(data.get("fact_bound", False)),
            effect_verified=bool(data.get("effect_verified", False)),
            notes=normalize_text_list(data.get("notes"),
                                      field="VerificationCondition.notes"),
        )


# ---------------------------------------------------------------------------
# strategy outcome and its same-call capability-gain statement
# ---------------------------------------------------------------------------


#: The three EXPLICIT stances a model may take on a candidate's H+ block
#: (see :class:`CapabilityGain.assessment`). The empty string is NOT one of
#: them: it means the model never stated a stance at all.
CAPABILITY_GAIN_ASSESSMENTS = ("expected", "none", "insufficient_basis")


@dataclass
class CapabilityGain:
    """Same-call learning hypothesis and binary induction decision.

    New requests carry decision=0/1. The framework freezes its scheduling
    value and missing/invalid diagnostics in trace.model_info.hplus. It
    never enters G/C/R strategy utility. A positive with incomplete prose
    still requires a review after a real execution; it is not observed gain.
    Claim, applies_to, basis and verification_conditions explain the lead.
    Expected changes keep their own metrics/units. Historical assessment
    and missing values retain their original, non-binary semantics.
    """

    #: The model's EXPLICIT stance on this candidate's H+: "expected"
    #: (a gain is expected — carry a claim / expected_changes), "none"
    #: (no new gain expected) or "insufficient_basis" (cannot judge).
    #: Empty means NO stance was stated — kept distinct from "none" so an
    #: old payload is never retroactively read as "the model saw no gain".
    assessment: str = ""
    #: New requests use this binary induction switch. None on legacy rows
    #: remains unstated, rather than being read as an explicit zero.
    decision: Optional[int] = None
    claim: str = ""
    #: Which problems/structures the gain would apply to (free text; a
    #: structural target is a description, never a fabricated cell id).
    applies_to: List[str] = field(default_factory=list)
    expected_changes: List[ExpectedChange] = field(default_factory=list)
    #: Real evidence / verification / reuse conditions that would confirm
    #: the gain (e.g. "reuse on a task whose CIR has resource_coupling>0.5
    #: and solve it at least as well").
    evidence_required: List[str] = field(default_factory=list)
    verification_conditions: List[VerificationCondition] = field(
        default_factory=list)
    degradation_risk: Optional[RiskStatement] = None
    #: What the model is unsure about, and what might yield NO gain.
    uncertainty: List[str] = field(default_factory=list)
    basis: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def claimed(self) -> bool:
        """Whether any gain is actually claimed.

        A block with no ``expected_changes`` and no ``claim`` says nothing:
        it is EMPTY, not a positive default. The framework never reads an
        empty gain as "this candidate improves capability". This is the
        CONTENT dimension; ``assessment`` is the separate STANCE dimension
        (a block may state ``assessment="none"`` and claim nothing).
        """
        return bool(self.claim or self.expected_changes
                    or self.evidence_required)

    @property
    def assessed(self) -> bool:
        """Whether the model stated an explicit stance at all.

        ``False`` means no stance was given (an old payload, or a silent
        omission) — which is NOT the same as ``assessment="none"``.
        """
        return self.assessment in CAPABILITY_GAIN_ASSESSMENTS

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "assessment": self.assessment,
            "claim": self.claim,
            "applies_to": list(self.applies_to),
            "expected_changes": [c.to_dict() for c in self.expected_changes],
            "evidence_required": list(self.evidence_required),
            "verification_conditions": [v.to_dict() for v in
                                        self.verification_conditions],
            "degradation_risk": (self.degradation_risk.to_dict()
                                 if self.degradation_risk is not None
                                 else None),
            "uncertainty": list(self.uncertainty),
            "basis": list(self.basis),
            "notes": list(self.notes),
            "claimed": self.claimed,
        }
        if self.decision is not None:
            result["decision"] = self.decision
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CapabilityGain":
        if not isinstance(data, dict):
            raise ValueError("CapabilityGain must be a JSON object")
        assessment = str(data.get("assessment") or "")
        if assessment and assessment not in CAPABILITY_GAIN_ASSESSMENTS:
            # An illegal stance is a MALFORMED block: the caller drops the
            # whole H+ block (the existing local-error path) rather than
            # guessing which stance was meant.
            raise ValueError(
                f"CapabilityGain.assessment must be one of "
                f"{CAPABILITY_GAIN_ASSESSMENTS} or empty (not stated), "
                f"got {assessment!r}")
        raw_changes = data.get("expected_changes")
        changes: List[ExpectedChange] = []
        for item in (raw_changes or []):
            if isinstance(item, dict):
                changes.append(ExpectedChange.from_dict(item))
        raw_conditions = data.get("verification_conditions")
        conditions: List[VerificationCondition] = []
        for item in (raw_conditions or []):
            if isinstance(item, dict):
                conditions.append(VerificationCondition.from_dict(item))
        raw_risk = data.get("degradation_risk")
        return cls(
            assessment=assessment,
            decision=(int(data["decision"]) if type(data.get("decision")) in (int, float)
                      and data["decision"] in (0, 1) else None),
            claim=str(data.get("claim") or ""),
            applies_to=normalize_text_list(
                data.get("applies_to"), field="CapabilityGain.applies_to"),
            expected_changes=changes,
            evidence_required=normalize_text_list(
                data.get("evidence_required"),
                field="CapabilityGain.evidence_required"),
            verification_conditions=conditions,
            degradation_risk=(RiskStatement.from_dict(raw_risk)
                              if isinstance(raw_risk, dict) else None),
            uncertainty=normalize_text_list(
                data.get("uncertainty"), field="CapabilityGain.uncertainty"),
            basis=normalize_text_list(data.get("basis"),
                                      field="CapabilityGain.basis"),
            notes=normalize_text_list(data.get("notes"),
                                      field="CapabilityGain.notes"),
        )


@dataclass
class StrategyOutcomePrediction:
    """Contract 1: what a candidate strategy's execution would produce.

    Answers, for one candidate under the current P/X and harness condition:
    benefit G (with metric, unit and baseline), resource cost c (CostVector,
    measured mask preserved), risk/loss L (named events, separate from cost)
    and uncertainty (execution randomness vs evidence gap). ``status`` of
    ``contract_only`` means the contract exists but no prediction service
    produced values — the honest state of this build.
    """

    candidate: CandidateRef
    prediction_id: str = field(default_factory=lambda: new_prediction_id("sp"))
    prediction_type: str = "strategy_outcome"
    contract_version: str = CONTRACT_VERSION
    status: str = "draft"
    benefit: Optional[BenefitEstimate] = None
    cost: Optional[ExpectedCost] = None
    risk: Optional[RiskStatement] = None
    uncertainty: Optional[UncertaintyStatement] = None
    #: The candidate's POTENTIAL capability gain (H+), predicted in the SAME
    #: call as benefit/cost/risk. It is EXPLANATORY: it is never written
    #: into the harness capability evidence, never scored as a composite
    #: number, and never a claim that the harness got stronger. ``None``
    #: means no gain block was produced — never "no gain" and never "a
    #: gain". See :class:`CapabilityGain`.
    capability_gain: Optional[CapabilityGain] = None
    trace: Optional[PredictionTrace] = None
    #: Whether a prediction SERVICE is deployed for this kind in this build.
    #: False is a first-class state: the contract is implemented, the
    #: service is not attached. It requires BOTH a configured provider and
    #: an implementation for the kind.
    service_available: bool = False
    #: A provider object is attached (a weaker fact than
    #: ``service_available``: a configured provider does not by itself make
    #: any prediction happen).
    provider_configured: bool = False
    #: This build implements a service for this kind at all.
    service_implemented: bool = False
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.prediction_type != "strategy_outcome":
            raise ValueError("prediction_type must be 'strategy_outcome'")
        if self.trace is None:
            self.trace = PredictionTrace(
                prediction_kind="strategy_outcome",
                input_snapshot_id="")
        elif self.trace.prediction_kind != "strategy_outcome":
            raise ValueError("trace.prediction_kind must be "
                             "'strategy_outcome'")

    @property
    def scope(self) -> str:
        return self.candidate.scope

    @property
    def prediction_made(self) -> bool:
        """Whether a real prediction was produced (not just a schema).

        Deliberately narrower than ``status == 'valid'``: this is the
        single question "did a model actually produce and pass a
        prediction here?".
        """
        return self.status == "valid"

    @property
    def has_predicted_content(self) -> bool:
        """Whether any predicted quantity is present at all.

        An all-empty contract is a schema object, never a forecast — the
        check that stops "no prediction was made" from being labelled
        ``valid``.
        """
        return any(value is not None for value in
                   (self.benefit, self.cost, self.risk, self.uncertainty))

    @property
    def claims_capability_gain(self) -> bool:
        """Whether a NON-EMPTY capability-gain block was predicted.

        Kept SEPARATE from:class:`has_predicted_content`: an H+ prediction
        never by itself makes a prediction "content-ful" for the purpose of
        the benefit/cost/risk contract, and its absence never invalidates
        the rest of the prediction.
        """
        return self.capability_gain is not None \
            and self.capability_gain.claimed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "prediction_id": self.prediction_id,
            "prediction_type": self.prediction_type,
            "status": self.status,
            "prediction_made": self.prediction_made,
            "has_predicted_content": self.has_predicted_content,
            "service_available": bool(self.service_available),
            "provider_configured": bool(self.provider_configured),
            "service_implemented": bool(self.service_implemented),
            "scope": self.candidate.scope,
            "candidate": self.candidate.to_dict(),
            "benefit": (self.benefit.to_dict()
                        if self.benefit is not None else None),
            "cost": self.cost.to_dict() if self.cost is not None else None,
            "risk": self.risk.to_dict() if self.risk is not None else None,
            "uncertainty": (self.uncertainty.to_dict()
                            if self.uncertainty is not None else None),
            "capability_gain": (self.capability_gain.to_dict()
                                if self.capability_gain is not None
                                else None),
            "claims_capability_gain": self.claims_capability_gain,
            "trace": self.trace.to_dict(),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StrategyOutcomePrediction":
        if not isinstance(data, dict):
            raise ValueError("StrategyOutcomePrediction must be a JSON object")
        version = str(data.get("contract_version", ""))
        if version not in SUPPORTED_CONTRACT_VERSIONS:
            raise UnsupportedContractVersion(version)
        if not data.get("prediction_id"):
            raise ValueError("prediction_id is required")
        # A record written before the vocabularies were unified may carry a
        # service-side failure word. It is NORMALIZED (never rejected) and
        # the original is kept, so an old failure reads back with the reason
        # it actually had.
        status, legacy_status = normalize_stored_status(
            data.get("status", "draft"))
        if status not in CONTRACT_STATUSES:
            raise ValueError(f"status must be one of {CONTRACT_STATUSES}")
        raw_benefit = data.get("benefit")
        raw_cost = data.get("cost")
        raw_risk = data.get("risk")
        raw_unc = data.get("uncertainty")
        raw_gain = data.get("capability_gain")
        raw_trace = data.get("trace")
        trace = PredictionTrace.from_dict(raw_trace or {})
        if legacy_status is not None:
            trace.model_info.setdefault("legacy_status", legacy_status)
            error = data.get("error")
            if error:
                trace.model_info.setdefault("error", str(error))
        return cls(
            candidate=CandidateRef.from_dict(data.get("candidate") or {}),
            prediction_id=str(data["prediction_id"]),
            prediction_type=str(data.get("prediction_type",
                                         "strategy_outcome")),
            contract_version=version,
            status=status,
            benefit=(BenefitEstimate.from_dict(raw_benefit)
                     if isinstance(raw_benefit, dict) else None),
            cost=(ExpectedCost.from_dict(raw_cost)
                  if isinstance(raw_cost, dict) else None),
            risk=(RiskStatement.from_dict(raw_risk)
                  if isinstance(raw_risk, dict) else None),
            uncertainty=(UncertaintyStatement.from_dict(raw_unc)
                         if isinstance(raw_unc, dict) else None),
            capability_gain=(CapabilityGain.from_dict(raw_gain)
                             if isinstance(raw_gain, dict) else None),
            trace=trace,
            service_available=bool(data.get("service_available", False)),
            provider_configured=bool(data.get("provider_configured", False)),
            service_implemented=bool(data.get("service_implemented", False)),
            notes=normalize_text_list(
                data.get("notes"),
                field="StrategyOutcomePrediction.notes"),
        )


class UnsupportedContractVersion(ValueError):
    """Raised when a payload names a contract version this build cannot read.

    Explicit failure, never a guessed parse: reading an unknown version as
    if it were the current one would silently invent semantics.
    """

    def __init__(self, version: str):
        self.version = version
        super().__init__(
            f"unsupported contract version {version!r}: this build reads "
            f"{SUPPORTED_CONTRACT_VERSIONS} plus legacy unversioned payloads "
            f"({LEGACY_CONTRACT_VERSION})")


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def validate_strategy_outcome(prediction: StrategyOutcomePrediction
                              ) -> List[str]:
    """Validate contract 1. Empty list = valid.

    ``contract_only`` is validated too: a contract with no service attached
    must still be internally consistent, and it must NOT carry numbers that
    only a service could have produced.
    """
    problems: List[str] = []
    if prediction.contract_version not in SUPPORTED_CONTRACT_VERSIONS:
        problems.append(f"unsupported contract_version "
                        f"{prediction.contract_version!r}")
    if prediction.status not in CONTRACT_STATUSES:
        problems.append(f"status {prediction.status!r} not in "
                        f"{CONTRACT_STATUSES}")
    if prediction.status == "valid" and not prediction.service_available:
        problems.append(
            "status='valid' requires a prediction service: a contract with "
            "no service attached is 'contract_only'")
    if prediction.status == "valid" and not prediction.has_predicted_content:
        problems.append(
            "status='valid' requires predicted content: a contract with no "
            "benefit/cost/risk/uncertainty is a SCHEMA object, not a "
            "prediction — a configured provider does not by itself make a "
            "forecast happen")
    if prediction.status == "contract_only" \
            and prediction.service_available \
            and prediction.has_predicted_content:
        problems.append(
            "status='contract_only' with predicted content and an available "
            "service is contradictory: carrying a real prediction while "
            "claiming none was made is exactly the confusion this status "
            "exists to prevent")
    if prediction.status == "contract_only" \
            and not prediction.provider_configured \
            and not prediction.service_implemented:
        # Not a problem: the honest default. Named here so the reader sees
        # the state is deliberate.
        pass
    if not prediction.candidate.strategy_id \
            and prediction.candidate.action_type == "execute_strategy":
        problems.append("an execute_strategy candidate requires a "
                        "strategy_id (the prediction is about a strategy)")
    if prediction.candidate.scope == "strategy_window" \
            and not prediction.candidate.window_id:
        problems.append(
            "scope='strategy_window' requires a recorded window_id: a "
            "window-scope prediction with no real window is not comparable")
    if prediction.candidate.scope == "strategy_window" \
            and prediction.status == "valid" \
            and prediction.trace.comparable \
            and prediction.trace.not_comparable_reasons:
        problems.append(
            "a comparable window-scope prediction must carry no "
            "not_comparable_reasons: the two flags contradict each other")
    benefit = prediction.benefit
    if benefit is not None:
        if benefit.metric == FAITHFUL_G_METRIC:
            if benefit.kind != "effective_completion" or benefit.unit != "probability":
                problems.append("faithful G requires effective_completion/probability")
            if benefit.observation_rule_version not in FAITHFUL_G_OBSERVATION_VERSIONS:
                problems.append("faithful G requires its declared observation rule version")
            if benefit.value is not None and not is_g_probability(benefit.value):
                problems.append("faithful G benefit.value must be finite and in [0, 1]")
        if benefit.metric != FAITHFUL_G_METRIC and benefit.value is not None and not _finite(benefit.value):
            problems.append("benefit.value is not a finite number")
        if benefit.kind == "solution_quality" and benefit.value is not None \
                and not (0.0 <= float(benefit.value) <= 1.0):
            problems.append(
                "benefit.value for kind='solution_quality' must be in "
                "[0, 1]: this build's solution-quality currency is a "
                "NORMALIZED metric (e.g. 1-gap). A raw objective value is "
                "not silently clamped or rescaled — declare the metric you "
                "actually mean (metric/unit) or use a different kind")
        if benefit.interval is not None:
            lo, hi = benefit.interval
            if not _finite(lo) or not _finite(hi) or lo > hi:
                problems.append("benefit.interval must be finite with lo<=hi")
        if benefit.value is not None and benefit.baseline is None:
            problems.append(
                "benefit.value requires a baseline: a gain with no baseline "
                "is not a prediction")
    cost = prediction.cost
    if cost is not None and cost.expected is not None:
        active_contract = cost.prediction_contract in (
            COST_PREDICTION_CONTRACT_VERSION, "wm-c-predict/5", "wm-c-predict/4")
        if cost.prediction_contract == COST_PREDICTION_CONTRACT_VERSION and cost.scope != COST_CANDIDATE_SCOPE:
            problems.append("current C prediction must declare the candidate implementation scope")
        if active_contract:
            # The NEW contract prices ONLY the four remaining-task targets.
            # A legacy observation dimension in a new prediction is a
            # validation error, never silently charged or renamed.
            for dim in PREDICTED_COST_DIMENSIONS:
                value = getattr(cost.expected, dim)
                if not _finite(value) or float(value) < 0:
                    problems.append(f"cost.expected.{dim} must be finite "
                                    "and >= 0")
            for dim in cost.measured:
                if dim not in PREDICTED_COST_DIMENSIONS:
                    if dim in COST_DIMENSIONS:
                        problems.append(
                            f"cost.expected_measured.{dim} is a historical "
                            "observation dimension, not an active C "
                            "prediction target; use only "
                            f"{list(PREDICTED_COST_DIMENSIONS)}")
                    else:
                        problems.append(
                            "cost.expected_measured has unknown dimension "
                            f"{dim!r}")
        else:
            # Archived predictions keep their original validation: they are
            # READABLE, but their dimensions are excluded from new U and C
            # calibration by the consumers.
            for dim in COST_DIMENSIONS:
                value = getattr(cost.expected, dim)
                if not _finite(value) or float(value) < 0:
                    problems.append(f"cost.expected.{dim} must be finite and "
                                    ">= 0")
            for dim in cost.measured:
                if dim not in COST_DIMENSIONS:
                    problems.append(f"cost.expected_measured has unknown "
                                    f"dimension {dim!r}")
    risk = prediction.risk
    if risk is not None:
        for index, event in enumerate(risk.events):
            if not event.event:
                problems.append(f"risk.events[{index}].event is required")
            if event.probability is not None \
                    and not _prob(event.probability):
                problems.append(
                    f"risk.events[{index}].probability must be in [0, 1]")
            if event.severity is not None and not _finite(event.severity):
                problems.append(
                    f"risk.events[{index}].severity must be finite")
    uncertainty = prediction.uncertainty
    if uncertainty is not None:
        for name in ("execution_randomness", "knowledge_gap"):
            value = getattr(uncertainty, name)
            if value is not None and not _prob(value):
                problems.append(f"uncertainty.{name} must be in [0, 1]")
        if uncertainty.source == "model_self_report" \
                and (uncertainty.execution_randomness is not None
                     or uncertainty.knowledge_gap is not None):
            problems.append(
                "uncertainty.source='model_self_report' carrying numeric "
                "components is not a calibrated probability: store the "
                "model's self-report in notes/model_info, or restate the "
                "components under an honest source "
                "(framework_heuristic/measured). A self-report may not be "
                "relabeled to pass validation")
    capability_gain = prediction.capability_gain
    if capability_gain is not None:
        # H+ is EXPLANATORY content about a candidate's potential gain. It
        # is validated for internal consistency only — its ABSENCE never
        # invalidates the benefit/cost/risk, and its presence never makes
        # the harness "stronger". A gain that names no metric, or a change
        # value with no baseline to compare against, is a malformed claim
        # rather than a weaker one.
        if capability_gain.assessment \
                and capability_gain.assessment \
                not in CAPABILITY_GAIN_ASSESSMENTS:
            problems.append(
                "capability_gain.assessment must be one of "
                f"{CAPABILITY_GAIN_ASSESSMENTS} or empty (not stated)")
        for index, change in enumerate(capability_gain.expected_changes):
            if not change.metric:
                problems.append(
                    f"capability_gain.expected_changes[{index}].metric is "
                    "required: a gain with no metric is unfalsifiable")
            if change.value is not None and change.baseline is None:
                problems.append(
                    f"capability_gain.expected_changes[{index}].value "
                    "requires a baseline: a change with no reference is not "
                    "a prediction")
            if change.value is not None and not _finite(change.value):
                problems.append(
                    f"capability_gain.expected_changes[{index}].value is "
                    "not a finite number")
        for index, condition in enumerate(
                capability_gain.verification_conditions):
            if not condition.condition:
                problems.append(
                    f"capability_gain.verification_conditions[{index}]"
                    ".condition is required")
        gain_risk = capability_gain.degradation_risk
        if gain_risk is not None:
            for index, event in enumerate(gain_risk.events):
                if not event.event:
                    problems.append(
                        f"capability_gain.degradation_risk.events[{index}]"
                        ".event is required")
                if event.probability is not None \
                        and not _prob(event.probability):
                    problems.append(
                        f"capability_gain.degradation_risk.events[{index}]"
                        ".probability must be in [0, 1]")
    if prediction.trace is None:
        problems.append("trace is required (version, input, evidence, "
                        "unsupported fields)")
    else:
        if prediction.trace.prediction_kind != "strategy_outcome":
            problems.append("trace.prediction_kind must be "
                            "'strategy_outcome'")
        if prediction.status == "valid" \
                and not prediction.trace.input_snapshot_id:
            problems.append(
                "a valid prediction requires the frozen input snapshot id "
                "it was conditioned on")
    return problems


def validate_contract(prediction) -> List[str]:
    """Dispatch validation by prediction type."""
    if isinstance(prediction, StrategyOutcomePrediction):
        return validate_strategy_outcome(prediction)
    return [f"unknown contract type {type(prediction).__name__}"]


# ---------------------------------------------------------------------------
# version identification + legacy compatibility
# ---------------------------------------------------------------------------


def detect_payload_version(payload: Any) -> str:
    """Identify a stored payload's contract version WITHOUT guessing.

    Returns one of:

    - ``"wm-contract/1"`` — the current contract;
    - ``"legacy/unversioned"`` — a payload that has no version field at all
      (the old ``OutcomePrediction`` shape, belief snapshots, budget state);
    - ``"unknown/<label>"`` — a payload that NAMES a version this build does
      not read. Callers must report this as unsupported rather than parsing
      it.
    """
    if not isinstance(payload, dict):
        return f"{PAYLOAD_VERSION_UNKNOWN_PREFIX}not-an-object"
    if "contract_version" in payload:
        version = str(payload.get("contract_version") or "")
        if version in SUPPORTED_CONTRACT_VERSIONS:
            return version
        return f"{PAYLOAD_VERSION_UNKNOWN_PREFIX}{version or 'empty'}"
    return LEGACY_CONTRACT_VERSION


def load_contract_payload(payload: Any):
    """Load a current-contract payload, raising on an unreadable version.

    A legacy payload is NOT accepted here: reading it as the current
    contract would invent semantics it never had. Use
    :func:`legacy_prediction_view` for that.
    """
    version = detect_payload_version(payload)
    if version == LEGACY_CONTRACT_VERSION:
        raise UnsupportedContractVersion(LEGACY_CONTRACT_VERSION)
    if version.startswith(PAYLOAD_VERSION_UNKNOWN_PREFIX):
        raise UnsupportedContractVersion(
            version[len(PAYLOAD_VERSION_UNKNOWN_PREFIX):])
    kind = str((payload or {}).get("prediction_type", ""))
    if kind == "strategy_outcome":
        return StrategyOutcomePrediction.from_dict(payload)
    if kind == "capability_evolution":
        # Retired records are displayed verbatim; no service or typed parser.
        return copy.deepcopy(payload)
    raise ValueError(f"prediction_type {kind!r} not in {PREDICTION_KINDS}")


def legacy_prediction_view(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Read an old unversioned prediction payload through a NEW view.

    The old semantics are preserved exactly; the view only ADDS structure:

    - ``legacy_status`` / ``legacy_fields`` record that this is a legacy
      payload, so nothing downstream can mistake it for a current-contract
      prediction;
    - ``capability_evidence`` is derived as INDIRECT evidence (counts and
      references), never as a measured capability increment;
    - risk severity is left absent unless the legacy payload carried one,
      and rework cost is never re-modelled (it stays in the cost vector);
    - fields with no honest equivalent are listed in
      :data:`LEGACY_UNMAPPABLE` under ``unmappable``.

    An empty/invalid payload still returns a view with explicit gaps rather
    than raising: the reader's job is to show what is known.
    """
    payload = dict(payload or {})
    predicted = dict(payload.get("predicted") or {})
    spec = dict(payload.get("action_spec") or {})
    view: Dict[str, Any] = {
        "legacy_status": LEGACY_CONTRACT_VERSION,
        "is_current_contract": False,
        "prediction_id": payload.get("prediction_id"),
        "scope": spec.get("measurement_scope", "attempt"),
        "candidate": {
            "action_type": spec.get("action_type"),
            "strategy_id": spec.get("strategy_id"),
            "solver": spec.get("solver"),
            "task_id": spec.get("task_id", ""),
            "episode_id": spec.get("episode_id"),
        },
        "mapped_fields": {},
        "unmappable": copy.deepcopy(LEGACY_UNMAPPABLE),
        "derived": [],
        "gaps": [],
    }
    mapped = view["mapped_fields"]
    if "outcome_status" in predicted:
        mapped["candidate.expected_status"] = predicted["outcome_status"]
    if "feasible" in predicted:
        mapped["benefit.feasible"] = predicted["feasible"]
    if predicted.get("quality") is not None:
        mapped["benefit.value"] = predicted["quality"]
        mapped["benefit.kind"] = "solution_quality"
        view["gaps"].append(
            "benefit.metric/unit/baseline are NOT derivable from a legacy "
            "payload: the old quality number carried no stated metric")
    if predicted.get("failure_prob") is not None:
        mapped["risk.events"] = [{
            "event": "task_failure",
            "probability": predicted["failure_prob"],
            "severity": None,
            "basis": "legacy failure_prob",
        }]
        view["gaps"].append(
            "risk severity was never recorded by the legacy contract: left "
            "absent rather than invented")
    if isinstance(predicted.get("cost"), dict):
        mapped["cost.expected"] = copy.deepcopy(predicted["cost"])
        mapped["cost.expected_measured"] = list(
            predicted.get("cost_measured") or [])
    if predicted.get("state_changes") is not None:
        mapped["benefit.progress_shape"] = copy.deepcopy(
            predicted["state_changes"])
        view["gaps"].append(
            "the legacy state_changes detail is read as an X progress SHAPE "
            "only; per-field successor values are not carried forward")
    if payload.get("confidence") is not None:
        mapped["uncertainty"] = {
            "source": "model_self_report",
            "value": payload["confidence"],
            "calibrated": False,
        }
        view["gaps"].append(
            "the model's self-reported confidence is NOT a calibrated "
            "probability and is not carried as one")
    if payload.get("evidence_basis") is not None:
        mapped["trace.evidence_basis"] = list(payload["evidence_basis"])
    if payload.get("unsupported_fields") is not None:
        mapped["trace.unsupported_fields"] = dict(
            payload["unsupported_fields"])
    if isinstance(payload.get("call_cost"), dict):
        mapped["trace.call_cost"] = copy.deepcopy(payload["call_cost"])
    if payload.get("input_snapshot_id"):
        mapped["trace.input_snapshot_id"] = payload["input_snapshot_id"]
    if predicted.get("knowledge_changes") is not None:
        mapped["capability_evolution.expected_changes_raw"] = copy.deepcopy(
            predicted["knowledge_changes"])
        view["derived"].append(
            "legacy knowledge_changes are knowledge-CHANGE hypotheses, not a "
            "measured capability increment: they are carried as raw "
            "hypotheses for reference only")
    # Capability evidence: derived as INDIRECT evidence from whatever the
    # legacy payload (or its snapshot) recorded. Counts are never a level.
    view["capability_evidence"] = {
        "score_scheme": "no_composite_score",
        "note": ("derived from legacy references/counts as indirect "
                 "evidence; no capability level or increment is implied"),
        "sources": {
            "m": {"status": ("indirect_evidence"
                             if payload.get("evidence_basis")
                             else "no_evidence")},
            "w_or": {"status": "no_evidence"},
            "pi": {"status": "no_evidence"},
            "r": {"status": "no_evidence"},
            "t": {"status": "no_evidence"},
        },
    }
    return view


# Candidate actions and read-only historical M2 records.
LEGACY_OUTCOME_STATUSES = ("valid", "invalid_output", "provider_error",
                           "not_configured", "unsupported_action")


@dataclass
class ActionSpec:
    """A CANDIDATE action to be evaluated (not yet executed).

    Carries the action type, the strategy/solver and key configuration, the
    task/episode it belongs to, and the measurement scope the prediction
    should be compared under. Unknown implementation details (e.g. the code
    version that does not exist yet) stay unknown — the spec never
    fabricates them."""

    action_type: str
    task_id: str
    episode_id: Optional[str] = None
    strategy_id: Optional[str] = None
    solver: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    measurement_scope: str = "attempt"
    budget_hint: Optional[Dict[str, float]] = None
    #: What the METHOD is, in the caller's words: ``{"name": str,
    #: "steps": [str, ...], "why": str?, "fallback": str?}``. Supplied by
    #: the caller — never looked up in memory, because a cold start has no
    #: history and the agent must be free to propose a method the framework
    #: has never seen. The solver/params stay their own fields: a method
    #: description is about the approach, not the tooling.
    method: Dict[str, Any] = field(default_factory=dict)
    window_id: Optional[str] = None
    preconditions: List[str] = field(default_factory=list)
    expected_scope: List[str] = field(default_factory=list)
    stop_conditions: List[str] = field(default_factory=list)
    normalization_notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        from or_harness.world_model.actions import ACTION_TYPES
        if self.action_type not in ACTION_TYPES:
            raise ValueError(
                f"action_type must be one of {ACTION_TYPES}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "task_id": self.task_id,
            "episode_id": self.episode_id,
            "strategy_id": self.strategy_id,
            "solver": self.solver,
            "params": copy.deepcopy(self.params),
            "measurement_scope": self.measurement_scope,
            "budget_hint": (dict(self.budget_hint)
                            if self.budget_hint is not None else None),
            "method": copy.deepcopy(self.method),
            **({'window_id':self.window_id} if self.window_id else {}),
            **{k:list(getattr(self,k)) for k in ('preconditions','expected_scope','stop_conditions') if getattr(self,k)},
            **({'normalization_notes':list(self.normalization_notes)} if self.normalization_notes else {}),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActionSpec":
        if not isinstance(data, dict):
            raise ValueError("ActionSpec must be a JSON object")
        if not data.get("action_type"):
            raise ValueError("ActionSpec.action_type is required")
        if data.get('params') is not None and data.get('config') is not None and data['params']!=data['config']:
            raise ValueError('candidate params and config contradict each other')
        return cls(
            action_type=str(data["action_type"]),
            task_id=str(data.get("task_id", "")),
            episode_id=data.get("episode_id"),
            strategy_id=data.get("strategy_id"),
            solver=data.get("solver"),
            params=copy.deepcopy(dict(data.get("params") if data.get('params') is not None else data.get('config') or {})),
            measurement_scope=str(data.get("measurement_scope", data.get('scope',"attempt"))),
            budget_hint=(dict(data["budget_hint"])
                         if data.get("budget_hint") else None),
            method=copy.deepcopy(dict(data.get("method") or {})),
            window_id=data.get('window_id'),
            preconditions=list(data.get('preconditions') or []),
            expected_scope=list(data.get('expected_scope') or []),
            stop_conditions=list(data.get('stop_conditions') or []),
            normalization_notes=list(data.get('normalization_notes') or []),
        )


@dataclass
class OutcomePrediction:
    """Read-only structure for archived M2 predictions and their saved feedback."""

    prediction_id: str
    input_snapshot_id: str
    action_spec: ActionSpec
    status: str = "valid"
    #: What the model predicted. Every field is optional-by-design: a field
    #: the model did not (or could not) predict stays absent and is listed
    #: in ``unsupported_fields`` — an all-empty object with status=valid is
    #: rejected by validation.
    predicted: Dict[str, Any] = field(default_factory=dict)
    #: Fields explicitly not predicted / not applicable, with reasons.
    unsupported_fields: Dict[str, str] = field(default_factory=dict)
    #: Model self-reported confidence (NOT a calibrated probability).
    confidence: Optional[float] = None
    #: Evidence the model claims to rely on (entry ids, statistics refs).
    evidence_basis: List[str] = field(default_factory=list)
    #: Model identity, prompt template version, non-sensitive config
    #: summary, generation time.
    model_info: Dict[str, Any] = field(default_factory=dict)
    #: The ACTUAL cost of the model call itself (usage from the provider
    #: when available; unknown dimensions stay unmeasured, never zero).
    call_cost: Optional[CostVector] = None
    #: Which input-view keys were actually provided to the model.
    input_view_keys: List[str] = field(default_factory=list)
    #: Provider error detail when status is provider_error / invalid_output.
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    #: Binding + feedback (APPENDED after the real action; never part of
    #: the frozen prediction itself).
    bound_action_id: Optional[str] = None
    binding_mismatch: Optional[Dict[str, Any]] = None
    feedback: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "input_snapshot_id": self.input_snapshot_id,
            "action_spec": self.action_spec.to_dict(),
            "status": self.status,
            "predicted": copy.deepcopy(self.predicted),
            "unsupported_fields": dict(self.unsupported_fields),
            "confidence": self.confidence,
            "evidence_basis": list(self.evidence_basis),
            "model_info": copy.deepcopy(self.model_info),
            "call_cost": (self.call_cost.to_dict()
                          if self.call_cost is not None else None),
            "call_cost_measured": (sorted(self.call_cost.measured)
                                    if self.call_cost is not None
                                    and self.call_cost.measured is not None
                                    else None),
            "input_view_keys": list(self.input_view_keys),
            "error": self.error,
            "created_at": self.created_at,
            "bound_action_id": self.bound_action_id,
            "binding_mismatch": self.binding_mismatch,
            "feedback": copy.deepcopy(self.feedback),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OutcomePrediction":
        if not isinstance(data, dict) or not data.get("prediction_id"):
            raise ValueError("OutcomePrediction.prediction_id is required")
        status = str(data.get("status", "valid"))
        if status not in LEGACY_OUTCOME_STATUSES:
            raise ValueError(
                f"status must be one of {LEGACY_OUTCOME_STATUSES}")
        raw_cost = data.get("call_cost")
        call_cost = (CostVector.from_dict(raw_cost)
                     if isinstance(raw_cost, dict) else None)
        raw_measured = data.get("call_cost_measured")
        if call_cost is not None and isinstance(raw_measured, list):
            call_cost.measured = {str(d) for d in raw_measured
                                  if d in COST_DIMENSIONS}
        confidence = data.get("confidence")
        return cls(
            prediction_id=str(data["prediction_id"]),
            input_snapshot_id=str(data.get("input_snapshot_id", "")),
            action_spec=ActionSpec.from_dict(
                data.get("action_spec") or {}),
            status=status,
            predicted=copy.deepcopy(dict(data.get("predicted") or {})),
            unsupported_fields=dict(data.get("unsupported_fields") or {}),
            confidence=(float(confidence)
                        if confidence is not None else None),
            evidence_basis=[str(e) for e in (data.get("evidence_basis") or [])],
            model_info=copy.deepcopy(dict(data.get("model_info") or {})),
            call_cost=call_cost,
            input_view_keys=[str(k) for k in
                             (data.get("input_view_keys") or [])],
            error=data.get("error"),
            created_at=float(data.get("created_at", time.time())),
            bound_action_id=data.get("bound_action_id"),
            binding_mismatch=data.get("binding_mismatch"),
            feedback=copy.deepcopy(dict(data.get("feedback"))
                                   if data.get("feedback") else None),
        )


def strategy_outcome_json_schema(benefit_convention=None, *, scope=None):
    """Joint schema-mode payload; the parser still owns signal semantics.

    Enforces:
    - binary H+ decision (0 or 1);
    - PS G constraints (G6/G7) for normalized probability/quality benefit
      conventions (e.g. wm-g-faithful/2): required non-null benefit object,
      required finite numeric benefit.value in [0,1], required non-null
      benefit.baseline object with required valid baseline.kind (including
      'unknown') and optional baseline.value;
    - R event-list completeness for normalized strategy-outcome conventions:
      required non-null risk object with required non-null events array
      carrying at least the 3 core scoring events (probability stays optional/
      nullable so timeout can legally omit probability when host_wall_clock
      is absent).
    Duplicate R events, cross-field semantics, interval ordering and H+
    hypothesis consistency remain in parse_strategy_outcome_payload and
    validate_strategy_outcome. No all-fields-required OpenAI subset is imposed.
    """
    from dataclasses import fields

    def obj(properties, required=(), nullable=True):
        return {"type": ["object", "null"] if nullable else "object",
                "properties": properties, "required": list(required),
                "additionalProperties": False}

    def record(cls, properties, required=()):
        # A contract addition must update its wire descriptor explicitly;
        # never silently lose a newly supported field in constrained decoding.
        if set(properties) != {f.name for f in fields(cls)}:
            raise ValueError("JSON schema fields diverged from " + cls.__name__)
        return obj(properties, required)

    text = {"type": "string"}
    optional_text = {"type": ["string", "null"]}
    number = {"type": ["number", "null"]}
    probability = {**number, "minimum": 0, "maximum": 1}
    texts = {"type": ["array", "string", "null"], "items": text}
    reasons = {"type": ["object", "null"], "additionalProperties": text}
    interval = {"type": ["array", "null"], "items": {"type": "number"},
                "minItems": 2, "maxItems": 2}
    evidence = record(EvidenceRef, {"ref_type": {"type": "string", "minLength": 1},
        "ref_id": {"type": "string", "minLength": 1}, "note": optional_text}, ("ref_type", "ref_id"))
    baseline = record(BaselineStatement, {
        "kind": {"type": "string", "enum": list(BASELINE_KINDS)}, "value": number,
        "ref": evidence, "note": optional_text, "metric": optional_text, "unit": optional_text})
    benefit_baseline = copy.deepcopy(baseline)
    benefit = record(BenefitEstimate, {
        "kind": {"type": "string", "enum": list(BENEFIT_KINDS)},
        "metric": {"type": "string", "minLength": 1}, "unit": text,
        "value": number, "interval": interval,
        "interval_kind": {"type": ["string", "null"], "enum": [*INTERVAL_KINDS, None]},
        "interval_coverage": {**number, "exclusiveMinimum": 0, "exclusiveMaximum": 1},
        "baseline": benefit_baseline, "feasible": {"type": ["boolean", "null"]},
        "progress_shape": {"type": ["object", "null"], "additionalProperties": True},
        "notes": texts, "observation_rule_version": optional_text}, ("metric",))
    convention = benefit_convention or {}
    for key in ("kind", "metric"):
        if convention.get(key):
            benefit["properties"][key] = {"type": "string", "const": convention[key]}
            if key not in benefit["required"]:
                benefit["required"].append(key)
    if convention.get("metric") == FAITHFUL_G_METRIC:
        benefit["properties"]["unit"] = {"type": "string", "const": convention["unit"]}
        benefit["required"].append("unit")
    elif convention.get("unit"):
        # The parser permits an unstated unit for non-faithful legacy metrics.
        benefit["properties"]["unit"] = {"type": ["string", "null"],
            "enum": [convention["unit"], "", None]}
    tighten_g = (convention.get("kind") in ("effective_completion", "solution_quality")
                 or convention.get("metric") == FAITHFUL_G_METRIC)
    if tighten_g:
        # PS schema tightening (extracted from G6/G7): benefit, benefit.value
        # in [0,1], and benefit.baseline with valid kind are required;
        # baseline.value stays optional and 'unknown' remains a valid kind.
        benefit["type"] = "object"
        benefit["properties"]["value"] = {"type": "number", "minimum": 0, "maximum": 1}
        benefit_baseline["type"] = "object"
        if "kind" not in benefit_baseline["required"]:
            benefit_baseline["required"].append("kind")
        for req_key in ("value", "baseline"):
            if req_key not in benefit["required"]:
                benefit["required"].append(req_key)
    actual_scope = scope or convention.get("scope")
    benefit["properties"]["scope"] = ({"type": "string", "const": actual_scope}
        if actual_scope in PREDICTION_SCOPES else {"type": "string", "enum": list(PREDICTION_SCOPES)})
    if convention.get("observation_rule_version"):
        benefit["properties"]["observation_rule_version"] = {"type": ["string", "null"],
            "enum": [convention["observation_rule_version"], None]}
    event = record(RiskEvent, {"event": {"type": "string", "minLength": 1},
        "probability": probability, "severity": number, "severity_unit": text,
        "basis": optional_text, "notes": texts}, ("event",))
    event["type"] = "object"
    risk = record(RiskStatement, {"events": {"type": ["array", "null"], "items": event,
        "maxItems": MAX_RISK_EVENTS}, "notes": texts})
    degradation_risk = copy.deepcopy(risk)
    if tighten_g:
        # Require top-level risk object and events list covering the core
        # scoring events; individual event probability stays nullable/optional
        # so timeout can legally omit probability when host_wall_clock is absent.
        risk["type"] = "object"
        risk["properties"]["events"]["type"] = "array"
        risk["properties"]["events"]["minItems"] = len(R_EVENTS)
        if "events" not in risk["required"]:
            risk["required"].append("events")
    uncertainty = record(UncertaintyStatement, {
        "source": {"type": "string", "enum": list(UNCERTAINTY_SOURCES)},
        "execution_randomness": probability, "knowledge_gap": probability,
        "basis": texts, "missing": reasons, "notes": texts})
    change = record(ExpectedChange, {"metric": {"type": "string", "minLength": 1},
        "direction": {"type": "string", "enum": list(CHANGE_DIRECTIONS)},
        "value": number, "interval": interval, "unit": text, "baseline": baseline,
        "beneficial_direction": {"type": "string", "enum": list(BENEFICIAL_DIRECTIONS)},
        "value_kind": {"type": "string", "enum": list(CHANGE_VALUE_KINDS)}, "notes": texts}, ("metric",))
    condition = record(VerificationCondition, {
        "condition": {"type": "string", "minLength": 1}, "evaluable": {"type": "boolean"},
        "check_basis": optional_text, "prediction_made": {"type": "boolean"},
        "fact_bound": {"type": "boolean"}, "effect_verified": {"type": "boolean"}, "notes": texts}, ("condition",))
    change["type"] = condition["type"] = "object"
    gain = record(CapabilityGain, {
        "assessment": {"type": "string", "enum": ["", *CAPABILITY_GAIN_ASSESSMENTS]},
        "decision": {"type": "number", "enum": [0, 1]},
        "claim": text, "applies_to": texts, "expected_changes": {"type": ["array", "null"], "items": change},
        "evidence_required": texts, "verification_conditions": {"type": ["array", "null"], "items": condition},
        "degradation_risk": degradation_risk, "uncertainty": texts, "basis": texts, "notes": texts}, ("decision",))
    gain["type"] = "object"
    # CapabilityGain.to_dict exposes this computed annotation too. It grants
    # no authority: the original parser recomputes the actual claimed state.
    gain["properties"]["claimed"] = {"type": "boolean"}
    properties = {"benefit": benefit, "cost": obj({dim: (
        {"type": ["number", "null"], "minimum": 0} if dim == "output_tokens" else
        {"type": "number", "minimum": 0}) for dim in PREDICTED_COST_DIMENSIONS}),
        "cost_basis": obj({dim: {"type": "string", "minLength": 1} for dim in PREDICTED_COST_DIMENSIONS}),
        "risk": risk, "uncertainty": uncertainty, "capability_gain": gain,
        "evidence_basis": {"type": ["array", "null"], "items": text, "maxItems": MAX_EVIDENCE_BASIS},
        "unsupported_fields": reasons}
    if set(properties) != set(STRATEGY_OUTCOME_PAYLOAD_FIELDS):
        raise ValueError("JSON schema fields diverged from prediction payload vocabulary")
    item_required = ["capability_gain"]
    if tighten_g:
        item_required.extend(["benefit", "risk"])
    return obj(properties, tuple(item_required), nullable=False)
