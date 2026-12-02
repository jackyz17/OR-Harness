"""Budget ledger: the B of the state, over ALL action costs (M1).

The consumption view deliberately covers MORE than the recorded
attempt-scope executions (``task_cost_summary`` keeps its legacy semantics
untouched):

1. recorded attempt-scope executions of the task;
2. staged-but-unrecorded executions (``bank.pending``) — a finished
   execution that has not been ``record``-ed yet has already spent real
   budget, and the view must not miss it. Deduplication is by
   ``execution_id``: once recorded, the same id moves from the staged set
   to the recorded set and is still counted exactly once;
3. non-execution actions (select / retrieve / verify / induce …) via their
   own ActionRecord costs;
4. macro actions with ``rollup="reference"`` contribute NOTHING here (their
   cost references child costs already counted); a macro's OWN additional
   spend is carried in its cost with ``rollup="own"``.

Status determination is honest about unknowns: with a declared budget,
``exceeded`` requires a MEASURED dimension over the limit; when every
measured dimension is within limits but some dimension is unknown, the
status is ``unconfirmed`` — "not yet known to exceed" is NOT "within
budget". Without a declared budget the consumption is still aggregated and
the status is ``no_budget_declared``.

Hypothetical actions (``source="hypothetical"``) are excluded from every
real consumption view.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from or_harness.core.schema import COST_DIMENSIONS, CostVector
from or_harness.core.schema import NON_CUMULATIVE_DIMENSIONS
from or_harness.strategy.experience_bank import ExperienceBank
from or_harness.world_model.actions import ActionLog

#: Budget status values.
BUDGET_STATUSES = ("no_budget_declared", "ok", "unconfirmed", "exceeded")


class BudgetLedger:
    """Pure computation view over the Experience Bank + ActionLog."""

    def __init__(self, bank: ExperienceBank, actions: ActionLog):
        self.bank = bank
        self.actions = actions
        self.store = actions.store  # same store; used for prediction rows

    # -- consumption ----------------------------------------------------------

    def consumption(self, task_id: str,
                    episode_id: Optional[str] = None) -> Dict[str, Any]:
        """Deduplicated real consumption for one task (optionally one
        episode of it).

        Aggregation rules mirror ``task_cost_summary``: cumulative
        dimensions sum over measured attempts; retries sum the framework's
        per-attempt increments within one task/episode (0/1/1 totals 2,
        including failures and method/solver changes). This is distinct
        from a prediction's future-additional-attempt actuals of 2/1/0.
        Per-attempt latencies are reported as facts and never
        summed or maxed into an end-to-end figure. Staged executions count
        the same way, deduplicated by execution_id against recorded ones.
        Non-execution actions add their own measured costs (rollup="own"
        only)."""
        recorded = [r for r in self.bank.query(task_id=task_id)
                    if r.source == "executed"
                    and r.measurement_scope == "attempt"]
        # ONE read of this task's actions, reused for every execution's
        # episode attribution AND for the action-cost rollup below. Reading
        # the WHOLE action log per execution (the old
        # ``_episode_of_execution`` loop) made the work grow with TOTAL
        # action history even though the budget is one task: the fix is to
        # read the task's own actions once and index them by linked
        # execution. ``query(task_id=...)`` is the existing indexed path —
        # no new index system is introduced.
        task_actions = [a for a in self.actions.query(task_id=task_id)
                        if a.source != "hypothetical"]
        episode_of: Dict[str, Optional[str]] = {}
        for act in task_actions:
            # Match the EXACT rule the per-execution helper used: only an
            # ``execute_strategy`` action attributes an execution to an
            # episode. Other action types may also carry a
            # ``linked_execution_id`` (e.g. an ``own``-rollup cost action),
            # and they must not change attribution.
            if act.linked_execution_id is not None \
                    and act.action_type == "execute_strategy":
                episode_of[str(act.linked_execution_id)] = act.episode_id
        if episode_id is not None:
            # Episode scoping: an execution belongs to an episode via its
            # execute_strategy action. Executions with NO action linkage
            # (recorded directly, or pre-M1 records) belong to NO episode:
            # deterministically charging them to every new episode would
            # make a fresh episode start "exceeded". They are reported
            # SEPARATELY (unattributed) instead of being folded in.
            recorded = [r for r in recorded
                        if episode_of.get(r.execution_id) == episode_id]
        recorded_ids = {r.execution_id for r in recorded}
        staged = [p for p in self.bank.pending(task_id=task_id)
                  if p.execution_id not in recorded_ids]
        if episode_id is not None:
            staged = [p for p in staged
                      if episode_of.get(p.execution_id) == episode_id]
        # Unattributed executions: same task, no episode linkage. Reported
        # as their own line so the caller sees the real history without it
        # being charged to this episode.
        if episode_id is not None:
            unattributed = [r for r in self.bank.query(task_id=task_id)
                            if r.source == "executed"
                            and r.measurement_scope == "attempt"
                            and episode_of.get(r.execution_id) is None]
        else:
            unattributed = []

        total: Dict[str, float] = {d: 0.0 for d in COST_DIMENSIONS}
        n_measured: Dict[str, int] = {d: 0 for d in COST_DIMENSIONS}
        per_attempt: List[Dict[str, Any]] = []
        from or_harness.core.schema import accumulate_measured_costs
        for rec in recorded + staged:
            measured = rec.cost.measured_dims()
            accumulate_measured_costs([rec.cost], total, n_measured)
            per_attempt.append({
                "execution_id": rec.execution_id,
                "strategy_id": rec.strategy_id,
                "staged": rec.execution_id not in recorded_ids,
                "cost": rec.cost.to_dict(),
                "cost_measured": sorted(measured),
            })

        # Non-execution actions: their own costs. Hypothetical actions are
        # excluded everywhere. Cost attribution follows ROLLUP, not action
        # type: rollup="reference" means the cost lives on the child
        # (execution or child action) and is counted there — never here,
        # whatever the action type; rollup="own" (including an
        # execute_strategy's own additional spend beyond its child
        # execution) is counted here. A cost of None means UNKNOWN, not
        # zero: the action still participates in the completeness judgment.
        action_costs: List[Dict[str, Any]] = []
        actions = task_actions
        if episode_id is not None:
            actions = [a for a in actions if a.episode_id == episode_id]
        partial_dimensions = set()
        for act in actions:
            if act.rollup == "reference":
                continue  # reference costs are counted on the child
            if act.cost is None:
                # Unknown cost: no dimensions to add, but the action exists
                # and its cost is unmeasured — it must make the verdict
                # unconfirmed, never silently "ok".
                action_costs.append({
                    "action_id": act.action_id,
                    "action_type": act.action_type,
                    "cost": None,
                    "cost_measured": [],
                })
                continue
            measured = act.cost.measured_dims()
            accumulate_measured_costs([act.cost], total, n_measured)
            partial = measured.intersection((act.outcome or {}).get("planning_missing_cost_dims") or [])
            # Keep the measured spend as a lower bound, but one unmetered
            # provider call makes the aggregate incomplete for that dimension.
            for dim in partial:
                n_measured[dim] -= 1
            partial_dimensions.update(partial)
            action_costs.append({
                "action_id": act.action_id,
                "action_type": act.action_type,
                "cost": act.cost.to_dict(),
                "cost_measured": sorted(measured - partial),
                **({"partial_lower_bound_dimensions": sorted(partial)} if partial else {}),
            })

        # World-model call costs with NO parent action: the prediction
        # records carry their own real spend (the model call's tokens and
        # latency). Predictions whose cost was charged to a parent action
        # are marked (model_info.charged_to_parent_action) and excluded
        # here — they are already counted on that action above. This way an
        # unparented prediction call never silently vanishes from the
        # budget view, and a parented one is never double-counted.
        #
        # BOTH prediction generations are read: the legacy
        # world_model_predictions rows AND the wm-so/1 contract_predictions
        # rows. An independent strategy-outcome call (no parent action) is
        # real spend of this episode exactly like a legacy one; before M4
        # the new protocol's calls were invisible to the ledger, so a
        # budget was reported "ok" while the tokens were being spent.
        prediction_costs: List[Dict[str, Any]] = []
        unattributed_prediction_costs: List[Dict[str, Any]] = []
        try:
            pred_rows = self.store.conn.execute(
                "SELECT payload FROM world_model_predictions "
                "WHERE task_id=?", (task_id,)).fetchall()
        except Exception:
            pred_rows = []
        try:
            contract_rows = self.store.conn.execute(
                "SELECT payload FROM contract_predictions "
                "WHERE task_id=?", (task_id,)).fetchall()
        except Exception:
            contract_rows = []
        # Retired capability-prediction calls still count as historical spend.
        # Read their own table without restoring the former prediction service.
        try:
            capability_rows = self.store.conn.execute(
                "SELECT episode_id, payload FROM capability_predictions "
                "WHERE task_id=?", (task_id,)).fetchall()
        except Exception:
            capability_rows = []
        for row in pred_rows:
            from or_harness.world_model.contracts import \
                OutcomePrediction
            try:
                pred = OutcomePrediction.from_dict(
                    self.store.loads(row["payload"]))
            except Exception:
                continue
            self._add_prediction_cost(
                pred.prediction_id, pred.call_cost,
                getattr(pred.action_spec, "episode_id", None),
                (pred.model_info or {}).get("charged_to_parent_action"),
                episode_id, total, n_measured, prediction_costs,
                unattributed_prediction_costs)
        for row in contract_rows:
            from or_harness.world_model.contracts import (
                StrategyOutcomePrediction,
            )
            try:
                pred = StrategyOutcomePrediction.from_dict(
                    self.store.loads(row["payload"]))
            except Exception:
                continue
            owner = (pred.trace.model_info or {}).get("call_cost_owner_prediction_id")
            if owner and owner != pred.prediction_id:
                continue  # a joint sibling has no separate real-call receipt
            self._add_prediction_cost(
                pred.prediction_id, pred.trace.call_cost,
                pred.candidate.episode_id,
                (pred.trace.model_info or {}).get(
                    "charged_to_parent_action"),
                episode_id, total, n_measured, prediction_costs,
                unattributed_prediction_costs)
        # Historical calls remain real spend after their service is retired.
        # Read only the raw call-cost fields, without reviving the old parser.
        for row in capability_rows:
            try:
                payload = self.store.loads(row["payload"])
                trace = payload.get("trace") or {}
                cost = CostVector.from_dict(trace.get("call_cost") or {})
                measured = trace.get("call_cost_measured")
                if isinstance(measured, list):
                    cost.measured = {str(dim) for dim in measured if dim in COST_DIMENSIONS}
                prediction_id = str(payload["prediction_id"])
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            self._add_prediction_cost(
                prediction_id, cost, row["episode_id"],
                (trace.get("model_info") or {}).get("charged_to_parent_action"),
                episode_id, total, n_measured, prediction_costs,
                unattributed_prediction_costs)

        # A dimension is unknown when at least one contributing item
        # (execution, action, or unparented prediction call, measured or
        # not) exists and any of them did not measure it. latency_s is
        # never summed but IS a declared budget dimension, so its
        # measurement state still matters for honesty.
        n_items = (len(recorded) + len(staged) + len(action_costs)
                   + len(prediction_costs))
        unknown_dims = [d for d in COST_DIMENSIONS
                        if n_items > 0 and n_measured[d] < n_items]
        # LOCATED reasons: which ITEM left each unknown dimension unmeasured,
        # so a caller can act on the real gap (a host receipt to supply, an
        # action whose cost is genuinely not applicable) instead of guessing.
        # This only NAMES the missing items — the verdict is unchanged.
        unknown_dim_reasons = self._unknown_dim_reasons(
            per_attempt, action_costs, prediction_costs, unknown_dims,
            n_measured, n_items)
        unattributed_summary = None
        if unattributed:
            unattributed_summary = {
                "n": len(unattributed),
                "execution_ids": [r.execution_id for r in unattributed],
                "note": ("executions of this task with no episode linkage "
                         "(pre-M1 or directly recorded): reported for "
                         "visibility, NOT charged to this episode"),
            }
        # TOKEN口径: an episode-level ``llm_tokens`` total is only a
        # meaningful number when every contributing record used the SAME
        # token口径. A legacy completion-only figure and a full-口径 total
        # are different units; summing them is a silent unit error. The
        # ledger never SPLITS an episode total into per-attempt measured
        # values (that would fabricate attempt-level truth); it reports the
        # mixed-basis fact instead so a reader is warned.
        try:
            from or_harness.world_model.usage import token_basis_of
            bases = sorted({b for b in (token_basis_of(r)
                                        for r in recorded + staged) if b})
        except Exception:  # noqa: BLE001 - the tally must never break
            bases = []
        return {
            "task_id": task_id,
            "episode_id": episode_id,
            "n_attempts": len(recorded) + len(staged),
            "n_recorded": len(recorded),
            "n_staged": len(staged),
            "attempts": per_attempt,
            "action_costs": action_costs,
            "prediction_call_costs": prediction_costs,
            "unattributed_prediction_costs":
                unattributed_prediction_costs or None,
            "unattributed": unattributed_summary,
            "total_cost": {d: (round(total[d], 4) if n_measured[d] > 0 or d in partial_dimensions
                               else None)
                           for d in COST_DIMENSIONS
                           if d not in NON_CUMULATIVE_DIMENSIONS},
            "n_measured": n_measured,
            "unknown_dims": unknown_dims,
            "partial_lower_bound_dimensions": sorted(partial_dimensions),
            "unknown_dim_reasons": unknown_dim_reasons,
            "token_basis": bases or None,
            "token_basis_mixed": len(bases) > 1,
            "token_basis_note": (
                "the token figures in this total were recorded under "
                f"different口径 {bases}: they are NOT the same unit and were "
                "summed only for visibility. Compare or calibrate them "
                "within one basis" if len(bases) > 1 else None),
            "aggregation_note": (
                "cumulative dimensions summed over measured recorded AND "
                "staged executions (deduplicated by execution_id) plus "
                "own-cost actions; macro reference costs are not "
                "re-counted; latency never summed (a declared latency "
                "budget is judged per-attempt, see view); unknown "
                "dimensions reported as null, never zero"),
        }

    def _add_prediction_cost(self, prediction_id: str,
                             call_cost: Optional[CostVector],
                             episode_of_prediction: Optional[str],
                             charged_to_parent: Optional[str],
                             episode_id: Optional[str],
                             total: Dict[str, float],
                             n_measured: Dict[str, int],
                             prediction_costs: List[Dict[str, Any]],
                             unattributed: List[Dict[str, Any]]) -> None:
        """Fold ONE prediction call's own cost into the consumption view.

        Shared by both prediction generations (legacy OutcomePrediction and
        wm-so/1 StrategyOutcomePrediction) so the attribution rule is ONE
        rule: a call charged to a parent action is skipped (counted there),
        a call of an unknown episode is reported unattributed (never a
        wildcard), and a call of THIS episode adds its measured dimensions.
        """
        from or_harness.core.schema import accumulate_measured_costs
        if charged_to_parent:
            return  # already counted on the parent action
        if episode_id is not None:
            # STRICT episode matching: a prediction whose episode is
            # unknown (None) is NOT a wildcard — charging it to every
            # episode would leak one call's cost into budgets it never
            # consulted. Unattributable prediction costs are reported
            # separately, never folded into this episode.
            if episode_of_prediction is None:
                unattributed.append({
                    "prediction_id": prediction_id,
                    "cost": (call_cost.to_dict() if call_cost is not None
                             else None),
                    "cost_measured": (sorted(call_cost.measured_dims())
                                      if call_cost is not None else []),
                })
                return
            if episode_of_prediction != episode_id:
                return
        if call_cost is None:
            # A call this episode really made but whose usage the provider
            # never reported. It is NOT free and it is NOT invisible: the
            # entry keeps the call in the view with an UNKNOWN cost so the
            # dimension stays unknown (and the budget verdict stays
            # ``unconfirmed``) instead of a call silently vanishing and the
            # total reading as complete.
            prediction_costs.append({
                "prediction_id": prediction_id,
                "cost": None,
                "cost_measured": [],
                "note": ("the provider reported no usage for this call: its "
                         "cost is UNKNOWN, never zero"),
            })
            return
        measured = call_cost.measured_dims()
        accumulate_measured_costs([call_cost], total, n_measured)
        prediction_costs.append({
            "prediction_id": prediction_id,
            "cost": call_cost.to_dict(),
            "cost_measured": sorted(measured),
        })

    def _episode_of_execution(self, execution_id: str) -> Optional[str]:
        """The episode a recorded/staged execution belongs to (via its
        execute_strategy action), or None when no action recorded it.

        Kept as a SINGLE-execution helper for callers that hold one id and
        no task scope. ``consumption`` no longer calls it per execution: it
        reads the task's actions ONCE and indexes them by linked execution
        (see the ``episode_of`` map there), so the budget no longer rescans
        the whole action log per execution. This helper still reads the task
        ``None`` (all tasks) only when a caller has no task to scope by —
        the budget path always has one.
        """
        for act in self.actions.query():
            if (act.action_type == "execute_strategy"
                    and act.linked_execution_id == execution_id):
                return act.episode_id
        return None

    def _unknown_dim_reasons(
            self, per_attempt: List[Dict[str, Any]],
            action_costs: List[Dict[str, Any]],
            prediction_costs: List[Dict[str, Any]],
            unknown_dims: List[str],
            n_measured: Dict[str, int], n_items: int
            ) -> Dict[str, List[Dict[str, Any]]]:
        """Locate WHICH items left each unknown dimension unmeasured.

        Purely diagnostic: it names the missing item (its kind and id) so a
        caller can act on the REAL gap — supply a host receipt, or confirm a
        dimension genuinely does not apply. It changes no verdict and
        fabricates nothing; the ``unknown_dims`` judgment above is
        authoritative.
        """
        if not unknown_dims or n_items <= 0:
            return {}
        items: List[Dict[str, Any]] = []
        for row in per_attempt:
            items.append({
                "kind": "staged_execution" if row.get("staged")
                        else "recorded_execution",
                "id": row.get("execution_id"),
                "measured": set(row.get("cost_measured") or []),
                "source": ("pending_executions" if row.get("staged")
                           else "executions"),
            })
        for row in action_costs:
            items.append({
                "kind": "action",
                "id": row.get("action_id"),
                "action_type": row.get("action_type"),
                "measured": set(row.get("cost_measured") or []),
                "cost_unknown": row.get("cost") is None,
                "source": "action_records",
            })
        for row in prediction_costs:
            items.append({
                "kind": "prediction_call",
                "id": row.get("prediction_id"),
                "measured": set(row.get("cost_measured") or []),
                "cost_unknown": row.get("cost") is None,
                "source": "prediction rows",
            })
        out: Dict[str, List[Dict[str, Any]]] = {}
        for dim in unknown_dims:
            missing = []
            for item in items:
                if dim in item["measured"]:
                    continue
                entry = {
                    "kind": item["kind"],
                    "id": item.get("id"),
                    "source": item.get("source"),
                    "reason": ("no measured value for this dimension "
                               "(unknown, never zero)"),
                }
                if item.get("action_type"):
                    entry["action_type"] = item["action_type"]
                if item.get("cost_unknown"):
                    entry["note"] = ("the item carries no cost at all: its "
                                     "spend on this dimension is UNKNOWN")
                missing.append(entry)
            if missing:
                out[dim] = missing
        return out

    # -- status ----------------------------------------------------------------

    def view(self, task_id: str, episode_id: Optional[str] = None,
             budget: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Budget view: declaration + consumption + honest status.

        ``budget`` (optional, per CostVector dimension) may come from the
        caller or from a previously declared episode budget.

        Beyond the single ``status``, the view reports WHAT was exceeded and
        on which SCOPE (``exceeded_dims`` with ``scope`` ∈ ``episode`` /
        ``per_attempt``), so a caller deciding whether to STOP THE EPISODE
        can tell an episode-level overrun from a single slow attempt:

        - ``episode_exhausted`` — at least one EPISODE-scoped cumulative
          dimension (llm_tokens / tool_calls / solver_runtime_s / retries)
          is over its limit. This is what stops the whole task.
        - ``attempt_limited`` — only a PER-ATTEMPT dimension (latency_s) is
          over its limit. A single slow attempt is a failure to keep, not a
          reason to forbid every future attempt.

        A single ``exceeded`` status is therefore NOT enough to stop a task:
        an attempt-level overrun must not permanently block retries.
        """
        consumption = self.consumption(task_id, episode_id)
        if budget is None:
            budget = {}
        budget = {d: float(v) for d, v in budget.items()
                  if d in COST_DIMENSIONS}
        exceeded_dims: List[Dict[str, Any]] = []
        if not budget:
            status = "no_budget_declared"
        else:
            # Honesty is scoped to DECLARED dimensions: an undeclared
            # dimension is not part of this budget's promise. A declared
            # dimension that no contributing item measured (or that some
            # measured and others did not) makes the verdict unconfirmed.
            declared_unknown = [d for d in budget
                                if d in consumption["unknown_dims"]]
            # EPISODE-scoped cumulative dimensions: a measured total over
            # the declared limit.
            for d in COST_DIMENSIONS:
                if d not in budget or d == "latency_s":
                    continue
                if (consumption["n_measured"].get(d, 0) > 0 or d in consumption.get("partial_lower_bound_dimensions", [])) \
                        and consumption["total_cost"].get(d) is not None \
                        and consumption["total_cost"][d] > budget[d]:
                    exceeded_dims.append({
                        "dimension": d, "scope": "episode",
                        "limit": budget[d],
                        "observed": consumption["total_cost"][d]})
            # latency_s is never summed (attempts may overlap), so a
            # declared latency budget is judged PER ATTEMPT: any single
            # measured attempt latency over the limit is exceeded, and the
            # offending attempt is named.
            if "latency_s" in budget:
                limit = budget["latency_s"]
                for attempt in consumption["attempts"]:
                    latency = (attempt.get("cost") or {}).get("latency_s")
                    if latency is not None and latency > limit:
                        exceeded_dims.append({
                            "dimension": "latency_s", "scope": "per_attempt",
                            "limit": limit, "observed": latency,
                            "execution_id": attempt.get("execution_id")})
            if exceeded_dims:
                status = "exceeded"
            elif declared_unknown:
                # Known spend within limits but a declared dimension is
                # unknown: NOT confirmed within budget.
                status = "unconfirmed"
            else:
                status = "ok"
        episode_exhausted = any(d["scope"] == "episode"
                                for d in exceeded_dims)
        attempt_limited = (bool(exceeded_dims) and not episode_exhausted)
        return {
            "task_id": task_id,
            "episode_id": episode_id,
            "budget": budget or None,
            "status": status,
            "exceeded_dims": exceeded_dims,
            # The STOP decision reads these, never the bare status: only an
            # EPISODE-scoped overrun halts the task; an attempt-level overrun
            # is a failure to keep and retry around.
            "episode_exhausted": episode_exhausted,
            "attempt_limited": attempt_limited,
            "consumption": consumption,
            "status_note": {
                "no_budget_declared": "no budget declared: consumption is "
                                      "aggregated but not judged",
                "ok": "every dimension measured and within the declared "
                      "budget",
                "unconfirmed": "known spend is within the declared budget "
                               "but some cost dimensions are unknown — "
                               "actual remaining budget is NOT confirmed",
                "exceeded": "a measured dimension exceeds the declared "
                            "budget (see exceeded_dims for the dimension "
                            "and scope: only an episode-scoped overrun stops "
                            "the task)",
            }[status],
        }
