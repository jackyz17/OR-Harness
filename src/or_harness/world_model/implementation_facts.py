"""Small projections of existing actions/receipts; no independent event store.

Host reports are explicit observations, never inferred from commands, exception
words or transcripts. Formal receipts and host reports share event identities.
Coverage is a separate affirmative report: silence is not a clean implementation.
"""
from __future__ import annotations

import copy
import math


def timestamp(value):
    return (float(value) if isinstance(value, (int, float))
            and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None)


def formal_event_id(execution_id):
    return "execution:" + str(execution_id) + ":technical"


def episode_actions(harness, task_id, episode_id):
    # ActionLog's None episode filter is a wildcard. Implementation/cost
    # attribution requires an exact episode, including the episode-less one.
    return [a for a in harness.actions.query(task_id=task_id)
            if str(a.episode_id or "") == str(episode_id or "")]


def episode_execution_records(harness, actions):
    """Resolve actual execute receipts once, within the caller's episode."""
    records = {}
    for action in actions:
        eid = action.linked_execution_id
        if (action.action_type != "execute_strategy" or action.source == "hypothetical"
                or not eid or eid in records
                or (action.outcome or {}).get("phase") == "association"):
            continue
        record = harness.bank.get_pending(eid) or harness.bank.get(eid)
        if record is not None and record.source == "executed":
            records[eid] = record
    return list(records.values())


def _refs(value, name):
    if not isinstance(value, list) or not value or any(
            not isinstance(v, str) or not v.strip() or len(v) > 1000 for v in value):
        raise ValueError(name + " requires nonempty evidence references")
    return list(dict.fromkeys(value))


def normalize_report(harness, outcome, *, task_id, episode_id, ended_at):
    """Validate the optional extensions to report_action's existing outcome.

    The framework resolves the selected prediction to its implementation
    anchor. Reporting evidence does not consume a formal execution.
    """
    outcome = copy.deepcopy(outcome)
    facts = outcome.get("implementation_facts", [])
    if not isinstance(facts, list) or len(facts) > 32:
        raise ValueError("implementation_facts must be a concise list (at most 32)")

    def selection(metadata):
        reference = metadata.get("selection_action_id")
        pid = metadata.get("prediction_id")
        if reference is None and pid:
            prediction = harness.strategy_predictions.get(pid)
            decision = harness.actions.get(prediction.trace.model_info.get("decision_action_id")) if prediction else None
            if decision and (decision.outcome or {}).get("selected_prediction_id") == pid:
                reference = decision.outcome.get("implementation_selection_action_id")
                if reference is None:
                    earlier = choices(episode_actions(harness, task_id, episode_id), pid)
                    reference = earlier[0].action_id if len(earlier) == 1 else None
        action = harness.actions.get(reference) if reference else None
        if (not action or action.action_type != "select_strategy"
                or str(action.task_id) != str(task_id)
                or str(action.episode_id or "") != str(episode_id or "")
                or (action.outcome or {}).get("kind") != "plan_next_choice"
                or not (action.outcome or {}).get("selected")
                or (action.outcome or {}).get("rejected")):
            raise ValueError("implementation evidence requires a real selected choice action in this episode")
        prediction = harness.strategy_predictions.get(action.outcome.get("prediction_id"))
        decision = harness.actions.get(action.parent_action_id) if action.parent_action_id else None
        if (not prediction or not decision or (decision.params or {}).get("kind") != "plan_next"
                or decision.action_id != prediction.trace.model_info.get("decision_action_id")
                or decision.outcome.get("selected_prediction_id") != prediction.prediction_id):
            raise ValueError("selection must belong to the actual scored planning decision")
        if pid is not None and pid != prediction.prediction_id:
            raise ValueError("implementation evidence contradicts selected prediction")
        metadata["selection_action_id"] = action.action_id
        metadata["prediction_id"] = prediction.prediction_id
        return action

    for fact in facts:
        if not isinstance(fact, dict):
            raise ValueError("implementation fact must be an object")
        choice = selection(fact)
        pid = choice.outcome["prediction_id"]
        if fact.get("prediction_id", pid) != pid:
            raise ValueError("implementation fact contradicts selected prediction")
        fact.update(prediction_id=pid, task_id=str(task_id), episode_id=episode_id)
        if not isinstance(fact.get("event_id"), str) or not fact["event_id"].strip():
            raise ValueError("implementation fact requires a stable event_id")
        at = timestamp(fact.get("occurred_at"))
        if at is None or at < choice.started_at or at > ended_at:
            raise ValueError("fact must occur after selection and before report end")
        if fact.get("phase") not in ("implementation", "pre_execute", "execution", "technical_verification"):
            raise ValueError("invalid implementation fact phase")
        if fact.get("classification") not in ("implementation", "environment", "framework", "acceptance", "mathematical", "other", "unknown"):
            raise ValueError("invalid implementation fact classification")
        for key in ("confirmed", "requires_correction", "obstructed", "excluded"):
            if key in fact and type(fact[key]) is not bool:
                raise ValueError(key + " must be boolean")
        fact["evidence_refs"] = _refs(fact.get("evidence_refs"), "fact")
        if not isinstance(fact.get("observer"), str) or not fact["observer"].strip():
            raise ValueError("host fact requires observer provenance")
        fact["source"] = "host_report"
        eid = fact.get("execution_id")
        if eid:
            record = harness.bank.get_pending(eid) or harness.bank.get(eid)
            action = harness.actions.get(getattr(record, "action_id", None)) if record else None
            if not action:
                action = next((a for a in harness.actions.query(task_id=task_id, episode_id=episode_id)
                               if a.linked_execution_id == eid), None)
            if (not record or not action or
                    (action.params or {}).get("decision_choice_action_id") != choice.action_id):
                raise ValueError("formal error reference does not belong to this selection")
            terminal = (record.execution_features.get("technical_outcome") or {}).get("label") == 1
            formal_error = fact.get("formal_error", terminal)
            if type(formal_error) is not bool:
                raise ValueError("formal_error must be boolean")
            fact["formal_error"] = formal_error
            if formal_error:
                fact["event_id"] = formal_event_id(eid)
            elif fact["event_id"].startswith("execution:"):
                raise ValueError("reserved formal identity cannot name a separate recovered defect")
            if not action.started_at <= at <= action.ended_at:
                at = action.ended_at
                fact["occurred_at"] = at
            fact["phase"] = "execution"
        elif fact["event_id"].startswith("execution:"):
            raise ValueError("reserved formal event identity requires execution_id")
        next_decisions = [a.started_at for a in episode_actions(harness, task_id, episode_id)
                          if a.action_type == "select_strategy" and (a.params or {}).get("kind") == "plan_next"
                          and a.started_at >= choice.started_at and a.action_id != choice.parent_action_id]
        if next_decisions and fact["occurred_at"] >= min(next_decisions):
            raise ValueError("implementation fact is outside the selected candidate window")
        repair = fact.get("correction")
        if repair is not None:
            if not isinstance(repair, dict) or not isinstance(repair.get("round_id"), str) or not repair["round_id"].strip():
                raise ValueError("started correction requires a stable round_id")
            start = timestamp(repair.get("started_at"))
            if start is None or not at <= start <= ended_at:
                raise ValueError("correction needs its actual start time after the defect")
            repair["evidence_refs"] = _refs(repair.get("evidence_refs"), "correction")
            if not isinstance(repair.get("method"), str) or not repair["method"].strip():
                raise ValueError("correction requires a concise method")
            if "retry_action_id" in repair:
                retry_id = repair["retry_action_id"]
                retry = harness.actions.get(retry_id) if isinstance(retry_id, str) else None
                receipt = (harness.bank.get_pending(retry.linked_execution_id) or
                           harness.bank.get(retry.linked_execution_id)) if retry and retry.linked_execution_id else None
                if (not retry or retry.action_type != "execute_strategy" or retry.source == "hypothetical"
                        or str(retry.task_id) != str(task_id) or str(retry.episode_id or "") != str(episode_id or "")
                        or retry.ended_at is None or retry.started_at < start or retry.started_at > ended_at
                        or (retry.outcome or {}).get("phase") == "association" or receipt is None
                        or receipt.source != "executed"):
                    raise ValueError("correction.retry_action_id must reference its actual resubmission in this episode")
        # Bound the fact itself, not just the number of events. Full versions
        # and diffs live in artifacts/host logs referenced by evidence_refs.
        import json
        if len(json.dumps(fact, ensure_ascii=False)) > 6000:
            raise ValueError("implementation fact too large; use artifact references")
    for key in ("implementation_coverage", "correction_coverage"):
        value = outcome.get(key)
        if value is None:
            continue
        if not isinstance(value, dict) or type(value.get("complete")) is not bool:
            raise ValueError(key + " requires explicit complete boolean")
        if key == "implementation_coverage":
            choice = selection(value)
            value.setdefault("from", choice.started_at)
        start, stop = timestamp(value.get("from")), timestamp(value.get("through"))
        if start is None or stop is None or not start <= stop <= ended_at:
            raise ValueError(key + " requires valid from/through boundaries before report end")
        value["evidence_refs"] = _refs(value.get("evidence_refs"), key)
        if not isinstance(value.get("observer"), str) or not value["observer"].strip():
            raise ValueError(key + " requires observer provenance")
        value["source"] = "host_report"
        if key == "implementation_coverage":
            if abs(start - choice.started_at) > 1e-6:
                raise ValueError("implementation coverage must start at the actual selection")
            for flag in ("implemented", "candidate_complete"):
                if type(value.get(flag)) is not bool:
                    raise ValueError("implementation coverage requires " + flag + " boolean")
    return outcome


def choices(actions, prediction_id=None):
    return sorted((a for a in actions if a.action_type == "select_strategy"
                   and (a.outcome or {}).get("kind") == "plan_next_choice"
                   and (a.outcome or {}).get("selected")
                   and not (a.outcome or {}).get("rejected")
                   and (prediction_id is None or a.outcome.get("prediction_id") == prediction_id)),
                  key=lambda a: (a.started_at, a.action_id))


def collect_facts(actions, records=(), *, cutoff=None):
    """Deduplicate real event identities, preserving provenance and repairs."""
    found = {}
    for action in actions:
        if action.source == "hypothetical" or (cutoff is not None and
                (action.ended_at is None or action.ended_at > cutoff)):
            continue
        for raw in (action.outcome or {}).get("implementation_facts") or []:
            fact = copy.deepcopy(raw)
            fact["source_action_ids"] = [action.action_id]
            fact["provenance"] = [{"source": "host_report", "observer": fact.get("observer"),
                                   "action_id": action.action_id}]
            _merge(found, fact)
    from or_harness.world_model.r_signal import technical_attempt_fact
    for record in records:
        action = next((a for a in actions if a.linked_execution_id == record.execution_id
                       and a.action_type == "execute_strategy"), None)
        if (not action or action.source == "hypothetical"
                or (action.outcome or {}).get("phase") == "association"
                or action.ended_at is None or (cutoff is not None and action.ended_at > cutoff)):
            continue
        formal = technical_attempt_fact(record)
        if formal["label"] != 1:
            continue
        _merge(found, {"event_id": formal_event_id(record.execution_id),
            "execution_id": record.execution_id,
            "selection_action_id": (action.params or {}).get("decision_choice_action_id"),
            "prediction_id": (action.params or {}).get("prediction_id"),
            "occurred_at": action.ended_at, "phase": "execution",
            "classification": "implementation", "confirmed": True,
            "requires_correction": True, "summary": formal["reason"],
            "source": formal["source"], "evidence_refs": [record.execution_id],
            "provenance": [{"source": formal["source"], "execution_id": record.execution_id}],
            "source_action_ids": [action.action_id]})
    return sorted(found.values(), key=lambda f: (f["occurred_at"], f["event_id"]))


def _merge(found, fact):
    key = fact["event_id"]
    fact["corrections"] = [fact.pop("correction")] if fact.get("correction") else []
    fact["selection_action_ids"] = [fact.get("selection_action_id")]
    if key not in found:
        found[key] = fact
        return
    saved = found[key]
    # Source disagreement is not resolved by trusting the latest report.
    for field in ("selection_action_id", "classification"):
        if saved.get(field) != fact.get(field):
            saved.setdefault("conflicts", []).append(field)
    for field in ("evidence_refs", "source_action_ids", "provenance", "corrections", "selection_action_ids"):
        for item in fact.get(field) or []:
            if item not in saved.setdefault(field, []):
                saved[field].append(item)
    saved["confirmed"] = saved.get("confirmed") is True or fact.get("confirmed") is True
    saved["requires_correction"] = saved.get("requires_correction") is True or fact.get("requires_correction") is True


def implementation_window(prediction, actions, records=(), *, cutoff=None):
    from or_harness.adapters.solver import canonical_solver_interface
    actions = [a for a in actions if str(a.task_id) == str(prediction.candidate.task_id)
               and str(a.episode_id or "") == str(prediction.candidate.episode_id or "")]
    selected = [a for a in choices(actions, prediction.prediction_id)
                if a.source != "hypothetical"
                and timestamp(a.started_at) is not None
                and (cutoff is None or a.started_at <= cutoff)]
    choice = selected[0] if len(selected) == 1 else None
    start = choice.started_at if choice else None
    subsequent = [a for a in actions if choice and
                  a.action_type == "select_strategy" and (a.params or {}).get("kind") == "plan_next"
                  and a.source != "hypothetical"
                  and timestamp(a.started_at) is not None
                  and (cutoff is None or a.started_at <= cutoff)
                  and a.started_at >= start and a.action_id != choice.parent_action_id]
    coverages = [(a, (a.outcome or {}).get("implementation_coverage")) for a in actions
                 if a.source != "hypothetical" and a.ended_at is not None
                 and (cutoff is None or a.ended_at <= cutoff)]
    coverages = [(a, c) for a, c in coverages if c and choice and
                 c.get("selection_action_id") == choice.action_id]
    boundaries = [(a.started_at, "next_plan_start", a.action_id) for a in subsequent]
    boundaries += [(c["through"], "implementation_complete", a.action_id) for a, c in coverages
                   if c.get("candidate_complete") and timestamp(c.get("through")) is not None
                   and c["through"] >= start and c["through"] <= a.ended_at]
    boundaries += [(a.ended_at, "finish_task", a.action_id) for a in actions
                   if start is not None and a.action_type == "finish_task"
                   and a.source != "hypothetical" and a.status in ("completed", "failed", "cancelled")
                   and timestamp(a.started_at) is not None and timestamp(a.ended_at) is not None
                   and a.started_at <= a.ended_at and a.ended_at >= start
                   and (cutoff is None or a.ended_at <= cutoff)]
    from or_harness.world_model.host_interrupts import interrupt_actions
    interrupts = [a for a in interrupt_actions(actions, prediction_id=prediction.prediction_id, cutoff=cutoff)
                  if choice and a.outcome["host_interrupt"].get("selection_action_id") == choice.action_id]
    boundaries += [(a.ended_at, "host_interrupt", a.action_id) for a in interrupts]
    # A read cutoff bounds visible facts; it does not prove that work ended.
    end = min(at for at, _, _ in boundaries) if boundaries else None
    end_sources = [{"basis": basis, "action_id": aid} for at, basis, aid in boundaries if at == end]
    # A formal receipt from a different explicitly observed interface is
    # not evidence about implementing this candidate. Keep pre-execute
    # host facts, but never use that receipt to prove a clean implementation.
    declared = canonical_solver_interface(prediction.candidate.solver)
    foreign = {r.execution_id for r in records if declared
               and canonical_solver_interface((r.solver or {}).get("name")) not in (None, declared)}
    own_actions = [a for a in actions if choice and a.action_type == "execute_strategy"
                   and a.source != "hypothetical"
                   and (a.params or {}).get("decision_choice_action_id") == choice.action_id
                   and a.started_at >= start and (end is None or a.started_at <= end)]
    foreign_own = foreign.intersection(a.linked_execution_id for a in own_actions)
    all_facts = collect_facts(actions, records, cutoff=cutoff)
    facts = [f for f in all_facts if choice and choice.action_id in f.get("selection_action_ids", [])
             and start <= f["occurred_at"] and (end is None or f["occurred_at"] <= end)
             and f.get("execution_id") not in foreign_own]
    positives = [f for f in facts if f.get("confirmed") is True and not f.get("conflicts")
                 and not f.get("excluded") and f.get("classification") == "implementation"
                 and (f.get("requires_correction") or f.get("obstructed"))]
    submitted = any(a.linked_execution_id == r.execution_id
                    and r.execution_id not in foreign_own
                    and a.ended_at is not None and (end is None or a.ended_at <= end)
                    and ((r.execution_features or {}).get("executed") is True or
                         ((r.execution_features or {}).get("artifacts") or {}).get("submitted_script"))
                    for a in own_actions for r in records)
    implemented = bool(submitted or interrupts or any(c.get("implemented") for _, c in coverages) or
        any(f.get("confirmed") is True and not f.get("excluded")
            and (f.get("requires_correction") or f.get("obstructed")) for f in facts))
    complete = bool(boundaries) and any(c.get("complete") and c.get("implemented")
                     and c["from"] <= start and c["through"] >= end for _, c in coverages)
    crossing = [a.action_id for a in own_actions if end is not None
                and a.started_at <= end and (a.ended_at is None or end < a.ended_at)]
    if any(source["basis"] == "finish_task" for source in end_sources):
        crossing += [a.action_id for a in actions if a.action_type == "execute_strategy"
                     and a.source != "hypothetical"
                     and (a.outcome or {}).get("phase") != "association"
                     and (a.params or {}).get("decision_choice_action_id") == choice.action_id
                     and timestamp(a.started_at) is not None and a.started_at > end
                     and (cutoff is None or a.started_at <= cutoff)]
        crossing += [aid for f in all_facts if not f.get("excluded")
                     and choice.action_id in f.get("selection_action_ids", []) and f["occurred_at"] > end
                     for aid in f.get("source_action_ids", [])]
    crossing = sorted(set(crossing))
    ambiguous = any(not f.get("excluded") and (f.get("conflicts") or
                    f.get("confirmed") is not True or f.get("classification") == "unknown") for f in facts)
    label = 1 if positives else 0 if complete and not ambiguous and not foreign_own and not crossing else None
    from or_harness.world_model.contracts import R_OBSERVATION_VERSION
    stopped = [a for a in interrupts if a.ended_at == end]
    timeout_label = (1 if any(a.outcome["host_interrupt"]["cause"] == "wall_clock_timeout" for a in stopped)
                     else 0 if not stopped and complete and not crossing and any(
                         c.get("candidate_complete") and c["through"] == end for _, c in coverages) else None)
    timeout = {"label": timeout_label, "scope": "selected_candidate_implementation_window",
        "observation_rule_version": R_OBSERVATION_VERSION,
        "basis": ("host confirmed applicable wall-clock budget forcibly ended the open candidate" if timeout_label == 1
                  else "candidate completed normally with complete window coverage" if timeout_label == 0
                  else "candidate timeout attribution, reason or complete normal coverage is unknown"),
        "source_action_ids": [a.action_id for a in stopped]}
    if stopped:
        timeout["host_budget_observations"] = [{k: copy.deepcopy(a.outcome["host_interrupt"].get(k))
            for k in ("wall_budget_s", "budget_scope", "elapsed_s", "remaining_task_wall_s", "host_round")} for a in stopped]
    info = getattr(getattr(prediction, "trace", None), "model_info", None) or {}
    condition = (info.get("risk_conditions") or {}).get("host_wall_clock")
    if condition:
        timeout["prediction_wall_clock_condition"] = copy.deepcopy(condition)
    return {"observation_rule_version": R_OBSERVATION_VERSION,
            "scope": "selected_candidate_implementation_window", "label": label,
            "reason": ("confirmed substantive implementation defect" if positives else
                       "complete observed implementation with no qualifying defect" if label == 0 else
                       "implementation boundary conflicts with bound activity" if crossing else
                       "implementation coverage or selection attribution is incomplete"),
            "selection_action_id": choice.action_id if choice else None,
            "prediction_id": prediction.prediction_id, "start": start, "end": end,
            "end_sources": end_sources, "cutoff": cutoff,
            "timeout": timeout, "host_interrupt_action_ids": [a.action_id for a in stopped],
            "implemented": implemented, "complete": complete and not foreign_own and not crossing, "facts": facts,
            "boundary_conflicts": crossing,
            "excluded_interface_execution_ids": sorted(foreign_own),
            "coverage_refs": [a.action_id for a, _ in coverages],
            "evidence_refs": sorted({r for f in facts for r in f.get("evidence_refs") or []})}


def corrective_rounds(actions, records, *, anchor, end, candidate_window=False):
    def before_end(value):
        return end is None or (value < end if candidate_window else value <= end)
    # The actual round start, not the report delivery time, defines this
    # window. A late sourced report can complete an earlier closed span.
    facts = collect_facts(actions, records)
    rounds, gaps = {}, []
    starts = {}
    for fact in facts:
        if fact.get("confirmed") is True and not fact.get("excluded"):
            for correction in fact.get("corrections") or []:
                starts.setdefault(correction["round_id"], set()).add(correction["started_at"])
    for fact in facts:
        if fact.get("excluded"):
            continue
        for correction in fact.get("corrections") or []:
            start = timestamp(correction.get("started_at"))
            if start is not None and anchor is not None and start >= anchor and before_end(start):
                if fact.get("confirmed") is not True:
                    gaps.append("correction has an unconfirmed defect/trigger: " + fact["event_id"])
                    continue
                rid = correction["round_id"]
                if len(starts.get(rid) or []) > 1:
                    gaps.append("conflicting start for correction round " + rid)
                    continue
                if rid in rounds and rounds[rid]["started_at"] != start:
                    gaps.append("conflicting start for correction round " + rid)
                row = rounds.setdefault(rid, {"round_id": rid, "started_at": start,
                    "event_id": fact["event_id"], "source_refs": [], "retry_action_ids": []})
                row["source_refs"] = sorted(set(row["source_refs"]) | set(fact.get("source_action_ids") or []))
                if isinstance(correction.get("retry_action_id"), str):
                    row["retry_action_ids"] = sorted(set(row["retry_action_ids"]) | {correction["retry_action_id"]})
    # A real failed attempt followed by resubmission can supplement host
    # facts. Only an explicit association proves that a reported round owns
    # that resubmission; temporal overlap alone leaves the count incomplete.
    by_id = {r.execution_id: r for r in records}
    for action in actions:
        if (action.action_type == "execute_strategy" and action.source != "hypothetical"
                and anchor is not None and action.started_at >= anchor
                and before_end(action.started_at)
                and (action.outcome or {}).get("phase") != "association"
                and (not action.linked_execution_id or action.linked_execution_id not in by_id)):
            gaps.append("formal action has no recoverable receipt: " + action.action_id)
    attempts = sorted((a for a in actions if a.action_type == "execute_strategy"
                       and a.linked_execution_id in by_id and a.source != "hypothetical"
                       and (a.outcome or {}).get("phase") != "association"
                       and by_id[a.linked_execution_id].source == "executed"
                       and before_end(a.started_at)), key=lambda a: (a.started_at, a.action_id))
    unique, seen = [], set()
    for action in attempts:
        if action.linked_execution_id not in seen:
            unique.append(action)
            seen.add(action.linked_execution_id)
    attempts = unique
    targets = {a.action_id: a.linked_execution_id for a in actions
               if a.action_type == "execute_strategy" and a.linked_execution_id in by_id
               and a.source != "hypothetical" and (a.outcome or {}).get("phase") != "association"}
    repairs = [(f, c) for f in facts if not f.get("excluded") for c in f.get("corrections") or []]
    for previous, current in zip(attempts, attempts[1:]):
        record = by_id[previous.linked_execution_id]
        acceptance_failures = [a for a in actions if a.action_type == "verify"
            and a.linked_execution_id == record.execution_id and a.source != "hypothetical"
            and a.ended_at is not None and a.ended_at <= current.started_at
            and (a.outcome or {}).get("state") == "failed"]
        failed = bool(record.failures) or (record.quality or {}).get("status") in ("error", "timeout") or bool(acceptance_failures)
        if not failed or anchor is None or current.started_at < anchor:
            continue
        if candidate_window and previous.started_at < anchor:
            # A previous candidate failing does not make the next candidate's
            # initial implementation a retry. Explicit started correction facts
            # within this window are still counted above.
            continue
        owners = [(f, c) for f, c in repairs if isinstance(c.get("retry_action_id"), str)
                  and targets.get(c["retry_action_id"]) == current.linked_execution_id]
        if owners:
            if any(f.get("confirmed") is not True or c["started_at"] > current.started_at
                   or len(starts.get(c["round_id"]) or []) > 1 for f, c in owners):
                gaps.append("unreliable correction/resubmission association: " + current.action_id)
            # A linked round that began before this forecast is not charged
            # again at its later formal resubmission.
            continue
        trigger_refs = {previous.action_id, previous.linked_execution_id,
                        formal_event_id(previous.linked_execution_id)} | {a.action_id for a in acceptance_failures}
        ambiguous = []
        explicit_refs = {}
        for fact, correction in repairs:
            start = correction["started_at"]
            in_between = previous.ended_at is not None and previous.ended_at <= start <= current.started_at
            same_trigger = (fact.get("event_id") in trigger_refs or fact.get("execution_id") == previous.linked_execution_id
                            or bool(trigger_refs.intersection(fact.get("evidence_refs") or [])))
            target = correction.get("retry_action_id")
            if (in_between or same_trigger and start <= current.started_at) and (
                    not isinstance(target, str) or target not in targets):
                rid = correction["round_id"]
                ambiguous.append(rid)
                # A sourced correction can already identify its actual
                # resubmission in evidence_refs even if the dedicated
                # retry_action_id field was omitted. Time alone is NOT
                # sufficient, and an explicit contradictory target wins.
                if (target is None and same_trigger and in_between
                        and fact.get("confirmed") is True and not fact.get("conflicts")
                        and len(starts.get(rid) or []) == 1
                        and {current.action_id, current.linked_execution_id}.intersection(
                            correction.get("evidence_refs") or [])):
                    explicit_refs[rid] = correction
        if len(explicit_refs) == 1:
            rid = next(iter(explicit_refs))
            if rid in rounds:
                row = rounds[rid]
                row["source_refs"] = sorted(set(row["source_refs"]) | {previous.action_id, current.action_id})
                row["retry_action_ids"] = sorted(set(row.get("retry_action_ids") or []) | {current.action_id})
            # A confirmed round started before the anchor remains excluded.
            continue
        if ambiguous:
            gaps.append("formal retry has no explicit round association: " + current.action_id
                        + "; possible rounds: " + ", ".join(sorted(set(ambiguous))))
            continue
        rid = "formal-retry:" + current.action_id
        rounds[rid] = {"round_id": rid, "started_at": current.started_at,
                       "source_refs": [previous.action_id, current.action_id]}
    coverage = [a for a in actions if a.source != "hypothetical" and a.ended_at is not None
                and end is not None
                and (a.outcome or {}).get("correction_coverage", {}).get("complete")
                and anchor is not None
                and a.outcome["correction_coverage"]["from"] <= anchor
                and a.outcome["correction_coverage"]["through"] >= end - 1e-6]
    return {"rounds": sorted(rounds.values(), key=lambda r: (r["started_at"], r["round_id"])),
            "complete": bool(coverage) and not gaps, "gaps": gaps,
            "coverage_refs": [a.action_id for a in coverage]}


def execution_implementation_evidence(harness, record, *, cutoff=None):
    """Read-time projection: never rewrite an archived execution record."""
    pid = (record.execution_features or {}).get("prediction_id")
    prediction = harness.strategy_predictions.get(pid) if pid else None
    if not prediction:
        return {}
    from or_harness.world_model.contracts import R_OBSERVATION_VERSION
    if (prediction.trace.model_info.get("risk_convention") or {}).get("observation_rule_version") != R_OBSERVATION_VERSION:
        return {"coverage": "legacy formal receipt only; no implementation-window negative inferred"}
    actions = episode_actions(harness, record.task_id, prediction.candidate.episode_id)
    records = episode_execution_records(harness, actions)
    value = implementation_window(prediction, actions, records, cutoff=cutoff)
    # Preserve pre-execute abandoned candidates in the later real task chain,
    # as contextual evidence only. Their errors never label this candidate.
    earlier = [a for a in choices(actions) if value.get("start") is not None
               and a.started_at < value["start"] and not a.outcome.get("adopted_by_action_id")]
    prior = []
    for choice in earlier[-2:]:
        p = harness.strategy_predictions.get(choice.outcome["prediction_id"])
        if p:
            prior.append(compact_evidence(implementation_window(p, actions, records, cutoff=cutoff), max_facts=1))
    if prior:
        value["prior_selected_implementations"] = {"role": "same-episode context only; excluded from this candidate's R label",
                                                   "windows": prior, "omitted_windows": max(0, len(earlier)-2)}
    return value


def compact_evidence(value, *, max_facts=3):
    """Bounded send-time view, with exact actions for full versions/diffs."""
    out = {k: copy.deepcopy(value[k]) for k in (
        "observation_rule_version", "scope", "label", "reason", "selection_action_id",
        "prediction_id", "start", "end", "implemented", "complete", "coverage", "coverage_refs",
        "prior_selected_implementations", "timeout", "host_interrupt_action_ids") if k in value}
    facts = value.get("facts") or []
    out["n_facts"] = len(facts)
    out["facts"] = []
    for fact in facts[:max_facts]:
        item = {k: copy.deepcopy(fact[k]) for k in (
            "event_id", "occurred_at", "phase", "classification", "confirmed",
            "requires_correction", "obstructed", "excluded", "source", "observer",
            "conflicts", "formal_error") if k in fact}
        item["summary"] = str(fact.get("summary") or "")[:240]
        item["evidence_refs"] = (fact.get("evidence_refs") or [])[:4]
        item["detail_refs"] = ["orx inspect --bank actions --action " + aid
                               for aid in (fact.get("source_action_ids") or [])[:3]]
        item["corrections"] = [{**{k: copy.deepcopy(c[k]) for k in (
            "round_id", "started_at", "result", "evidence_refs", "verification_refs", "retry_action_id") if k in c},
            "method": str(c.get("method") or "")[:240]} for c in (fact.get("corrections") or [])[:3]]
        out["facts"].append(item)
    out["omitted_facts"] = max(0, len(facts) - max_facts)
    return out
