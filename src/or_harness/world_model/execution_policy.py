"""Bounded candidate implementation permission, derived from the ActionLog.

The existing scored-decision version distinguishes archived one-execute
permissions from candidate windows. No independent attempt counter/store.
"""
import copy
import json
import os
import time

CONTRACT = "wm-u-decision/2"
LEGACY_CONTRACT = "wm-u-decision/1"
MAX_CANDIDATE_ATTEMPTS = 3


def configured_policy():
    raw = os.environ.get("OR_HARNESS_MAX_EXECUTION_RETRIES", "2").strip()
    if raw not in ("0", "1", "2"):
        raise ValueError("OR_HARNESS_MAX_EXECUTION_RETRIES must be an integer from 0 to 2")
    return {"version": CONTRACT, "max_candidate_attempts": MAX_CANDIDATE_ATTEMPTS,
            "max_execution_retries": int(raw), "max_formal_executions": int(raw) + 1}


def legacy_policy():
    return {"version": LEGACY_CONTRACT, "max_formal_executions": 1,
            "max_execution_retries": 0}


def context_policy(context, history=None):
    """Read frozen policy metadata, treating pre-policy inputs as legacy."""
    constraints = getattr(context, "execution_constraints", None) or {}
    if history is None:
        history = getattr(context, "history_retrieval", None) or {}
    policy = (constraints.get("candidate_execution_policy")
              or (history.get("config") or {}).get("execution_policy"))
    return copy.deepcopy(policy) if policy else legacy_policy()


def prediction_policy(prediction):
    policy = (prediction.trace.model_info or {}).get("execution_policy") or {}
    return copy.deepcopy(policy) if policy.get("version") == CONTRACT else legacy_policy()


def policy_key(value=None):
    if hasattr(value, "trace"):
        value = prediction_policy(value)
    return json.dumps(value or legacy_policy(), sort_keys=True, separators=(",", ":"))


def selected_attempts(harness, task_id):
    return [a for a in harness.actions.query(task_id=str(task_id))
            if a.action_type == "select_strategy" and a.source != "hypothetical"
            and (a.outcome or {}).get("kind") == "plan_next_choice"
            and (a.outcome or {}).get("prediction_id") and (a.outcome or {}).get("selected")
            and not (a.outcome or {}).get("rejected")]


def selection(harness, prediction):
    found = [a for a in selected_attempts(harness, prediction.candidate.task_id)
             if a.episode_id == prediction.candidate.episode_id
             and a.parent_action_id == prediction.trace.model_info.get("decision_action_id")
             and a.outcome.get("prediction_id") == prediction.prediction_id]
    if len(found) != 1:
        raise ValueError("candidate permission requires one unambiguous original selection")
    return found[0]


def execution_actions(harness, prediction):
    info = prediction.trace.model_info or {}
    actions = [a for a in harness.actions.query(task_id=prediction.candidate.task_id,
                episode_id=prediction.candidate.episode_id)
        if a.action_type == "execute_strategy" and a.source != "hypothetical"
        and not (a.params or {}).get("execution_not_started")
        and ((a.params or {}).get("prediction_id") == prediction.prediction_id
             or a.action_id == info.get("bound_action_id"))
        and (a.outcome or {}).get("phase") != "association"]
    return sorted(actions, key=lambda a: (a.started_at, a.action_id))


def authorize_execution(harness, prediction, *, action_id=None):
    """Read/recheck permission inside the caller's binding transaction."""
    choice = selection(harness, prediction)
    closed = harness.store.get_closeout_registry(prediction.candidate.task_id, prediction.candidate.episode_id)
    if closed and prediction.trace.created_at <= closed["closed_at"]:
        # Publication withdraws old permission, but supplies NO measured C/R
        # end timestamp. Observation still requires a real boundary event.
        raise ValueError("candidate episode has been closed; old execution permission cannot reopen it")
    from or_harness.world_model.implementation_facts import implementation_window, episode_actions
    window = implementation_window(prediction, episode_actions(harness,
        prediction.candidate.task_id, prediction.candidate.episode_id), cutoff=time.time())
    if window["end"] is not None:
        raise ValueError("candidate implementation window has ended; obtain a new plan-next selection")
    from or_harness.world_model.host_interrupts import assert_not_interrupted
    assert_not_interrupted(harness, prediction)
    previous = [a for a in execution_actions(harness, prediction) if a.action_id != action_id]
    if any(a.status == "running" or a.ended_at is None for a in previous):
        raise ValueError("a formal Execute for this candidate is still unfinished; no overlapping Retry")
    policy = prediction_policy(prediction)
    if len(previous) >= policy["max_formal_executions"]:
        raise ValueError("candidate formal Execute limit exhausted; obtain a new plan-next selection")
    for action in previous:
        binding = (prediction.trace.model_info.get("execution_bindings") or {}).get(action.action_id) or {}
        mismatch = binding.get("binding_mismatch") or {}
        if any(key in mismatch for key in ("solver", "config", "effective_input", "task_id", "episode_id", "method", "method_actual")):
            raise ValueError("observed structural candidate identity changed; a new prediction is required")
    return choice, previous


def same_method(left, right):
    from or_harness.core.schema import normalize_method
    # Labels/justification do not define a fresh strategy or reset permission.
    def structural(value):
        return {k: v for k, v in (normalize_method(value) or {}).items()
                if k not in ("name", "why", "source") and v}
    # A label-only/partial description does not replace the frozen plan.
    # Any supplied substantive steps/fallback/typed extra fields must agree.
    frozen = structural(right)
    return all(frozen.get(k) == v for k, v in structural(left).items())
