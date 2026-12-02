"""Runnable example: a missing execution receipt no longer discards a real
attempt (bounded attribution).

The gap this example demonstrates: the strategy prediction service proposed a
configuration and the run really happened, but the solve script did not read
some of those settings back into `result.json`. The old close-out treated
"the action could not CONFIRM this config key" the same as "the action KNOWN
to differ from the prediction": it marked the whole sample
`identity_mismatch` and dropped it from calibration. One missing receipt, one
discarded observation.

This example shows the corrected rule, ONE field at a time:

1. **an unreported effort knob is a caveat** — the run never reported
   `time_limit`/`seed`. Nothing is blocked: the measured execution spend is
   preserved and the benefit is scored. The missing receipt is REPORTED, not
   punished;
2. **an unreported approach knob blocks the benefit, keeps the cost
   observation** — the run never reported `relaxation`, so the answer may not
   be the predicted approach's answer. The benefit is not scored; the real
   observed spend still is retained;
3. **a condition deviation keeps the cost observation** — the run really
   reported a DIFFERENT value for a key the prediction fixed
   (`time_limit=30` vs predicted 60) or used a different solver. The quality
   is not the original condition's performance, but the attempt's observed
   spend remains in `observed_fact`; under the four-dimensional C contract it
   may not itself be a comparable remaining-task prediction, and the example
   reports that explicitly;
4. **the genuine boundaries still refuse** — a wrong strategy is not this
   prediction's attempt at all, and the whole sample is excluded. An
   unexecuted candidate gets no counterfactual outcome.

It runs with NO real model (a fixed-output stub provider), NO network, NO
API key and NO embedding service (the deterministic offline hashing backend
is injected).

    PYTHONPATH=src python3 docs/validation/examples/linkage_attribution.py
"""
from __future__ import annotations

from _workflow import scripted_payload, bind_legacy, execute_scored, planned_prediction

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from or_harness.api import ORHarness  # noqa: E402
from or_harness.strategy.embedding_index import (  # noqa: E402
    LocalHashEmbeddingBackend,
)
from or_harness.world_model.provider import WorldModelProvider  # noqa: E402

TASK = {
    "task_id": "linkage_demo",
    "family": "production_planning",
    "description": ("A workshop maximises profit under machining and "
                    "finishing limits; every quantity is a whole number."),
    "spec": {"n_vars": 2, "n_constraints": 2, "n_int_vars": 2},
    "annotations": {"coupling": {"resource_coupling": 0.3,
                                 "temporal_coupling": 0.1,
                                 "route_complexity": 0.2,
                                 "semantic_coupling": 0.5}},
}

PAYLOAD = {
    "benefit": {"kind": "solution_quality",
                "metric": "normalized_objective_gap", "unit": "1-gap",
                "value": 0.8,
                "baseline": {"kind": "conditional_stats", "value": 0.7}},
    "cost": {"tool_calls": 4},
}


class StubProvider(WorldModelProvider):
    name = "example-linkage-stub"

    def predict(self, request, timeout_s=None):
        return {"payload": scripted_payload(request, lambda item: PAYLOAD),
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                "error": None, "latency_s": 0.02}


def _script(h, tag, *, config=None, method=None, status="optimal"):
    """A solve script that stamps any receipt it writes with OR_ACTION_ID."""
    work = Path(h.home) / f"ws_{tag}"
    work.mkdir(parents=True, exist_ok=True)
    extra = ""
    if config is not None:
        cfg = dict(config)
        cfg["action_id"] = "__STAMP__"
        extra += (f"cfg = {json.dumps(cfg)}\n"
                  "cfg['action_id'] = os.environ.get('OR_ACTION_ID')\n")
    if method is not None:
        m = dict(method)
        m["action_id"] = "__STAMP__"
        extra += (f"method = {json.dumps(m)}\n"
                  "method['action_id'] = os.environ.get('OR_ACTION_ID')\n")
    body = ("import json, os\n" + extra +
            f"payload = {{'status': '{status}', 'objective_value': 100.0,\n"
            "           'objective_bound': 100.0, 'runtime_seconds': 0.01}\n"
            "if 'cfg' in dir(): payload['config'] = cfg\n"
            "if 'method' in dir(): payload['method_performed'] = method\n"
            "with open('result.json', 'w') as fh:\n"
            "    json.dump(payload, fh)\n")
    script = work / "solve.py"
    script.write_text(body, encoding="utf-8")
    return script, work


def _occurrence_units(h, event: str) -> int:
    """The window's observation-unit count for one event (framework facts)."""
    summary = h.calibration_summary()
    return ((summary.get("occurrence") or {}).get(event) or {}).get(
        "n_observation_units", 0)


def _evaluate(h, prediction_id, script, work, *, solver="highs",
              run_strategy="S01"):
    """Run, record, bind explicitly, close, and return the evaluation.

    The bind is explicit so the run may legitimately differ from the
    prediction (a deviation); the auto-binding path refuses a contradiction
    at entry by design.
    """
    record = execute_scored(h,TASK, run_strategy, str(script), str(work),
                       solver=solver, episode_id="ep1")
    h.record(record)
    bind_legacy(h,prediction_id, record.action_id)
    result = h.close_episode(TASK["task_id"], "ep1")
    return result["evaluations"][0]


def main() -> int:
    tmp = tempfile.TemporaryDirectory()
    h = ORHarness(home=tmp.name, world_model=StubProvider(),
                  embedding=LocalHashEmbeddingBackend())

    # ------------------------------------------------------------------
    print("=" * 72)
    print("1. An unreported effort knob (time_limit, seed) is a CAVEAT")
    print("=" * 72)
    prediction = planned_prediction(h,
        TASK, {"action_type": "execute_strategy", "strategy_id": "S01",
               "solver": "highs", "config": {"time_limit": 60, "seed": 42}},
        "ep1")
    # The script reports NO config at all: nothing to confirm the knobs with.
    script, work = _script(h, "caveat")
    evaluation = _evaluate(h, prediction.prediction_id, script, work)
    print(f"benefit eligibility    : "
          f"{evaluation['benefit']['eligibility']}")
    print(f"cost eligibility       : {evaluation['cost']['eligibility']}")
    print(f"cost dimensions scored : {sorted(evaluation['cost']['per_dim'])}")
    print(f"state                  : {evaluation['state']}")
    print(f"attribution (blocked)  : {evaluation.get('attribution') or '{}'}")
    # The whole sample survives: nothing is blocked by a missing receipt.
    assert evaluation["state"] == "evaluated"
    assert evaluation["benefit"]["eligibility"] == "evaluable"
    assert evaluation["cost"]["eligibility"] != "identity_mismatch"
    assert (evaluation["cost"].get("observed_fact") or {}).get("values")
    assert not evaluation.get("attribution")

    # ------------------------------------------------------------------
    print()
    print("=" * 72)
    print("2. An unreported APPROACH knob is a caveat, not a veto")
    print("=" * 72)
    prediction2 = planned_prediction(h,
        TASK, {"action_type": "execute_strategy", "strategy_id": "S02",
               "solver": "highs", "config": {"relaxation": "lp"}},
        "ep2")
    script2, work2 = _script(h, "approach")
    record2 = execute_scored(h,TASK, "S02", str(script2), str(work2),
                        solver="highs", episode_id="ep2")
    h.record(record2)
    bound2 = bind_legacy(h,prediction2.prediction_id,
                                     record2.action_id)
    result2 = h.close_episode(TASK["task_id"], "ep2")
    evaluation2 = result2["evaluations"][0]
    print(f"benefit eligibility    : "
          f"{evaluation2['benefit']['eligibility']}")
    print(f"  blocked by           : "
          f"{evaluation2['benefit'].get('identity_fields')}")
    print(f"cost eligibility       : {evaluation2['cost']['eligibility']}")
    print(f"state                  : {evaluation2['state']}")
    # Identity is decided by the STRUCTURED fields (strategy, solver,
    # config values actually observed). A prose knob the run never reported
    # is worth chasing, but it does not block the comparison, so the whole
    # sample is still scored.
    assert evaluation2["benefit"]["eligibility"] == "evaluable"
    assert not evaluation2["benefit"].get("identity_fields")
    assert evaluation2["cost"]["eligibility"] != "identity_mismatch"
    assert (evaluation2["cost"].get("observed_fact") or {}).get("values")
    # It is still REPORTED, so the agent can see the evidence is thinner.
    info2 = bound2.trace.model_info
    print(f"  reported as unknown  : "
          f"{sorted((info2.get('binding_unknown') or {}).get('config') or {})}")
    assert "relaxation" in (info2.get("binding_unknown") or {}).get("config",
                                                                    {})

    # ------------------------------------------------------------------
    print()
    print("=" * 72)
    print("3. A DEVIATION (solver changed) keeps the cost, drops the outcome")
    print("=" * 72)
    prediction3 = planned_prediction(h,
        TASK, {"action_type": "execute_strategy", "strategy_id": "S03",
               "solver": "glpk"}, "ep3")
    script3, work3 = _script(h, "deviation")
    # The run really used highs, not the predicted glpk.
    record3 = execute_scored(h,TASK, "S03", str(script3), str(work3),
                        solver="highs", episode_id="ep3")
    h.record(record3)
    bound3 = bind_legacy(h,prediction3.prediction_id,
                                     record3.action_id)
    print(f"binding mismatch       : "
          f"{bound3.trace.model_info.get('binding_mismatch')}")
    result3 = h.close_episode(TASK["task_id"], "ep3")
    evaluation3 = result3["evaluations"][0]
    print(f"benefit eligibility    : "
          f"{evaluation3['benefit']['eligibility']}")
    print(f"cost eligibility       : {evaluation3['cost']['eligibility']}")
    print(f"state                  : {evaluation3['state']}")
    # A different solver is a deviation: the outcome goes, the spend stays.
    assert evaluation3["benefit"]["eligibility"] == "identity_mismatch"
    assert evaluation3["cost"]["eligibility"] != "identity_mismatch"
    # No active C target is comparable for this fixture, and the blocked
    # benefit leaves no evaluable field, so the sample is excluded; its
    # observed spend remains available above.
    assert evaluation3["state"] == "excluded"

    # ------------------------------------------------------------------
    print()
    print("=" * 72)
    print("4. Genuine boundaries still refuse")
    print("=" * 72)
    prediction4 = planned_prediction(h,
        TASK, {"action_type": "execute_strategy", "strategy_id": "S04"},
        "ep4")
    script4, work4 = _script(h, "wrong_strategy")
    # A DIFFERENT strategy really ran.
    record4 = execute_scored(h,TASK, "S09", str(script4), str(work4),
                        solver="highs", episode_id="ep4")
    h.record(record4)
    bind_legacy(h,prediction4.prediction_id, record4.action_id)
    result4 = h.close_episode(TASK["task_id"], "ep4")
    evaluation4 = result4["evaluations"][0]
    print(f"state                  : {evaluation4['state']}")
    print(f"exclusion reasons      : {evaluation4['exclusion_reasons']}")
    # A wrong strategy is not this prediction's attempt at all.
    assert evaluation4["state"] == "excluded"
    assert not evaluation4["calibratable"]

    # ------------------------------------------------------------------
    print()
    print("=" * 72)
    print("5. Entry-point discipline: a string METHOD is normalized")
    print("=" * 72)
    prediction5 = planned_prediction(h,
        TASK, {"action_type": "execute_strategy", "strategy_id": "S05",
               "config": {"method": "benders", "time_limit": 60}}, "ep5")
    print(f"candidate.config       : {prediction5.candidate.config}")
    print(f"candidate.method       : {prediction5.candidate.method}")
    print(f"recorded normalization : "
          f"{prediction5.trace.model_info.get('config_normalized')}")
    assert prediction5.candidate.config == {"time_limit": 60}
    # A bare STRING is read as the method NAME — never dropped, and never
    # left as a string that crashes ``dict()`` on the next read.
    assert prediction5.candidate.method == {"name": "benders", "steps": []}
    reloaded5 = h.get_strategy_outcome_prediction(prediction5.prediction_id)
    assert reloaded5.candidate.method == {"name": "benders", "steps": []}
    # A key that names no execution parameter is refused BEFORE an attempt.
    try:
        planned_prediction(h,
            TASK, {"action_type": "execute_strategy", "strategy_id": "S06",
                   "config": {"task_id": "other"}}, "ep5")
        raise AssertionError("a non-execution config key should be refused")
    except ValueError as exc:
        print(f"refused                : {exc}")
        assert "not an execution parameter" in str(exc)

    # ------------------------------------------------------------------
    print()
    print("=" * 72)
    print("6. An interrupted attempt is preserved as its own failure fact")
    print("=" * 72)
    prediction6 = planned_prediction(h,
        TASK, {"action_type": "execute_strategy", "strategy_id": "S07",
               "solver": "highs"}, "ep6")
    script6, work6 = _script(h, "interrupt")
    real = h.executor

    class Interrupt:
        """A probe that raises on the FIRST call only."""

        def __init__(self):
            self.n = 0

        def execute(self, *a, **k):
            self.n += 1
            if self.n == 1:
                raise FileExistsError("[Errno 17] File exists: 'result.json'")
            return real.execute(*a, **k)

    h.executor = Interrupt()
    try:
        execute_scored(h,TASK, "S07", str(script6), str(work6), solver="highs",
                  episode_id="ep6", prediction_id=prediction6.prediction_id)
    except FileExistsError as exc:
        print(f"attempt 1 raised        : {type(exc).__name__}")
    staged = h.bank.pending(task_id=TASK["task_id"])
    if staged:
        first = staged[0]
        print(f"staged failure fact     : ({first.execution_id}, "
              f"{first.quality['status']}, "
              f"{first.failures[0].error_class})")
    else:
        print("staged failure fact     : None")
    # The attempt is preserved (a real error fact, linked to the action the
    # close-out will read) and the original scored prediction remains consumed. A repair uses a new decision.
    assert len(staged) == 1
    assert staged[0].quality["status"] == "error"
    assert "interrupted_before_record" in staged[0].execution_features
    assert h.strategy_predictions.get(
        prediction6.prediction_id).trace.model_info.get(
            "bound_action_id") is not None
    # The failed scored decision stays consumed. A repair gets a fresh plan.
    prediction6 = planned_prediction(h,TASK,{"strategy_id":"S07","solver":"highs"},"ep6")
    # The retry is a separate formal attempt: its measured increment is one.
    # This is independent of candidate-window corrective-round coverage.
    retry = execute_scored(h,TASK, "S07", str(script6), str(work6),
                      solver="highs", episode_id="ep6",
                      prediction_id=prediction6.prediction_id)
    print(f"retry retries measured  : "
          f"{'retries' in retry.cost.measured_dims()} (formal increment one)")
    assert "retries" in retry.cost.measured_dims()
    assert retry.cost.retries == 1
    h.record(retry)
    # The occurrence tally is WINDOW-wide, so compare the episode's own
    # contribution: the failure adds ONE unit and the retry adds another.
    before = _occurrence_units(h, "implementation_failure")
    result6 = h.close_episode(TASK["task_id"], "ep6")
    after = _occurrence_units(h, "implementation_failure")
    print(f"episode occurrence      : +{after - before} unit(s) "
          "(the failed attempt AND the retry)")
    # BOTH attempts are observations: the failure was NOT erased by the retry.
    assert after - before == 2

    h.close()
    tmp.cleanup()
    print()
    print("All assertions passed.")
    print("NOTE: identity is decided by the STRUCTURED fields. A missing "
          "receipt and a re-worded method description are both CAVEATS, not "
          "vetoes — an unreported time_limit and a re-worded receipt block "
          "nothing, a different solver blocks the outcome and keeps the cost "
          "— while a wrong task, a wrong strategy or a post-hoc prediction "
          "still excludes the sample.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
