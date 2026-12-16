"""Offline verification suite for OR-Harness Build 8.3.

Covers every World Model and Solving Framework requirement in Build 8.3 without
making real network/WM calls or importing experimental wm_replay components.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from helpers import HarnessTestCase
from or_harness.adapters.solver import (
    Availability,
    environment_signature,
    verified_solver_capabilities,
)
from or_harness.api import ORHarness
from or_harness.cli import main as cli_main
from or_harness.core.schema import (
    CostVector,
    ExecutionRecord,
    FailureRecord,
    ProblemProfile,
    StrategicEntry,
)
from or_harness.strategy.applicability import (
    applicability_annotations,
    machine_applicability,
    structural_scope_check,
)
from or_harness.strategy.evidence_views import recall_rule
from or_harness.strategy.rule_versions import (
    RULE_VERSION,
    _insert_version,
    episode_entry_usage,
    record_effect,
)
from or_harness.world_model.conditions import digest
from or_harness.world_model.contracts import (
    COST_SYSTEM_WINDOW_VERSION,
    FAITHFUL_G_CONVENTION,
    FAITHFUL_G_OBSERVATION_VERSION,
    RETRIES_FUTURE_VERSION,
    CandidateRef,
    R_EVENTS,
    strategy_outcome_json_schema,
)
from or_harness.world_model.g_signal import checked_attribution
from or_harness.world_model.host_interrupts import (
    resolve_host_wall_clock,
    wall_clock_condition,
)
from or_harness.world_model.joint_schema import (
    JOINT_KEYED_WIRE_VERSION,
    joint_response_schema,
    validate_schema_value,
)
from or_harness.world_model.provider import HttpChatProvider
from or_harness.world_model.strategy_prediction import (
    JOINT_KEYED_STRATEGY_OUTCOME_SYSTEM_PROMPT,
    JOINT_STRATEGY_OUTCOME_PROTOCOL_VERSION,
    JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT,
    STRATEGY_OUTCOME_PROTOCOL_VERSION,
    STRATEGY_OUTCOME_SYSTEM_PROMPT,
    build_joint_strategy_outcome_request,
    build_strategy_outcome_request,
    parse_strategy_outcome_payload,
    system_prompt_for_request,
)

EXPECTED_D2G_RAW_SHA256 = (
    "f96c50a15db7cff3a6a423bc2221c19279c5104561e234a29d1b334f901ebd17"
)
EXPECTED_D2G_CANONICAL_JSON_SHA256 = (
    "e60f4913cdb173f3c3541e9a7a385daf86d51e518b56d073ea9d3d7123c42cb9"
)


class _FakeExecutor:
    """Deterministic offline executor stub (works identically on Windows/Linux)."""

    def __init__(self, *, outcomes=None, timeout_seconds=120):
        self.timeout_seconds = timeout_seconds
        self._outcomes = list(outcomes or [])
        self.calls = 0

    def capabilities(self):
        return {
            "timeout_seconds": self.timeout_seconds,
            "workspace_policy": "offline test stub",
            "limits": {
                "address_space_bytes": 2 * 1024**3,
                "file_bytes": 64 * 1024**2,
                "blas_omp_threads_default": 1,
            },
            "isolation": {
                "backend": "offline-stub-namespaces",
                "available": True,
            },
        }

    def execute(self, code_path, workspace, *, solver, task_id, strategy_id, profile,
                code_hash=None, action_id=None, method_planned=None,
                input_resources=None, input_home=None):
        self.calls += 1
        outcome = (
            self._outcomes.pop(0)
            if self._outcomes
            else {
                "ok": True,
                "status": "optimal",
                "objective_value": 10.0,
                "solution_variables": {"x": 2.0, "y": 2.0},
                "runtime_seconds": 0.02,
            }
        )
        ws = Path(workspace)
        ws.mkdir(parents=True, exist_ok=True)
        cost = CostVector(latency_s=0.05, solver_runtime_s=0.02, measured={"latency_s", "solver_runtime_s"})
        code_sha = code_hash or hashlib.sha256(Path(code_path).read_bytes()).hexdigest()
        if outcome.get("ok", True):
            res = {
                "status": outcome.get("status", "optimal"),
                "objective_value": outcome.get("objective_value", 10.0),
                "variables": outcome.get("solution_variables", {"x": 2.0, "y": 2.0}),
                "runtime_seconds": outcome.get("runtime_seconds", 0.02),
            }
            res_bytes = json.dumps(res).encode("utf-8")
            (ws / "result.json").write_bytes(res_bytes)
            res_sha = hashlib.sha256(res_bytes).hexdigest()
            return ExecutionRecord(
                execution_id=ExecutionRecord.new_id(),
                task_id=task_id,
                strategy_id=strategy_id,
                profile_snapshot=profile,
                solver={"name": solver, "code_hash": code_sha},
                quality={
                    "status": res["status"],
                    "feasible": True,
                    "objective": res["objective_value"],
                    "gap": 0.0,
                },
                cost=cost,
                action_id=action_id,
                method_planned=copy.deepcopy(method_planned),
                execution_features={
                    "executed": True,
                    "solution_variables": dict(res["variables"]),
                    "artifacts": {
                        "submitted_script": {"sha256": code_sha, "path": str(code_path)},
                        "workspace_result": {"sha256": res_sha, "path": str(ws / "result.json")},
                    },
                    "technical_outcome": {"label": 0, "failure_cause": None},
                },
                source="executed",
            )
        return ExecutionRecord(
            execution_id=ExecutionRecord.new_id(),
            task_id=task_id,
            strategy_id=strategy_id,
            profile_snapshot=profile,
            solver={"name": solver, "code_hash": code_sha},
            quality={"status": "error", "feasible": False},
            cost=cost,
            failures=[FailureRecord(attempt=self.calls, error=outcome.get("error", "synthetic error"), error_class="runtime")],
            action_id=action_id,
            method_planned=copy.deepcopy(method_planned),
            execution_features={
                "executed": True,
                "artifacts": {"submitted_script": {"sha256": code_sha, "path": str(code_path)}},
                "technical_outcome": {"label": 1, "failure_cause": "implementation_defect"},
            },
            source="executed",
        )


def _faithful_payload(value=0.8, *, hplus=0, include_timeout=False, baseline=None):
    events = [
        {"event": "implementation_failure", "probability": 0.08, "basis": "indexing and api build"},
        {"event": "environment_failure", "probability": 0.01, "basis": "confirmed local solver"},
        {
            "event": "timeout",
            "basis": "host wall-clock check" if include_timeout else "No applicable host wall-clock bound is supplied.",
            **({"probability": 0.04} if include_timeout else {}),
        },
    ]
    out = {
        "benefit": {
            "kind": FAITHFUL_G_CONVENTION["kind"],
            "metric": FAITHFUL_G_CONVENTION["metric"],
            "unit": FAITHFUL_G_CONVENTION["unit"],
            "value": value,
            "baseline": baseline if baseline is not None else {"kind": "unknown", "note": "no history"},
            "notes": ["faithful execution verifies original constraints"],
        },
        "cost": {
            "remaining_latency_s": 12.0,
            "output_tokens": 500,
            "tool_calls": 3,
            "retries": 0.2,
        },
        "cost_basis": {
            "remaining_latency_s": "Model build, solve, and check.",
            "output_tokens": "Compact script and verification summary.",
            "tool_calls": "Write, execute, check.",
            "retries": "Low chance of one local fix.",
        },
        "risk": {"events": events},
        "capability_gain": (
            {"decision": 0, "basis": ["routine formulation"]}
            if hplus == 0
            else {
                "decision": 1,
                "claim": "Tight resource-row bound improves LP relaxation",
                "basis": ["not covered by published rules"],
                "verification_conditions": [
                    {"condition": "Compare relaxed vs tightened bound", "check_basis": "recorded solver log"}
                ],
            }
        ),
    }
    if not include_timeout:
        out["unsupported_fields"] = {"risk.timeout": "host_wall_clock absent"}
    return out


class _ScriptedHttpProvider(HttpChatProvider):
    """Captures exact HTTP wire bodies built by HttpChatProvider without network I/O."""

    def __init__(self, *, payload_fn=None):
        super().__init__("https://synthetic.invalid/v1", "test-wm", "secret-key")
        self.payload_fn = payload_fn
        self.bodies = []

    def predict(self, request, timeout_s=None, deadline=None):
        def _fake_read_url(req, **kwargs):
            body = json.loads(req.data.decode("utf-8"))
            self.bodies.append(body)
            wire = json.loads(body["messages"][1]["content"])
            if self.payload_fn is not None:
                payload = self.payload_fn(body, wire)
            elif wire.get("prediction_protocol") == JOINT_STRATEGY_OUTCOME_PROTOCOL_VERSION:
                if (body.get("response_format") or {}).get("type") == "json_schema":
                    payload = {
                        "predictions": {
                            r["candidate_id"]: {
                                "candidate_digest": r["candidate_digest"],
                                **_faithful_payload(0.75 + 0.05 * i, hplus=i % 2),
                            }
                            for i, r in enumerate(wire["candidates"])
                        }
                    }
                else:
                    payload = {
                        "predictions": [
                            {
                                "candidate_id": r["candidate_id"],
                                "candidate_digest": r["candidate_digest"],
                                **_faithful_payload(0.75 + 0.05 * i, hplus=i % 2),
                            }
                            for i, r in enumerate(wire["candidates"])
                        ]
                    }
            else:
                payload = _faithful_payload(0.82, hplus=0)
            return json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 60},
            }).encode("utf-8")

        with patch("or_harness.deadline_http.read_url", side_effect=_fake_read_url):
            return super().predict(request, timeout_s=timeout_s, deadline=deadline)


class TestBuild83WorldModel(HarnessTestCase):
    def setUp(self):
        super().setUp()
        self.task = {
            "task_id": "b83-wm",
            "family": "allocation",
            "text": "Maximize 3*x + 2*y subject to x + y <= 4, x, y >= 0 integers.",
        }
        self.candidates = [
            {
                "solver": "highs",
                "method": {"name": "milp-direct", "steps": ["build model", "solve MILP", "verify constraints"]},
                "config": {"time_limit_s": 10},
            },
            {
                "solver": "pulp",
                "method": {"name": "pulp-cbc", "steps": ["formulate via PuLP", "solve", "verify"]},
                "config": {"time_limit_s": 10},
            },
        ]

    def test_d2g_prompt_verbatim_hashes_and_all_three_protocols(self):
        # 1. Exact D.2-G hashes on joint-keyed in actual HttpChatProvider HTTP body.
        with patch.dict(
            os.environ,
            {
                "OR_WM_RESPONSE_FORMAT": "json_schema",
                "OR_HARNESS_WM_PREDICTION_MODE": "joint",
                "OR_EMBEDDING_BACKEND": "none",
            },
        ):
            provider = _ScriptedHttpProvider()
            h = ORHarness(self.home, world_model=provider)
            try:
                plan = h.plan_next(self.task, "E1", candidates=self.candidates)
            finally:
                h.close()
        self.assertIsNotNone(plan["selected_prediction_id"])
        keyed_body = provider.bodies[0]
        sent_prompt = keyed_body["messages"][0]["content"]
        self.assertEqual(sent_prompt, JOINT_KEYED_STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertEqual(
            hashlib.sha256(sent_prompt.encode("utf-8")).hexdigest(),
            EXPECTED_D2G_RAW_SHA256,
        )
        self.assertEqual(
            hashlib.sha256(json.dumps(sent_prompt).encode("utf-8")).hexdigest(),
            EXPECTED_D2G_CANONICAL_JSON_SHA256,
        )
        # 2. Joint-array protocol
        with patch.dict(
            os.environ,
            {
                "OR_WM_RESPONSE_FORMAT": "json_object",
                "OR_HARNESS_WM_PREDICTION_MODE": "joint",
                "OR_EMBEDDING_BACKEND": "none",
            },
        ):
            p_arr = _ScriptedHttpProvider()
            h = ORHarness(self.home, world_model=p_arr)
            try:
                plan_arr = h.plan_next({**self.task, "task_id": "b83-arr"}, "E1", candidates=self.candidates)
            finally:
                h.close()
        self.assertIsNotNone(plan_arr["selected_prediction_id"])
        self.assertEqual(p_arr.bodies[0]["messages"][0]["content"], JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertIn("FINAL RESPONSE | wm-so-joint/1", p_arr.bodies[0]["messages"][0]["content"])
        # 3. Single protocol
        with patch.dict(
            os.environ,
            {
                "OR_WM_RESPONSE_FORMAT": "json_object",
                "OR_HARNESS_WM_PREDICTION_MODE": "independent",
                "OR_EMBEDDING_BACKEND": "none",
            },
        ):
            p_single = _ScriptedHttpProvider()
            h = ORHarness(self.home, world_model=p_single)
            try:
                plan_single = h.plan_next(
                    {**self.task, "task_id": "b83-single"}, "E1", candidates=self.candidates[:1]
                )
            finally:
                h.close()
        self.assertIsNotNone(plan_single["selected_prediction_id"])
        self.assertEqual(p_single.bodies[0]["messages"][0]["content"], STRATEGY_OUTCOME_SYSTEM_PROMPT)
        self.assertIn("FINAL RESPONSE | wm-so/1", p_single.bodies[0]["messages"][0]["content"])

    def test_ps_g_schema_and_r_schema_enforced_in_provider_request(self):
        with patch.dict(
            os.environ,
            {"OR_WM_RESPONSE_FORMAT": "json_schema", "OR_EMBEDDING_BACKEND": "none"},
        ):
            provider = _ScriptedHttpProvider()
            h = ORHarness(self.home, world_model=provider)
            try:
                h.plan_next(self.task, "E-ps", candidates=self.candidates)
            finally:
                h.close()
        body = provider.bodies[0]
        self.assertEqual(body["response_format"]["type"], "json_schema")
        schema = body["response_format"]["json_schema"]["schema"]
        pred_props = schema["properties"]["predictions"]["properties"]
        for cid, item in pred_props.items():
            self.assertIn("benefit", item["required"])
            self.assertIn("risk", item["required"])
            self.assertIn("capability_gain", item["required"])
            benefit = item["properties"]["benefit"]
            self.assertEqual(benefit["type"], "object")
            self.assertIn("value", benefit["required"])
            self.assertIn("baseline", benefit["required"])
            self.assertEqual(benefit["properties"]["value"], {"type": "number", "minimum": 0, "maximum": 1})
            base = benefit["properties"]["baseline"]
            self.assertEqual(base["type"], "object")
            self.assertIn("kind", base["required"])
            self.assertNotIn("value", base["required"])
            self.assertIn("unknown", base["properties"]["kind"]["enum"])
            risk = item["properties"]["risk"]
            self.assertEqual(risk["type"], "object")
            self.assertEqual(risk["properties"]["events"]["type"], "array")
            self.assertEqual(risk["properties"]["events"]["minItems"], len(R_EVENTS))

        # Validate legal vs illegal G payloads against the exact emitted schema.
        req = json.loads(body["messages"][1]["content"])
        good = {
            "predictions": {
                r["candidate_id"]: {
                    "candidate_digest": r["candidate_digest"],
                    **_faithful_payload(0.5, baseline={"kind": "unknown"}),
                }
                for r in req["candidates"]
            }
        }
        validate_schema_value(good, schema)
        for bad_mut in (
            lambda p: p["predictions"]["candidate_0"].pop("benefit"),
            lambda p: p["predictions"]["candidate_0"].update(benefit=None),
            lambda p: p["predictions"]["candidate_0"]["benefit"].update(value=None),
            lambda p: p["predictions"]["candidate_0"]["benefit"].update(value=1.2),
            lambda p: p["predictions"]["candidate_0"]["benefit"].update(value=-0.1),
            lambda p: p["predictions"]["candidate_0"]["benefit"].pop("baseline"),
            lambda p: p["predictions"]["candidate_0"]["benefit"].update(baseline=None),
            lambda p: p["predictions"]["candidate_0"]["benefit"]["baseline"].pop("kind"),
            lambda p: p["predictions"]["candidate_0"]["benefit"]["baseline"].update(kind="fabricated"),
        ):
            bad = copy.deepcopy(good)
            bad_mut(bad)
            with self.assertRaises(ValueError):
                validate_schema_value(bad, schema)

    def test_legal_and_illegal_g_parsing_and_frozen_conventions(self):
        cand = CandidateRef(action_type="execute_strategy", strategy_id="s1", solver="highs")
        ctx = SimpleNamespace(snapshot_id="snap", effective_input_digest="dig", execution_constraints={})
        valid = parse_strategy_outcome_payload(
            _faithful_payload(0.65, baseline={"kind": "unknown"}),
            cand,
            context=ctx,
            benefit_convention=FAITHFUL_G_CONVENTION,
        )
        self.assertEqual(valid.status, "valid")
        self.assertAlmostEqual(valid.benefit.value, 0.65)
        self.assertEqual(valid.benefit.observation_rule_version, FAITHFUL_G_OBSERVATION_VERSION)
        self.assertEqual(valid.benefit.baseline.kind, "unknown")
        self.assertIsNone(valid.benefit.baseline.value)

        for bad_val in (1.5, -0.01, float("nan"), float("inf"), "0.5"):
            raw = _faithful_payload(0.5)
            raw["benefit"]["value"] = bad_val
            parsed = parse_strategy_outcome_payload(
                raw, cand, context=ctx, benefit_convention=FAITHFUL_G_CONVENTION
            )
            self.assertIsNone(parsed.benefit.value)
            self.assertIn("benefit", parsed.trace.unsupported_fields)

        # Frozen conventions unchanged
        self.assertEqual(FAITHFUL_G_OBSERVATION_VERSION, "wm-g-faithful/2")
        self.assertEqual(COST_SYSTEM_WINDOW_VERSION, "wm-c-window/3")
        self.assertEqual(RETRIES_FUTURE_VERSION, "wm-retry-corrective-rounds/1")

    def test_r_real_execution_budget_sources_and_unanchored_rejection(self):
        now = 1_700_000_000.0
        # 1. Anchored started_at + budget_s for task_remaining (no separate candidate deadline)
        cond = wall_clock_condition(
            {
                "scope": "task_remaining",
                "source": "host_runner",
                "task_started_at": now - 600.0,
                "task_budget_s": 2400.0,
                "close_reserve_s": 60.0,
            },
            at=now,
        )
        self.assertAlmostEqual(cond["remaining_task_wall_s"], 1800.0)
        self.assertAlmostEqual(cond["effective_remaining_task_wall_s"], 1740.0)
        self.assertAlmostEqual(cond["candidate_wall_s"], 1740.0)
        self.assertFalse(cond["separate_candidate_limit"])
        self.assertEqual(cond["limiting_budget"], "remaining_task_after_close_reserve")
        self.assertIn("single_execute_limit", cond["budget_boundaries"])
        self.assertIn("local_repair", cond["budget_boundaries"])
        self.assertIn("post_timeout_replanning", cond["budget_boundaries"])

        # 2. Unanchored config duration (e.g. bare 2400s) MUST be rejected, never treated as remaining time!
        with self.assertRaisesRegex(ValueError, "unanchored"):
            wall_clock_condition(
                {"scope": "task_remaining", "source": "config", "task_budget_s": 2400.0},
                at=now,
            )
        with self.assertRaisesRegex(ValueError, "unanchored"):
            wall_clock_condition(
                {"scope": "candidate", "source": "config", "candidate_budget_s": 600.0},
                at=now,
            )

        # 3. No wall-clock source -> honest None (unknown), never fabricated from executor timeout.
        with patch.dict(os.environ, {"OR_HOST_WALL_CLOCK": "", "OR_HOST_WALL_CLOCK_FILE": ""}):
            self.assertIsNone(resolve_host_wall_clock())

        # 4. Delivery via OR_HOST_WALL_CLOCK env var and OR_HOST_WALL_CLOCK_FILE
        clock_doc = {
            "scope": "host_solve_round",
            "candidate_deadline_at": time.time() + 180.0,
            "task_deadline_at": time.time() + 900.0,
            "close_reserve_s": 30.0,
            "host_round": 2,
        }
        with patch.dict(
            os.environ,
            {
                "OR_HOST_WALL_CLOCK": json.dumps(clock_doc),
                "OR_HOST_WALL_CLOCK_FILE": "",
                "OR_EMBEDDING_BACKEND": "none",
            },
        ):
            provider = _ScriptedHttpProvider()
            h = ORHarness(self.home, world_model=provider)
            try:
                h.plan_next(self.task, "E-env-clock", candidates=self.candidates[:1])
            finally:
                h.close()
        sent_req = json.loads(provider.bodies[0]["messages"][1]["content"])
        hwc = sent_req["prediction_context"]["execution_constraints"]["host_wall_clock"]
        self.assertEqual(hwc["scope"], "host_solve_round")
        self.assertEqual(hwc["source"], "env:OR_HOST_WALL_CLOCK")
        self.assertTrue(sent_req["risk_convention"]["probability_policy"]["host_wall_clock_supplied"])

        clock_file = Path(self.home) / "host_clock.json"
        clock_file.write_text(json.dumps(clock_doc), encoding="utf-8")
        with patch.dict(
            os.environ,
            {"OR_HOST_WALL_CLOCK": "", "OR_HOST_WALL_CLOCK_FILE": str(clock_file)},
        ):
            resolved_file = resolve_host_wall_clock()
        self.assertIsNotNone(resolved_file)
        self.assertEqual(resolved_file["source"], "file:host_clock.json")

        # 5. Delivery via execution_context.wall_clock
        with patch.dict(os.environ, {"OR_HOST_WALL_CLOCK": "", "OR_HOST_WALL_CLOCK_FILE": ""}):
            h_ctx = ORHarness(
                self.home,
                world_model=_ScriptedHttpProvider(),
                execution_context={"solver_interface": "highs", "wall_clock": clock_doc},
            )
            try:
                ctx = h_ctx.build_prediction_context(self.task, "E-ctx-clock")
            finally:
                h_ctx.close()
        self.assertIn("host_wall_clock", ctx.execution_constraints)
        self.assertEqual(ctx.execution_constraints["host_wall_clock"]["scope"], "host_solve_round")

    def test_r_core_probability_completeness_and_no_zero_fill(self):
        cand = CandidateRef(action_type="execute_strategy", strategy_id="s1", solver="highs")
        # Without host_wall_clock: implementation_failure & environment_failure supplied, timeout legally omitted
        ctx_no_clock = SimpleNamespace(snapshot_id="s", effective_input_digest="d", execution_constraints={})
        p_ok = parse_strategy_outcome_payload(
            _faithful_payload(0.7, include_timeout=False),
            cand,
            context=ctx_no_clock,
            benefit_convention=FAITHFUL_G_CONVENTION,
        )
        rc_ok = p_ok.trace.model_info["risk_completeness"]
        self.assertTrue(rc_ok["complete"])
        self.assertEqual(rc_ok["legally_unknown_events"], ["timeout"])
        self.assertEqual(rc_ok["missing_core_events"], [])
        self.assertIn("risk.timeout", p_ok.trace.unsupported_fields)
        timeout_ev = next(e for e in p_ok.risk.events if e.event == "timeout")
        self.assertIsNone(timeout_ev.probability)  # never zero-filled

        # Omitting implementation_failure probability -> flagged incomplete, NEVER filled with 0
        raw_missing_impl = _faithful_payload(0.7, include_timeout=False)
        raw_missing_impl["risk"]["events"][0].pop("probability")
        p_miss = parse_strategy_outcome_payload(
            raw_missing_impl,
            cand,
            context=ctx_no_clock,
            benefit_convention=FAITHFUL_G_CONVENTION,
        )
        rc_miss = p_miss.trace.model_info["risk_completeness"]
        self.assertFalse(rc_miss["complete"])
        self.assertEqual(rc_miss["missing_core_events"], ["implementation_failure"])
        impl_ev = next(e for e in p_miss.risk.events if e.event == "implementation_failure")
        self.assertIsNone(impl_ev.probability)
        self.assertIn("risk.implementation_failure", p_miss.trace.unsupported_fields)

        # With host_wall_clock supplied: omitting timeout probability IS flagged missing
        ctx_with_clock = SimpleNamespace(
            snapshot_id="s",
            effective_input_digest="d",
            execution_constraints={"host_wall_clock": {"candidate_wall_s": 120.0}},
        )
        p_miss_to = parse_strategy_outcome_payload(
            _faithful_payload(0.7, include_timeout=False),
            cand,
            context=ctx_with_clock,
            benefit_convention=FAITHFUL_G_CONVENTION,
        )
        self.assertFalse(p_miss_to.trace.model_info["risk_completeness"]["complete"])
        self.assertEqual(p_miss_to.trace.model_info["risk_completeness"]["missing_core_events"], ["timeout"])

        # With host_wall_clock supplied AND timeout probability supplied -> complete
        p_all = parse_strategy_outcome_payload(
            _faithful_payload(0.7, include_timeout=True),
            cand,
            context=ctx_with_clock,
            benefit_convention=FAITHFUL_G_CONVENTION,
        )
        self.assertTrue(p_all.trace.model_info["risk_completeness"]["complete"])
        self.assertEqual(set(p_all.trace.model_info["risk_completeness"]["supplied_events"]), set(R_EVENTS))

    def test_hplus_binary_zero_and_one_both_valid_and_materials_unchanged(self):
        with patch.dict(
            os.environ,
            {"OR_WM_RESPONSE_FORMAT": "json_schema", "OR_EMBEDDING_BACKEND": "none"},
        ):
            provider = _ScriptedHttpProvider()
            h = ORHarness(self.home, world_model=provider)
            try:
                plan = h.plan_next(self.task, "E-hplus", candidates=self.candidates)
                preds = [h.get_strategy_outcome_prediction(c["prediction_id"]) for c in plan["candidates"]]
            finally:
                h.close()
        self.assertEqual([p.trace.model_info["hplus"]["decision"] for p in preds], [0, 1])
        self.assertTrue(all(p.status == "valid" for p in preds))
        sent = json.loads(provider.bodies[0]["messages"][1]["content"])
        # Core G/C/R/H+ material blocks remain intact
        self.assertEqual(sent["benefit_convention"]["observation_rule_version"], "wm-g-faithful/2")
        self.assertEqual(sent["cost_scope"]["observation_rule_version"], "wm-c-window/3")
        self.assertEqual(sent["cost_scope"]["retries_convention"]["observation_rule_version"], "wm-retry-corrective-rounds/1")
        self.assertEqual(sent["hplus_convention"]["values"], [0, 1])


class TestBuild83SolvingFramework(HarnessTestCase):
    def _seed_rule(self, h, entry_id=None, problem_class="milp"):
        assigned = entry_id or h.sbank.next_number()
        body = {
            "when": "Binary indicator constraints with known finite row upper bounds",
            "do": "Derive tight per-row big-M bounds before invoking the MILP solver",
            "expect": "Tighter LP relaxation without changing the feasible set",
        }
        entry = StrategicEntry(
            entry_id=assigned,
            strategy_id="tight-big-m",
            pattern={"predicates": {"resource_coupling": [0.2, 1.0]}},
            applicability=[f"problem_class={problem_class}"],
            rule={
                "schema_version": RULE_VERSION,
                "active_version": 1,
                "latest_version": 1,
                "state": "verified",
            },
        )
        _insert_version(h, entry, body, {"predicates": {"resource_coupling": [0.2, 1.0]}}, 1, state="verified")
        h.sbank.add(entry)
        return h.sbank.get(entry.entry_id)

    def test_attribution_protocol_auto_binding_idempotency_and_legal_skip(self):
        h = ORHarness(self.home, executor=_FakeExecutor())
        self.addCleanup(h.close)
        entry = self._seed_rule(h, entry_id="1")
        profile = ProblemProfile(problem_id="t-attr", family="allocation", problem_class="milp")
        rec1 = ExecutionRecord(
            execution_id="ex_attr_1",
            task_id="t-attr",
            strategy_id="s1",
            profile_snapshot=profile,
            solver={"name": "highs"},
            quality={"status": "optimal", "feasible": True, "objective_value": 10.0},
            execution_features={"episode_id": "E1"},
        )
        h._record_used_entries(rec1, [f"{entry.entry_id}@1"])
        rec2 = ExecutionRecord(
            execution_id="ex_attr_2",
            task_id="t-attr",
            strategy_id="s1",
            profile_snapshot=profile,
            solver={"name": "highs"},
            quality={"status": "optimal", "feasible": True, "objective_value": 10.0},
            execution_features={"episode_id": "E2"},
        )
        h._record_used_entries(rec2, [f"{entry.entry_id}@1"])
        h.bank.append(rec1)
        h.bank.append(rec2)
        a1 = h.actions.begin_action("execute_strategy", "t-attr", "E1")
        h.actions.end_action(a1.action_id, status="completed", linked_execution_id="ex_attr_1")
        a2 = h.actions.begin_action("execute_strategy", "t-attr", "E2")
        h.actions.end_action(a2.action_id, status="completed", linked_execution_id="ex_attr_2")

        # 1. Adoption alone creates NO effect event; legal skip is explicitly documented
        usage_before = episode_entry_usage(h, "t-attr", "E1")
        self.assertEqual(usage_before["attribution_protocol"], "cli:--attribute-effect")
        self.assertTrue(usage_before["effect_review"]["skip_allowed"])
        self.assertEqual(usage_before["effect_review"]["status"], "optional_pending")
        self.assertTrue(usage_before["adopted"])
        self.assertEqual(usage_before["entries"][0]["versions"][0]["n_unjudged"], 1)

        # Legal skip on close_episode when no new attributable evidence exists
        h.report_action("finish_task", {"task_id": "t-attr", "family": "allocation", "text": "t"}, "E2")
        closed_skip = h.close_episode("t-attr", "E2", terminal_state="completed")
        self.assertEqual(closed_skip["entry_usage"]["effect_review"]["status"], "optional_pending")

        # 2. Auto-binding version + unambiguous episode execution_id + ENTRY@VERSION syntax
        h.report_action("finish_task", {"task_id": "t-attr", "family": "allocation", "text": "t"}, "E1")
        closed = h.close_episode(
            "t-attr",
            "E1",
            terminal_state="completed",
            effect_attributions=[
                {"entry_id": f"{entry.entry_id}@1", "verdict": "helped", "note": "LP relaxation tightened"}
            ],
        )
        self.assertEqual(len(closed["effect_attributions"]), 1)
        ev = closed["effect_attributions"][0]
        self.assertEqual(ev["version"], 1)
        self.assertEqual(ev["execution_id"], "ex_attr_1")
        self.assertEqual(ev["verdict"], "helped")

        # 3. Interleaved idempotency: ex1 -> ex2 -> ex1 again MUST NOT create duplicate event
        e_a = record_effect(
            h, entry.entry_id, {"execution_id": "ex_attr_1", "version": 1, "verdict": "helped", "note": "same"}
        )
        e_b = record_effect(
            h, entry.entry_id, {"execution_id": "ex_attr_2", "version": 1, "verdict": "neutral", "note": "no change"}
        )
        e_a_dup = record_effect(
            h, entry.entry_id, {"execution_id": "ex_attr_1", "version": 1, "verdict": "helped", "note": "same"}
        )
        self.assertEqual(e_a["event_id"], e_a_dup["event_id"])
        self.assertNotEqual(e_a["event_id"], e_b["event_id"])

        # 4. Ambiguous episode with 2 executions using the same entry requires explicit execution_id
        rec3 = ExecutionRecord(
            execution_id="ex_attr_3",
            task_id="t-amb",
            strategy_id="s1",
            profile_snapshot=profile,
            solver={"name": "highs"},
            quality={"status": "optimal", "feasible": True},
            execution_features={"episode_id": "EA"},
        )
        h._record_used_entries(rec3, [f"{entry.entry_id}@1"])
        rec4 = ExecutionRecord(
            execution_id="ex_attr_4",
            task_id="t-amb",
            strategy_id="s2",
            profile_snapshot=profile,
            solver={"name": "highs"},
            quality={"status": "optimal", "feasible": True},
            execution_features={"episode_id": "EA"},
        )
        h._record_used_entries(rec4, [f"{entry.entry_id}@1"])
        h.bank.append(rec3)
        h.bank.append(rec4)
        a3 = h.actions.begin_action("execute_strategy", "t-amb", "EA")
        h.actions.end_action(a3.action_id, status="completed", linked_execution_id="ex_attr_3")
        a4 = h.actions.begin_action("execute_strategy", "t-amb", "EA")
        h.actions.end_action(a4.action_id, status="completed", linked_execution_id="ex_attr_4")
        h.report_action("finish_task", {"task_id": "t-amb", "family": "allocation", "text": "t"}, "EA")
        with self.assertRaisesRegex(ValueError, "multiple executions"):
            h.close_episode(
                "t-amb",
                "EA",
                terminal_state="completed",
                effect_attributions=[{"entry_id": entry.entry_id, "verdict": "helped"}],
            )

    def test_capability_reuse_and_environment_change_invalidation(self):
        h = ORHarness(self.home, executor=_FakeExecutor())
        self.addCleanup(h.close)
        solvers_v1 = [
            Availability("highs", "milp", "highspy", True, "ok", package_version="1.7.0"),
        ]
        caps_v1 = {
            "isolation": {"backend": "linux-user-mount-net-namespaces+seccomp", "available": True},
            "limits": {"address_space_bytes": 2 * 1024**3, "file_bytes": 64 * 1024**2, "blas_omp_threads_default": 1},
        }
        # Empty bank -> unverified, probe needed
        before = verified_solver_capabilities(h.bank, solvers=solvers_v1, executor_caps=caps_v1)
        self.assertEqual(before["highs"]["status"], "unverified")
        self.assertTrue(before["highs"]["probe_needed"])

        # Record a real clean execution stamped with v1 environment signature
        sig_v1 = environment_signature("highs", executor_caps=caps_v1, solvers=solvers_v1)
        rec = ExecutionRecord(
            execution_id="ex_cap_1",
            task_id="t-cap",
            strategy_id="s-cap",
            profile_snapshot=ProblemProfile(problem_id="t-cap", family="allocation"),
            solver={"name": "highs", "package_version": "1.7.0"},
            quality={"status": "optimal", "feasible": True, "objective_value": 5.0},
            execution_features={"executed": True, "interface_capability": sig_v1},
        )
        h.bank.append(rec)

        # Same environment -> verified_current_env (probe_needed=False)
        reused = verified_solver_capabilities(h.bank, solvers=solvers_v1, executor_caps=caps_v1)
        self.assertEqual(reused["highs"]["status"], "verified_current_env")
        self.assertFalse(reused["highs"]["probe_needed"])
        self.assertEqual(reused["highs"]["n_verified_current_env"], 1)

        # Solver version upgrade -> stale_env_changed (probe_needed=True)
        solvers_v2 = [
            Availability("highs", "milp", "highspy", True, "ok", package_version="1.8.0"),
        ]
        invalidated = verified_solver_capabilities(h.bank, solvers=solvers_v2, executor_caps=caps_v1)
        self.assertEqual(invalidated["highs"]["status"], "stale_env_changed")
        self.assertTrue(invalidated["highs"]["probe_needed"])

        # Doctor exposes verified_capabilities without writing to DB
        doc = h.doctor()
        self.assertIn("verified_capabilities", doc)

    def test_strategic_knowledge_applicability_and_g_attribution_auto_refs(self):
        profile_milp = ProblemProfile(
            problem_id="p1", family="allocation", problem_class="milp",
            resource_coupling=0.6,
        )
        profile_lp = ProblemProfile(
            problem_id="p2", family="allocation", problem_class="lp",
            resource_coupling=0.0,
        )
        profile_unknown = ProblemProfile(problem_id="p3", family="allocation", problem_class="unknown")
        preds = {"resource_coupling": [0.2, 1.0]}
        app = {"problem_class": "milp"}

        # Tri-state semantics: true / false / unknown
        self.assertEqual(machine_applicability(profile_milp, preds)["verdict"], "true")
        self.assertEqual(machine_applicability(profile_lp, preds)["verdict"], "false")
        self.assertEqual(machine_applicability(profile_unknown, preds)["verdict"], "unknown")
        self.assertEqual(structural_scope_check(profile_milp, app)["verdict"], "true")
        self.assertEqual(structural_scope_check(profile_lp, app)["verdict"], "false")
        self.assertEqual(structural_scope_check(profile_unknown, app)["verdict"], "unknown")

        # recall_rule and applicability_annotations surface structural_scope and usage_policy
        h = ORHarness(self.home, executor=_FakeExecutor())
        self.addCleanup(h.close)
        entry = self._seed_rule(h)
        ann = applicability_annotations(profile_milp, entry)
        self.assertTrue(ann["verified_is_not_mandatory"])
        self.assertEqual(ann["structural_scope"]["verdict"], "true")

        recalled = recall_rule(entry, profile=profile_milp)
        self.assertEqual(recalled["structural_scope"]["verdict"], "true")
        self.assertIn("usage_policy", recalled)

        # g_attribution auto-binds omitted evidence_refs from captured artifacts,
        # while preserving explicit [] and rejecting bad explicit refs.
        record = ExecutionRecord(
            execution_id="ex_g_auto",
            task_id="t-g",
            strategy_id="s1",
            profile_snapshot=profile_milp,
            solver={"name": "highs", "code_hash": "code_sha"},
            quality={"status": "optimal", "feasible": True, "objective_value": 10.0},
            execution_features={
                "artifacts": {
                    "submitted_script": {"sha256": "code_sha"},
                    "workspace_result": {"sha256": "res_sha"},
                }
            },
        )
        auto = checked_attribution(
            record,
            {
                "method_fidelity": "faithful",
                "failure_source": "unknown",
                "acceptance_scope": "original_task",
                "acceptance_id": "orig/v1",
                "source": "agent review",
                "assessment": "Matches task constraints and solver bound.",
            },
        )
        self.assertTrue(auto["evidence_refs_auto_bound"])
        self.assertEqual(auto["evidence_refs"], ["artifacts.submitted_script", "artifacts.workspace_result"])

        explicit_empty = checked_attribution(
            record,
            {
                "method_fidelity": "unknown",
                "failure_source": "unknown",
                "acceptance_scope": "unknown",
                "acceptance_id": "orig/v1",
                "source": "agent review",
                "assessment": "Insufficient evidence.",
                "evidence_refs": [],
            },
        )
        self.assertNotIn("evidence_refs_auto_bound", explicit_empty)
        self.assertEqual(explicit_empty["evidence_refs"], [])

    def test_end_to_end_execute_local_repair_check_closeout_and_frozen_mode(self):
        # First execute fails with runtime error -> local repair retry succeeds -> check-task -> record -> close-episode
        executor = _FakeExecutor(
            outcomes=[
                {"ok": False, "error": "KeyError: 'x'", "failure_kind": "runtime_error"},
                {"ok": True, "status": "optimal", "objective_value": 10.0, "solution_variables": {"x": 2.0, "y": 2.0}},
            ]
        )
        with patch.dict(
            os.environ,
            {"OR_WM_RESPONSE_FORMAT": "json_schema", "OR_EMBEDDING_BACKEND": "none"},
        ):
            provider = _ScriptedHttpProvider()
            h = ORHarness(self.home, world_model=provider, executor=executor)
            self.addCleanup(h.close)
            entry = self._seed_rule(h)
            task = {
                "task_id": "b83-e2e",
                "family": "allocation",
                "text": "Maximize 3*x + 2*y subject to x + y <= 4, x,y>=0 integers.",
            }
            plan = h.plan_next(
                task,
                "E-e2e",
                candidates=[
                    {
                        "solver": "highs",
                        "method": {"name": "milp-tight", "steps": ["tighten bounds", "solve MILP", "verify"]},
                    }
                ],
            )
            pid = plan["selected_prediction_id"]
            self.assertIsNotNone(pid)

            ws = Path(self.home) / "ws"
            ws.mkdir(parents=True, exist_ok=True)
            code = ws / "solve.py"
            code.write_text("# first attempt\n", encoding="utf-8")

            # Attempt 1: fails -> consumes initial Execute
            rec1 = h.execute(
                task,
                prediction_id=pid,
                code_path=str(code),
                workspace=str(ws),
                episode_id="E-e2e",
                used_entry_ids=[f"{entry.entry_id}@1"],
            )
            self.assertEqual(rec1.quality["status"], "error")
            h.record(rec1)

            # Attempt 2: local technical repair reusing same P with repair_note
            code.write_text("# repaired attempt\n", encoding="utf-8")
            rec2 = h.execute(
                task,
                prediction_id=pid,
                code_path=str(code),
                workspace=str(ws),
                episode_id="E-e2e",
                repair_note="fix variable key indexing",
                used_entry_ids=[f"{entry.entry_id}@1"],
            )
            self.assertEqual(rec2.quality["status"], "optimal")
            self.assertIn("interface_capability", rec2.execution_features)

            # Check-task with auto-bound evidence_refs
            chk = h.check_task_result(
                rec2.execution_id,
                check={
                    "recompute_objective": {"coefficients": {"x": 3.0, "y": 2.0}},
                    "g_attribution": {
                        "method_fidelity": "faithful",
                        "failure_source": "unknown",
                        "acceptance_scope": "original_task",
                        "acceptance_id": "b83-orig/v1",
                        "source": "agent review",
                        "assessment": "Matches task objective and constraints.",
                    },
                },
            )
            self.assertEqual(chk["report"]["state"], "passed")
            h.record(rec2)
            h.report_action("finish_task", task, "E-e2e")
            closed = h.close_episode(
                "b83-e2e",
                "E-e2e",
                terminal_state="completed",
                effect_attributions=[
                    {
                        "entry_id": entry.entry_id,
                        "execution_id": rec2.execution_id,
                        "verdict": "helped",
                        "note": "tightened formulation solved cleanly",
                    }
                ],
            )
            self.assertEqual(len(closed["effect_attributions"]), 1)
            self.assertEqual(closed["effect_attributions"][0]["verdict"], "helped")
            # rec2 was attributed; rec1 (failed attempt) remains legally skipped
            judgements = {
                j["execution_id"]: j["judged"]
                for j in closed["entry_usage"]["entries"][0]["versions"][0]["judgements"]
            }
            self.assertTrue(judgements[rec2.execution_id])
            self.assertFalse(judgements[rec1.execution_id])
            self.assertEqual(closed["entry_usage"]["effect_review"]["status"], "optional_pending")

        # Frozen mode: prevents utility attribution/library writes while
        # allowing read-only inspection & capability lookup.
        from or_harness.world_model.hplus import mode as hplus_mode, configure as configure_hplus_mode
        h_frozen = ORHarness(self.home, executor=_FakeExecutor())
        self.addCleanup(h_frozen.close)
        configure_hplus_mode(h_frozen, "frozen")
        self.assertEqual(hplus_mode(h_frozen), "frozen")
        self.assertIn("verified_capabilities", h_frozen.doctor())
        self.assertGreaterEqual(h_frozen.bank.count(), 2)
        with self.assertRaisesRegex(ValueError, "frozen"):
            h_frozen.close_episode(
                "b83-e2e",
                "E-e2e",
                terminal_state="completed",
                effect_attributions=[{"entry_id": entry.entry_id, "verdict": "helped"}],
            )

    def test_empty_bank_init_accumulation_and_multi_worker_isolation(self):
        # Empty bank initializes cleanly and supports parallel isolated worker homes
        with tempfile.TemporaryDirectory() as root:
            homes = [Path(root) / f"worker_{i}" for i in range(2)]
            for idx, worker_home in enumerate(homes):
                h = ORHarness(str(worker_home), executor=_FakeExecutor())
                try:
                    self.assertEqual(h.bank.count(), 0)
                    self.assertEqual(h.sbank.count(), 0)
                    entry = self._seed_rule(h)
                    self.assertEqual(h.sbank.count(), 1)
                    self.assertEqual(h.sbank.get(entry.entry_id).entry_id, entry.entry_id)
                    # Verify CLI profile works on fresh empty/accumulating home
                    buf = io.StringIO()
                    task_json = json.dumps({
                        "task_id": f"w-{idx}",
                        "family": "allocation",
                        "text": "Allocate units.",
                    })
                    with redirect_stdout(buf):
                        rc = cli_main(["--home", str(worker_home), "profile", "--task", task_json])
                    self.assertEqual(rc, 0)
                    out = json.loads(buf.getvalue())
                    self.assertIn("verified_capabilities", out["result"]["environment"])
                finally:
                    h.close()


class TestBuild83FinalPolish(HarnessTestCase):
    """Production-chain regressions for R completeness, solver capability reuse, and host wall-clock."""

    def setUp(self):
        super().setUp()
        self.task = {
            "task_id": "b83-polish",
            "family": "allocation",
            "text": "Maximize 3*x + 2*y subject to x + y <= 4, x, y >= 0 integers.",
        }
        self.two_candidates = [
            {
                "solver": "highs",
                "method": {"name": "milp-direct", "steps": ["formulate MILP", "solve", "verify"]},
                "config": {"time_limit_s": 10},
            },
            {
                "solver": "pulp",
                "method": {"name": "pulp-cbc", "steps": ["formulate PuLP", "solve", "verify"]},
                "config": {"time_limit_s": 10},
            },
        ]

    # --- Section 2 & 5: R completeness & candidate selection ---

    def test_ungrounded_timeout_without_host_clock_is_excluded_from_scoring(self):
        # Even if WM emits a high timeout probability (0.95) when host_wall_clock
        # is ABSENT, parser + r_signal + planner MUST exclude timeout from U!
        def emit_ungrounded(body, wire):
            is_schema = (body.get("response_format") or {}).get("type") == "json_schema"
            rows = []
            for i, r in enumerate(wire["candidates"]):
                row = _faithful_payload(0.80, include_timeout=True)
                # Candidate 0 gets a huge ungrounded timeout=0.95; impl=0.05, env=0.02
                # Candidate 1 gets ungrounded timeout=0.01; impl=0.25, env=0.02
                # If ungrounded timeout were mistakenly scored, candidate 1 would win!
                # With timeout excluded, candidate 0 has R=0.05 < candidate 1 R=0.25 -> candidate 0 wins!
                row["risk"]["events"][0]["probability"] = 0.05 if i == 0 else 0.25
                row["risk"]["events"][2]["probability"] = 0.95 if i == 0 else 0.01
                row["candidate_digest"] = r["candidate_digest"]
                if not is_schema:
                    row["candidate_id"] = r["candidate_id"]
                rows.append((r["candidate_id"], row))
            return {"predictions": dict(rows)} if is_schema else {"predictions": [r for _, r in rows]}

        for fmt in ("json_schema", "json_object"):
            with self.subTest(response_format=fmt), patch.dict(
                os.environ,
                {
                    "OR_WM_RESPONSE_FORMAT": fmt,
                    "OR_HARNESS_WM_PREDICTION_MODE": "joint",
                    "OR_EMBEDDING_BACKEND": "none",
                    "OR_HOST_WALL_CLOCK": "",
                    "OR_HOST_WALL_CLOCK_FILE": "",
                },
            ):
                provider = _ScriptedHttpProvider(payload_fn=emit_ungrounded)
                h = ORHarness(self.home, world_model=provider)
                try:
                    plan = h.plan_next(
                        {**self.task, "task_id": f"ungrounded-{fmt}"},
                        "E1",
                        candidates=self.two_candidates,
                    )
                    preds = [h.get_strategy_outcome_prediction(c["prediction_id"]) for c in plan["candidates"]]
                finally:
                    h.close()
                # Candidate 0 wins because ungrounded timeout=0.95 was stripped!
                self.assertEqual(plan["selected_prediction_id"], preds[0].prediction_id)
                basis = plan["selected_score"]["scoring_basis"]
                self.assertEqual(basis["risk_events"], ["implementation_failure", "environment_failure"])
                self.assertNotIn("timeout", basis["risk_events"])
                self.assertAlmostEqual(plan["selected_score"]["risk_effective"], 0.05)
                self.assertEqual(plan["risk_completeness"]["status"], "complete")
                self.assertFalse(plan["risk_completeness"]["degraded"])
                self.assertIn(preds[0].prediction_id, plan["risk_completeness"]["ungrounded_excluded_by_prediction"])
                # Audit preserves raw reported timeout=0.95 while event.probability is None
                rc0 = preds[0].trace.model_info["risk_completeness"]
                self.assertAlmostEqual(rc0["ungrounded_events"]["timeout"]["reported_probability"], 0.95)
                timeout_ev = next(e for e in preds[0].risk.events if e.event == "timeout")
                self.assertIsNone(timeout_ev.probability)

    def test_with_host_clock_all_three_r_events_enter_scoring(self):
        clock = {
            "scope": "host_solve_round",
            "source": "host_runner",
            "candidate_deadline_at": time.time() + 120.0,
            "task_deadline_at": time.time() + 600.0,
            "close_reserve_s": 20.0,
        }

        def emit_three(body, wire):
            rows = {}
            for i, r in enumerate(wire["candidates"]):
                row = _faithful_payload(0.80, include_timeout=True)
                # Candidate 0 has high real timeout=0.60; Candidate 1 has timeout=0.05 -> Candidate 1 wins!
                row["risk"]["events"][2]["probability"] = 0.60 if i == 0 else 0.05
                row["candidate_digest"] = r["candidate_digest"]
                rows[r["candidate_id"]] = row
            return {"predictions": rows}

        with patch.dict(
            os.environ,
            {"OR_WM_RESPONSE_FORMAT": "json_schema", "OR_EMBEDDING_BACKEND": "none"},
        ):
            provider = _ScriptedHttpProvider(payload_fn=emit_three)
            h = ORHarness(self.home, world_model=provider)
            try:
                plan = h.plan_next(self.task, "E-clock-3r", candidates=self.two_candidates, wall_clock=clock)
                preds = [h.get_strategy_outcome_prediction(c["prediction_id"]) for c in plan["candidates"]]
            finally:
                h.close()
        self.assertEqual(plan["selected_prediction_id"], preds[1].prediction_id)
        basis = plan["selected_score"]["scoring_basis"]
        self.assertEqual(basis["risk_events"], ["implementation_failure", "timeout", "environment_failure"])
        self.assertEqual(plan["risk_completeness"]["status"], "complete")
        self.assertFalse(plan["risk_completeness"]["degraded"])

    def test_single_candidate_omits_required_r_event_triggers_bounded_repair_then_degrades_on_failure(self):
        # Case A: repair succeeds within budget (max_model_calls=2) -> status="complete", 2 total calls
        call_num = {"n": 0}

        def fix_on_second(body, wire):
            call_num["n"] += 1
            rows = {}
            for i, r in enumerate(wire["candidates"]):
                row = _faithful_payload(0.80 - 0.02 * i, include_timeout=False)
                if call_num["n"] == 1 and i == 1:
                    # Candidate 1 illegally omits environment_failure on call 1
                    row["risk"]["events"][1].pop("probability")
                row["candidate_digest"] = r["candidate_digest"]
                rows[r["candidate_id"]] = row
            return {"predictions": rows}

        with patch.dict(
            os.environ,
            {"OR_WM_RESPONSE_FORMAT": "json_schema", "OR_EMBEDDING_BACKEND": "none"},
        ):
            provider = _ScriptedHttpProvider(payload_fn=fix_on_second)
            h = ORHarness(self.home, world_model=provider)
            try:
                plan_fixed = h.plan_next(
                    {**self.task, "task_id": "r-repair-ok"},
                    "E1",
                    candidates=self.two_candidates,
                    limits={"max_model_calls": 2},
                )
            finally:
                h.close()
        self.assertEqual(plan_fixed["model_calls_made"], 2)
        self.assertEqual(plan_fixed["risk_completeness"]["status"], "complete")
        self.assertFalse(plan_fixed["risk_completeness"]["degraded"])
        self.assertTrue(plan_fixed["risk_completeness"]["repair"]["attempted"])
        self.assertTrue(plan_fixed["risk_completeness"]["repair"]["succeeded"])
        # Verify repair call carried targeted repair_notice without changing D.2-G system prompt
        self.assertEqual(
            hashlib.sha256(provider.bodies[1]["messages"][0]["content"].encode("utf-8")).hexdigest(),
            EXPECTED_D2G_RAW_SHA256,
        )
        req2 = json.loads(provider.bodies[1]["messages"][1]["content"])
        self.assertIn("repair_notice", req2["risk_convention"]["probability_policy"])

        # Case B: repair fails (WM keeps omitting environment_failure) -> AT MOST 1 repair call,
        # original valid G/C/R preserved, explicit degradation recorded, NO zero-fill, NO penalty!
        def always_omit_env_on_cand1(body, wire):
            rows = {}
            for i, r in enumerate(wire["candidates"]):
                row = _faithful_payload(0.80 - 0.05 * i, include_timeout=False)
                if i == 1:
                    row["risk"]["events"][1].pop("probability")
                row["candidate_digest"] = r["candidate_digest"]
                rows[r["candidate_id"]] = row
            return {"predictions": rows}

        with patch.dict(
            os.environ,
            {"OR_WM_RESPONSE_FORMAT": "json_schema", "OR_EMBEDDING_BACKEND": "none"},
        ):
            provider_fail = _ScriptedHttpProvider(payload_fn=always_omit_env_on_cand1)
            h = ORHarness(self.home, world_model=provider_fail)
            try:
                plan_deg = h.plan_next(
                    {**self.task, "task_id": "r-repair-fail"},
                    "E1",
                    candidates=self.two_candidates,
                    limits={"max_model_calls": 5},  # even with budget=5, at most 1 repair call!
                )
            finally:
                h.close()
        # 1 initial + 1 targeted repair = 2 calls total (no infinite retries!)
        self.assertEqual(plan_deg["model_calls_made"], 2)
        self.assertIsNotNone(plan_deg["selected_prediction_id"])
        rc = plan_deg["risk_completeness"]
        self.assertEqual(rc["status"], "degraded_incomplete_r")
        self.assertTrue(rc["degraded"])
        self.assertTrue(rc["repair"]["attempted"])
        self.assertFalse(rc["repair"]["succeeded"])
        self.assertEqual(rc["dropped_required_events"], ["environment_failure"])
        self.assertEqual(rc["common_events_used"], ["implementation_failure"])
        self.assertIn("environment_failure", rc["degradation_reason"])
        # Scoring basis must NOT silently appear complete
        sb = plan_deg["selected_score"]["scoring_basis"]
        self.assertTrue(sb["partial"])
        self.assertTrue(sb["risk_completeness"]["degraded"])
        self.assertIn("R degraded", plan_deg["suggestion_basis"])

        # Case C: single-candidate independent mode with missing implementation_failure & max_model_calls=1
        def single_omit_impl(body, wire):
            row = _faithful_payload(0.80, include_timeout=False)
            row["risk"]["events"][0].pop("probability")
            return row

        with patch.dict(
            os.environ,
            {
                "OR_WM_RESPONSE_FORMAT": "json_object",
                "OR_HARNESS_WM_PREDICTION_MODE": "independent",
                "OR_EMBEDDING_BACKEND": "none",
            },
        ):
            provider_ind = _ScriptedHttpProvider(payload_fn=single_omit_impl)
            h = ORHarness(self.home, world_model=provider_ind)
            try:
                plan_ind = h.plan_next(
                    {**self.task, "task_id": "r-ind-deg"},
                    "E1",
                    candidates=self.two_candidates[:1],
                    limits={"max_model_calls": 1},
                )
            finally:
                h.close()
        self.assertEqual(plan_ind["model_calls_made"], 1)
        self.assertEqual(plan_ind["status"], "ok")  # budget-skipped optional repair must not truncate valid plan
        self.assertTrue(plan_ind["risk_completeness"]["degraded"])
        self.assertFalse(plan_ind["risk_completeness"]["repair"]["attempted"])
        self.assertEqual(plan_ind["risk_completeness"]["common_events_used"], ["environment_failure"])

    def test_legacy_prediction_without_risk_completeness_scores_normally(self):
        from or_harness.world_model.contracts import (
            BaselineStatement,
            BenefitEstimate,
            PredictionTrace,
            RiskEvent,
            RiskStatement,
            StrategyOutcomePrediction,
        )
        from or_harness.world_model.planner import PlanLimits, score_strategy_outcome_predictions

        legacy = StrategyOutcomePrediction(
            candidate=CandidateRef(action_type="execute_strategy", strategy_id="old-s", solver="highs"),
            status="valid",
            benefit=BenefitEstimate(
                kind="effective_completion",
                metric=FAITHFUL_G_CONVENTION["metric"],
                unit="probability",
                value=0.75,
                baseline=BaselineStatement(kind="unknown"),
                observation_rule_version=FAITHFUL_G_OBSERVATION_VERSION,
            ),
            risk=RiskStatement(events=[RiskEvent(event="implementation_failure", probability=0.1)]),
            trace=PredictionTrace(
                prediction_kind="strategy_outcome",
                model_info={},  # legacy record: no risk_completeness, no scoring_rule_version
            ),
        )
        scores = score_strategy_outcome_predictions([legacy], PlanLimits())
        self.assertEqual(len(scores), 1)
        self.assertIsNotNone(scores[0].utility)
        self.assertAlmostEqual(scores[0].risk_effective, 0.1)
        self.assertEqual(scores[0].scoring_basis["risk_completeness"]["status"], "legacy_untracked")
        self.assertFalse(scores[0].scoring_basis["risk_completeness"]["degraded"])

    # --- Section 3 & 5: Solver capability reuse, backend/isolation/interpreter/license/legacy/frozen ---

    def test_solver_capability_full_matrix_backends_isolation_interpreter_license_recovery_and_legacy(self):
        h = ORHarness(self.home, executor=_FakeExecutor())
        self.addCleanup(h.close)
        solvers_v1 = [
            Availability("pyomo", "milp", "pyomo", True, "ok", package_version="6.7.0"),
            Availability("gurobi", "milp", "gurobipy", True, "ok", package_version="11.0.0"),
        ]
        caps_iso_a = {
            "isolation": {"backend": "linux-user-mount-net-namespaces+seccomp", "available": True},
            "limits": {"address_space_bytes": 2 * 1024**3, "file_bytes": 64 * 1024**2, "blas_omp_threads_default": 1},
        }
        caps_iso_b = {
            "isolation": {"backend": "linux-user-mount-net-namespaces+seccomp", "available": False},
            "limits": {"address_space_bytes": 2 * 1024**3, "file_bytes": 64 * 1024**2, "blas_omp_threads_default": 1},
        }
        py_a = "/opt/conda/envs/or-a/bin/python"
        py_b = "/opt/conda/envs/or-b/bin/python"

        # 1. Pyomo clean execution with backend highs@1.7.0
        sig_pyomo = environment_signature(
            "pyomo", executor_caps=caps_iso_a, solvers=solvers_v1,
            backend_solver="highs", backend_version="1.7.0",
            python_executable=py_a, python_version="3.11.8",
        )
        rec_pyomo = ExecutionRecord(
            execution_id="ex_pyomo_1",
            task_id="t1",
            strategy_id="s1",
            profile_snapshot=ProblemProfile(problem_id="t1", family="allocation"),
            solver={"name": "pyomo", "backend": "highs", "backend_version": "1.7.0"},
            quality={"status": "optimal", "feasible": True, "objective": 1.0},
            execution_features={
                "executed": True,
                "interface_capability": {**sig_pyomo, "observed_config_keys": ["time_limit_s"]},
                "technical_outcome": {"label": 0},
            },
            created_at=100.0,
        )
        h.bank.append(rec_pyomo)

        # Same env + same backend highs@1.7.0 -> verified_current_env
        same = verified_solver_capabilities(
            h.bank, solvers=solvers_v1, executor_caps=caps_iso_a,
            backend_solvers={"pyomo": ("highs", "1.7.0")},
            python_executable=py_a, python_version="3.11.8",
        )
        self.assertEqual(same["pyomo"]["status"], "verified_current_env")
        self.assertFalse(same["pyomo"]["probe_needed"])
        self.assertTrue(same["pyomo"]["backend_dependent"])
        self.assertEqual(same["pyomo"]["verified_backends"], ["highs@1.7.0"])
        # Three capability levels: module=True, interface_backend=True, specific_api ALWAYS False
        self.assertTrue(same["pyomo"]["capability_levels"]["module_present"])
        self.assertTrue(same["pyomo"]["capability_levels"]["interface_backend_verified"])
        self.assertFalse(same["pyomo"]["capability_levels"]["specific_api_verified"])
        self.assertIn("never proof", same["pyomo"]["observed_config_keys_note"])

        # 2. Different backend solver (pyomo + glpk) -> stale_env_changed (never reuses highs!)
        diff_backend = verified_solver_capabilities(
            h.bank, solvers=solvers_v1, executor_caps=caps_iso_a,
            backend_solvers={"pyomo": ("glpk", "5.0")},
            python_executable=py_a, python_version="3.11.8",
        )
        self.assertEqual(diff_backend["pyomo"]["status"], "stale_env_changed")
        self.assertTrue(diff_backend["pyomo"]["probe_needed"])

        # 3. Same backend solver, upgraded backend version (highs@1.8.0) -> stale_env_changed
        diff_bver = verified_solver_capabilities(
            h.bank, solvers=solvers_v1, executor_caps=caps_iso_a,
            backend_solvers={"pyomo": ("highs", "1.8.0")},
            python_executable=py_a, python_version="3.11.8",
        )
        self.assertEqual(diff_bver["pyomo"]["status"], "stale_env_changed")
        self.assertTrue(diff_bver["pyomo"]["probe_needed"])

        # 4. Python interpreter path changed -> stale_env_changed
        diff_py = verified_solver_capabilities(
            h.bank, solvers=solvers_v1, executor_caps=caps_iso_a,
            backend_solvers={"pyomo": ("highs", "1.7.0")},
            python_executable=py_b, python_version="3.11.8",
        )
        self.assertEqual(diff_py["pyomo"]["status"], "stale_env_changed")
        self.assertTrue(diff_py["pyomo"]["probe_needed"])

        # 5. Isolation environment changed (real nested isolation dict!) -> stale_env_changed
        diff_iso = verified_solver_capabilities(
            h.bank, solvers=solvers_v1, executor_caps=caps_iso_b,
            backend_solvers={"pyomo": ("highs", "1.7.0")},
            python_executable=py_a, python_version="3.11.8",
        )
        self.assertEqual(diff_iso["pyomo"]["status"], "stale_env_changed")
        self.assertTrue(diff_iso["pyomo"]["probe_needed"])

        # 6. License failure blocks reuse, and subsequent clean run after fix restores it!
        sig_gurobi = environment_signature(
            "gurobi", executor_caps=caps_iso_a, solvers=solvers_v1,
            python_executable=py_a, python_version="3.11.8",
        )
        rec_g_ok1 = ExecutionRecord(
            execution_id="ex_g_1", task_id="tg1", strategy_id="sg",
            profile_snapshot=ProblemProfile(problem_id="tg1", family="allocation"),
            solver={"name": "gurobi"}, quality={"status": "optimal", "feasible": True},
            execution_features={"executed": True, "interface_capability": sig_gurobi, "technical_outcome": {"label": 0}},
            created_at=100.0,
        )
        rec_g_lic_fail = ExecutionRecord(
            execution_id="ex_g_2", task_id="tg2", strategy_id="sg",
            profile_snapshot=ProblemProfile(problem_id="tg2", family="allocation"),
            solver={"name": "gurobi"}, quality={"status": "error", "feasible": False},
            failures=[FailureRecord(attempt=1, error="GurobiError: No valid license found", error_class="environment")],
            execution_features={
                "executed": True,
                "interface_capability": sig_gurobi,
                "technical_outcome": {"label": 1, "failure_cause": "environment_unavailable"},
            },
            created_at=200.0,
        )
        h.bank.append(rec_g_ok1)
        h.bank.append(rec_g_lic_fail)
        blocked = verified_solver_capabilities(
            h.bank, solvers=solvers_v1, executor_caps=caps_iso_a,
            python_executable=py_a, python_version="3.11.8",
        )
        self.assertEqual(blocked["gurobi"]["status"], "blocked_current_env")
        self.assertEqual(blocked["gurobi"]["runtime_license_status"], "blocked_license")
        self.assertTrue(blocked["gurobi"]["probe_needed"])

        # License restored -> newer clean execution recovers verified_current_env
        rec_g_ok2 = ExecutionRecord(
            execution_id="ex_g_3", task_id="tg3", strategy_id="sg",
            profile_snapshot=ProblemProfile(problem_id="tg3", family="allocation"),
            solver={"name": "gurobi"}, quality={"status": "optimal", "feasible": True},
            execution_features={"executed": True, "interface_capability": sig_gurobi, "technical_outcome": {"label": 0}},
            created_at=300.0,
        )
        h.bank.append(rec_g_ok2)
        recovered = verified_solver_capabilities(
            h.bank, solvers=solvers_v1, executor_caps=caps_iso_a,
            python_executable=py_a, python_version="3.11.8",
        )
        self.assertEqual(recovered["gurobi"]["status"], "verified_current_env")
        self.assertEqual(recovered["gurobi"]["runtime_license_status"], "confirmed_usable")
        self.assertFalse(recovered["gurobi"]["probe_needed"])

        # 7. Legacy record lacking environment fingerprint -> unconfirmed_env (NEVER verified_current_env)
        rec_legacy = ExecutionRecord(
            execution_id="ex_scip_old", task_id="ts1", strategy_id="ss",
            profile_snapshot=ProblemProfile(problem_id="ts1", family="allocation"),
            solver={"name": "scip"}, quality={"status": "optimal", "feasible": True},
            execution_features={"executed": True},
            created_at=50.0,
        )
        h.bank.append(rec_legacy)
        legacy_view = verified_solver_capabilities(
            h.bank, solvers=solvers_v1, executor_caps=caps_iso_a,
            python_executable=py_a, python_version="3.11.8",
        )
        # 8. Real memory_freeze read-only capability reuse via SQLite frozen_memory_executions join
        from or_harness.strategy.memory_freeze import activate as activate_memory_freeze
        h_freeze = ORHarness(self.home, executor=_FakeExecutor())
        self.addCleanup(h_freeze.close)
        activate_memory_freeze(h_freeze.store)
        # Re-open a fresh handle so store.memory_freeze is read at startup
        h_frozen_reader = ORHarness(self.home, executor=_FakeExecutor())
        self.addCleanup(h_frozen_reader.close)
        self.assertTrue(bool(h_frozen_reader.store.memory_freeze))
        frozen_caps = verified_solver_capabilities(
            h_frozen_reader.bank, solvers=solvers_v1, executor_caps=caps_iso_a,
            backend_solvers={"pyomo": ("highs", "1.7.0")},
            python_executable=py_a, python_version="3.11.8",
        )
        self.assertEqual(frozen_caps["pyomo"]["status"], "verified_current_env")
        self.assertEqual(frozen_caps["gurobi"]["status"], "verified_current_env")
        self.assertEqual(frozen_caps["scip"]["status"], "unconfirmed_env")

    # --- Section 4 & 5: Host wall-clock replanning, resume, multi-worker & post-timeout ---

    def test_host_wall_clock_replan_decrease_resume_preservation_multiworker_and_interrupt_revocation(self):
        from or_harness.world_model.host_interrupts import record_candidate_interrupt, resolve_raw_host_wall_clock

        # 1. Identical OR_HOST_WALL_CLOCK & OR_HOST_WALL_CLOCK_FILE without explicit source do NOT falsely conflict
        t_deadline = time.time() + 300.0
        shared_clock = {"scope": "task_remaining", "task_deadline_at": t_deadline, "close_reserve_s": 10.0, "task_id": "t-wc"}
        clock_file = Path(self.home) / "wc_same.json"
        clock_file.write_text(json.dumps(shared_clock), encoding="utf-8")
        with patch.dict(
            os.environ,
            {"OR_HOST_WALL_CLOCK": json.dumps(shared_clock), "OR_HOST_WALL_CLOCK_FILE": str(clock_file)},
        ):
            resolved = resolve_raw_host_wall_clock(task_id="t-wc")
        self.assertEqual(resolved["task_deadline_at"], t_deadline)

        # 2. Multi-worker cross-task isolation: declaring task_id="worker-A" fails closed on "worker-B"
        with patch.dict(
            os.environ,
            {"OR_HOST_WALL_CLOCK": json.dumps(shared_clock), "OR_HOST_WALL_CLOCK_FILE": ""},
        ):
            with self.assertRaisesRegex(ValueError, "cross-task"):
                resolve_raw_host_wall_clock(task_id="other-worker-task")

        # 3. Replanning from same original deadline strictly decreases remaining time
        with patch.dict(
            os.environ,
            {"OR_WM_RESPONSE_FORMAT": "json_schema", "OR_EMBEDDING_BACKEND": "none",
             "OR_HOST_WALL_CLOCK": "", "OR_HOST_WALL_CLOCK_FILE": ""},
        ):
            provider = _ScriptedHttpProvider()
            h = ORHarness(self.home, world_model=provider, executor=_FakeExecutor())
            self.addCleanup(h.close)
            fixed_clock = {
                "scope": "task_remaining",
                "source": "host_runner",
                "task_id": "wc-replan",
                "episode_id": "E1",
                "task_deadline_at": time.time() + 100.0,
                "close_reserve_s": 10.0,
            }
            task = {**self.task, "task_id": "wc-replan"}
            plan1 = h.plan_next(task, "E1", candidates=self.two_candidates[:1], wall_clock=fixed_clock)
            wc1 = json.loads(provider.bodies[-1]["messages"][1]["content"])["prediction_context"]["execution_constraints"]["host_wall_clock"]
            time.sleep(0.06)
            # Resume must preserve original deadline and reject an attempt to extend task_deadline_at
            resumed = h.plan_next(task, "E1", resume="latest")
            self.assertTrue(resumed["authorization"]["allowed"])
            self.assertAlmostEqual(resumed["host_wall_clock"]["task_deadline_at"], fixed_clock["task_deadline_at"])
            self.assertLess(resumed["host_wall_clock"]["candidate_wall_s"], wc1["candidate_wall_s"])
            with self.assertRaisesRegex(ValueError, "cannot reset or extend"):
                h.plan_next(
                    task, "E1", resume="latest",
                    wall_clock={**fixed_clock, "task_deadline_at": fixed_clock["task_deadline_at"] + 600.0},
                )
            # Replan with same fixed deadline shows strictly reduced remaining time
            plan2 = h.plan_next(task, "E1", candidates=self.two_candidates[1:], wall_clock=fixed_clock)
            wc2 = json.loads(provider.bodies[-1]["messages"][1]["content"])["prediction_context"]["execution_constraints"]["host_wall_clock"]
            self.assertLess(wc2["candidate_wall_s"], wc1["candidate_wall_s"])

            # 4. Host-forced timeout revokes original candidate; replanning rejects same candidate, allows different candidate
            now = time.time()
            int_res = record_candidate_interrupt(
                h, "wc-replan", "E1",
                interrupt_id="int-b83-1",
                reason="host candidate wall-clock exceeded",
                report={
                    "process_stopped": True,
                    "occurred_at": now + 0.01,
                    "stopped_at": now + 0.02,
                    "elapsed_s": 120.0,
                    "cause": "wall_clock_timeout",
                    "phase": "execution",
                    "host_round": 1,
                    "wall_budget_s": 120.0,
                    "budget_scope": "candidate",
                    "observer": "host_runner",
                    "evidence_refs": ["host_log:round1"],
                },
            )
            self.assertTrue(int_res["candidate_terminated"])
            # Original candidate (candidate[1], pulp-cbc) cannot be authorized again
            blocked_replan = h.plan_next(task, "E1", candidates=self.two_candidates[1:], wall_clock=fixed_clock)
            self.assertEqual(blocked_replan["status"], "no_candidates")
            self.assertIsNone(blocked_replan["selected_prediction_id"])
            # Executing the terminated prediction directly also raises
            ws = Path(self.home) / "ws_int"
            ws.mkdir(parents=True, exist_ok=True)
            script = ws / "solve.py"
            script.write_text("# stopped\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "terminated|window has ended"):
                h.execute(task, prediction_id=plan2["selected_prediction_id"], code_path=str(script), workspace=str(ws), episode_id="E1")

        # 5. Resume after deadline expiration revokes execution authorization
        with patch.dict(
            os.environ,
            {"OR_WM_RESPONSE_FORMAT": "json_schema", "OR_EMBEDDING_BACKEND": "none"},
        ):
            provider_exp = _ScriptedHttpProvider()
            h_exp = ORHarness(self.home, world_model=provider_exp, executor=_FakeExecutor())
            self.addCleanup(h_exp.close)
            short_clock = {
                "scope": "candidate",
                "source": "host_runner",
                "candidate_deadline_at": time.time() + 0.15,
            }
            task_exp = {**self.task, "task_id": "wc-expire"}
            p_exp = h_exp.plan_next(task_exp, "E1", candidates=self.two_candidates[:1], wall_clock=short_clock)
            self.assertIsNotNone(p_exp["selected_prediction_id"])
            time.sleep(0.25)
            resumed_exp = h_exp.plan_next(task_exp, "E1", resume="latest")
            self.assertFalse(resumed_exp["authorization"]["allowed"])
            self.assertIn("expired", resumed_exp["authorization"]["reason"])


if __name__ == "__main__":
    unittest.main()
