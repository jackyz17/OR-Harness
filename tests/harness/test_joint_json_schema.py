"""Native grammar transport, strict replies and unchanged candidate semantics.

No endpoint is contacted. Run with a Python containing jsonschema for the
independent Draft7 checks (the repository's runtime remains stdlib-only).
"""
import copy
import io
import json
import os
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from helpers import HarnessTestCase
from test_build73_joint import content
from or_harness.api import ORHarness
from or_harness.world_model.conditions import digest
from or_harness.world_model.contracts import CandidateRef, FAITHFUL_G_CONVENTION
from or_harness.world_model.provider import HttpChatProvider, _take_final_answer
from or_harness.world_model.joint_schema import (
    JOINT_KEYED_WIRE_VERSION, joint_response_schema, keyed_payload_to_array,
    prepare_keyed_request, strict_json_loads, validate_schema_value,
)
from or_harness.world_model.strategy_prediction import (
    JOINT_OUTPUT_FORMAT_INSTRUCTIONS, JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT,
    build_joint_strategy_outcome_request, system_prompt_for_request,
    parse_strategy_outcome_payload,
)
from or_harness.world_model.request_budget import measure_request, strip_request_diagnostics
from or_harness.world_model.execution_policy import selected_attempts

try:
    import jsonschema
except ImportError:
    jsonschema = None


def invalid_hplus_mutations():
    return [
        ("missing", lambda row: row.pop("capability_gain")),
        ("null", lambda row: row.update(capability_gain=None)),
        ("no_decision", lambda row: row.update(capability_gain={"assessment": "insufficient_basis"})),
        *[(repr(value), lambda row, value=value: row.update(capability_gain={"decision": value}))
          for value in (None, True, False, "0", "1", 2, -1, .5)],
    ]


class MockHttp(HttpChatProvider):
    def __init__(self, **kwargs):
        super().__init__("https://synthetic.invalid/v1", "Qwen3.8-27B", "private-key-sentinel",
                         timeout_s=360, max_output_tokens=12288, **kwargs)
        self.requests, self.bodies, self.results = [], [], []
        self.mutate = None
        self.raw_content = None
        self.error = None
        self.finish_reason = "stop"
        self.last_body_bytes = None

    def response(self, req, **kwargs):
        self.last_body_bytes = req.data
        body = json.loads(req.data)
        self.bodies.append(body)
        if self.error:
            raise self.error
        request = json.loads(body["messages"][1]["content"])
        if "candidates" in request:
            rows = [{"candidate_id": r["candidate_id"], "candidate_digest": r["candidate_digest"],
                     **content(r["benefit_convention"], .7 + i / 100)} for i, r in enumerate(request["candidates"])]
            if (body.get("response_format") or {}).get("type") == "json_schema":
                payload = {"predictions": {r["candidate_id"]: {k: v for k, v in r.items() if k != "candidate_id"}
                                           for r in reversed(rows)}}
            else:
                payload = {"predictions": list(reversed(rows))}
        else:
            payload = {}
        if self.mutate:
            self.mutate(payload)
        raw = self.raw_content(payload) if self.raw_content else json.dumps(payload)
        return json.dumps({"choices": [{"finish_reason": self.finish_reason, "message": {"content": raw}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50,
                      "completion_tokens_details": {"reasoning_tokens": 20}}}).encode()

    def predict(self, request, timeout_s=None):
        self.requests.append(copy.deepcopy(request))
        with patch("or_harness.deadline_http.read_url", side_effect=self.response):
            result = super().predict(request, timeout_s)
        self.results.append(result)
        return result


class SchemaCase(HarnessTestCase):
    def setUp(self):
        super().setUp()
        env = patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "json_schema", "OR_WM_NO_RESPONSE_FORMAT": "",
            "OR_WM_ENABLE_THINKING": "1", "OR_WM_THINKING_TOKEN_BUDGET": "2048",
            "OR_HARNESS_WM_PREDICTION_MODE": "joint", "OR_HARNESS_WM_INDEPENDENT_FALLBACK": "0",
            "OR_EMBEDDING_BACKEND": "none", "OR_WM_DUMP_FAILED_RESPONSE": "0"})
        env.start()
        self.addCleanup(env.stop)
        self.provider = MockHttp()
        self.h = ORHarness(self.home, world_model=self.provider)
        self.addCleanup(self.h.close)
        self.task = {"task_id": "schema", "family": "allocation", "text": "Allocate one integer unit."}

    def candidates(self, n):
        return [{"solver": "python", "method": {"name": "method-" + str(i), "steps": ["model", "solve", "verify"]},
                 "config": {"variant": i}} for i in range(n)]

    def plan(self, n=3, **limits):
        result = self.h.plan_next(self.task, "E", candidates=self.candidates(n),
            limits={"max_root_candidates": max(3, n), "max_model_calls": 1, **limits})
        predictions = [self.h.strategy_predictions.get(r["prediction_id"]) for r in result["candidates"]]
        return result, predictions


class TestSchemaConfiguration(SchemaCase):
    def test_unset_and_explicit_object_keep_array_wire_and_original_generation_settings(self):
        for value in ("", "json_object"):
            with self.subTest(value=value), patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": value}):
                provider = MockHttp()
                raw = {"prediction_protocol": "wm-so-joint/1", "candidates": [
                    {"candidate_id": "x", "candidate_digest": "digest", "benefit_convention": FAITHFUL_G_CONVENTION}]}
                result = provider.predict(raw)
                body = provider.bodies[0]
                self.assertEqual(body["response_format"], {"type": "json_object"})
                self.assertEqual(body["messages"][0]["content"], JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT)
                self.assertNotIn("response_wire_format", json.loads(body["messages"][1]["content"]))
                self.assertIsInstance(result["payload"]["predictions"], list)
                self.assertEqual((body["model"], body["max_tokens"], body["temperature"]), ("Qwen3.8-27B", 12288, .2))
                self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
                self.assertEqual(body["thinking_token_budget"], 2048)

    def test_opt_out_and_invalid_or_conflicting_settings_fail_explicitly(self):
        with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "", "OR_WM_NO_RESPONSE_FORMAT": "1"}):
            provider = MockHttp()
            provider.predict({"prediction_protocol": "wm-so/1"})
            self.assertNotIn("response_format", provider.bodies[0])
        for mode in ("none", "json", "json-schema"):
            with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": mode}), self.assertRaisesRegex(ValueError, "OR_WM_RESPONSE_FORMAT"):
                MockHttp()
        for mode in ("json_object", "json_schema"):
            with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": mode, "OR_WM_NO_RESPONSE_FORMAT": "true"}), self.assertRaisesRegex(ValueError, "conflicts"):
                MockHttp()

    def test_mode_is_read_once_and_other_protocol_keeps_json_object(self):
        provider = MockHttp()
        with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "json_object"}):
            provider.predict({"prediction_protocol": "wm-so/1"})
        self.assertEqual(provider.describe()["response_format_mode"], "json_schema")
        self.assertEqual(provider.bodies[0]["response_format"], {"type": "json_object"})
        self.assertFalse(provider.results[0]["diagnostics"]["schema_used"])
        with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "json_object"}):
            provider.predict({"prediction_protocol": "wm-so-joint/1", "candidates": [{
                "candidate_id": "one", "candidate_digest": "digest", "benefit_convention": FAITHFUL_G_CONVENTION}]})
        self.assertEqual(provider.bodies[1]["response_format"]["type"], "json_schema")

    def test_unsupported_provider_does_not_receive_schema_or_wire_marker(self):
        from test_build73_joint import JointProvider
        self.h.strategy_predictions.provider = self.h.world_model = JointProvider()
        self.plan(1)
        request = self.h.world_model.requests[0]
        self.assertNotIn("response_wire_format", request)
        self.assertNotIn("response_format", request)

    def test_json_object_preserves_missing_and_invalid_hplus_diagnostics(self):
        with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "json_object"}):
            provider = MockHttp()
        self.h.world_model = self.h.strategy_predictions.provider = provider
        for label, change in invalid_hplus_mutations():
            with self.subTest(case=label):
                self.task["task_id"] = "legacy-hplus-" + label
                before = len(provider.bodies)
                provider.mutate = lambda payload, change=change: change(payload["predictions"][0])
                result, predictions = self.plan(1)
                prediction = predictions[0]
                self.assertEqual(len(provider.bodies) - before, 1)
                self.assertEqual(provider.bodies[-1]["response_format"], {"type": "json_object"})
                self.assertEqual(prediction.status, "valid", prediction.notes)
                self.assertIsNotNone(result["selected_prediction_id"])
                signal = prediction.trace.model_info["hplus"]
                self.assertEqual(signal["decision_status"],
                                 "missing" if label in ("missing", "null", "no_decision") else "invalid")
                self.assertEqual(signal["decision"], 0)


class TestSchemaRequests(SchemaCase):
    def test_mechanism_guidance_reaches_complete_single_array_and_keyed_requests(self):
        def supply_independent_signals(payload):
            if "predictions" not in payload:
                payload.update(content(FAITHFUL_G_CONVENTION))

        self.provider.mutate = supply_independent_signals
        for mode, response_format, count in (
            ("independent", "json_object", 1),
            ("joint", "json_object", 2),
            ("joint", "json_schema", 3),
        ):
            with self.subTest(mode=mode, response_format=response_format), patch.dict(
                os.environ, {"OR_HARNESS_WM_PREDICTION_MODE": mode}
            ), patch.object(self.provider, "response_format_mode", response_format):
                self.task["task_id"] = f"counterfactual-{mode}-{response_format}"
                calls = len(self.provider.bodies)
                result, predictions = self.plan(count)
                self.assertEqual(result["model_calls_made"], 1)
                self.assertEqual(len(self.provider.bodies), calls + 1)
                self.assertEqual(len(predictions), count)
                self.assertTrue(all(p.status == "valid" for p in predictions))

                body = self.provider.bodies[-1]
                system, user = body["messages"]
                wire = json.loads(user["content"])
                self.assertEqual(wire, strip_request_diagnostics(
                    self.provider.prepare_request(self.provider.requests[-1])))
                prompt = system["content"]
                self.assertEqual(prompt, system_prompt_for_request(wire))
                self.assertEqual(prompt.count("START WITH THE NEXT OBSERVATION"), 1)
                self.assertLess(prompt.index("START WITH THE NEXT OBSERVATION"), prompt.index("FINAL RESPONSE |"))
                from test_wm_mechanism_reasoning import assert_mechanism_guidance
                assert_mechanism_guidance(self, prompt)
                self.assertEqual("FINAL RESPONSE | wm-so/1" in prompt, mode == "independent")
                self.assertEqual("FINAL RESPONSE | wm-so-joint/1" in prompt, mode == "joint" and response_format == "json_object")
                self.assertEqual("FINAL RESPONSE | wm-so-joint-keyed/1" in prompt, mode == "joint" and response_format == "json_schema")
                self.assertEqual(body["response_format"]["type"], response_format)
                self.assertEqual(body["model"], "Qwen3.8-27B")
                self.assertEqual(body["thinking_token_budget"], 2048)
                self.assertEqual(body["max_tokens"], 12288)
                self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
                for prediction in predictions:
                    self.assertEqual(prediction.trace.model_info["prompt_version"],
                                     f"{wire['prediction_protocol']}:{digest(prompt)}")

    def test_dynamic_one_two_three_and_five_candidates_and_single_call_accounting(self):
        for n in (1, 2, 3, 5):
            with self.subTest(n=n):
                self.task["task_id"] = "schema-" + str(n)
                before = len(self.provider.bodies)
                result, predictions = self.plan(n)
                body, request = self.provider.bodies[-1], self.provider.requests[-1]
                self.assertEqual(len(self.provider.bodies) - before, 1)
                schema = body["response_format"]["json_schema"]["schema"]
                keys = [r["candidate_id"] for r in request["candidates"]]
                props = schema["properties"]["predictions"]
                self.assertEqual(props["required"], keys)
                self.assertEqual(list(props["properties"]), keys)
                self.assertFalse(schema["additionalProperties"])
                self.assertFalse(props["additionalProperties"])
                for row in request["candidates"]:
                    entry = props["properties"][row["candidate_id"]]
                    self.assertFalse(entry["additionalProperties"])
                    self.assertEqual(entry["properties"]["candidate_digest"]["const"], row["candidate_digest"])
                    self.assertEqual(entry["required"], ["candidate_digest", "capability_gain", "benefit", "risk"])
                    benefit = entry["properties"]["benefit"]
                    self.assertEqual(benefit["type"], "object")
                    self.assertEqual(benefit["properties"]["value"], {"type": "number", "minimum": 0, "maximum": 1})
                    self.assertEqual(benefit["properties"]["baseline"]["type"], "object")
                    self.assertIn("kind", benefit["properties"]["baseline"]["required"])
                    self.assertNotIn("value", benefit["properties"]["baseline"]["required"])
                    self.assertIn("unknown", benefit["properties"]["baseline"]["properties"]["kind"]["enum"])
                    risk = entry["properties"]["risk"]
                    self.assertEqual(risk["type"], "object")
                    self.assertEqual(risk["properties"]["events"]["type"], "array")
                    self.assertEqual(risk["properties"]["events"]["minItems"], 3)
                    gain = entry["properties"]["capability_gain"]
                    self.assertEqual(gain["type"], "object")
                    self.assertEqual(gain["required"], ["decision"])
                    self.assertEqual(gain["properties"]["decision"], {"type": "number", "enum": [0, 1]})
                self.assertTrue(all(p.status == "valid" for p in predictions))
                self.assertIsNotNone(result["selected_prediction_id"])
                self.assertEqual(result["model_calls_made"], 1)
                self.assertEqual(sum(p.trace.call_cost is not None for p in predictions), 1)
                self.assertEqual(sum("call_usage" in p.trace.model_info for p in predictions), 1)
                self.assertEqual(sum("provider_diagnostics" in p.trace.model_info for p in predictions), 1)
                self.assertEqual(result["planning_cost"]["cost"]["llm_tokens"], 150)
                self.assertNotIn("structured_outputs", body)
                self.assertTrue(body["response_format"]["json_schema"]["strict"])
                self.assertEqual(body["response_format"]["json_schema"]["name"], "joint_strategy_prediction")

    def test_format_only_prompt_change_and_message_budget_match_actual_http(self):
        result, predictions = self.plan(3)
        body = self.provider.bodies[0]
        wire = json.loads(body["messages"][1]["content"])
        prompt = body["messages"][0]["content"]
        self.assertIn("FINAL RESPONSE | wm-so-joint-keyed/1", prompt)
        self.assertNotIn("FINAL RESPONSE | wm-so-joint/1", prompt)
        self.assertEqual(prompt.split("FINAL RESPONSE |", 1)[0],
                         JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT.split("FINAL RESPONSE |", 1)[0])
        self.assertEqual(prompt, system_prompt_for_request(wire))
        self.assertEqual(wire["response_wire_format"], JOINT_KEYED_WIRE_VERSION)
        self.assertNotIn("candidate_id", wire["output_contract"]["item_fields"])
        self.assertNotIn("schema", wire)
        self.assertNotIn("response_format", wire)
        self.assertNotIn("request_size", wire)
        size = predictions[0].trace.model_info["request_size"]
        self.assertEqual(size["tokens"], measure_request(wire, prompt, provider=self.provider)["tokens"])
        self.assertLessEqual(size["tokens"], size["bound_tokens"])
        self.assertEqual(size["observed_prompt_tokens"],100)
        self.assertEqual(size["observed_minus_measured_tokens"],100-size["tokens"])
        self.assertEqual(size["bound_tokens"],105000)
        self.assertTrue(all("observed_prompt_tokens" not in p.trace.model_info["request_size"] for p in predictions[1:]))
        diagnostic = predictions[0].trace.model_info["provider_diagnostics"]
        self.assertEqual(diagnostic["http_body_bytes"], len(self.provider.last_body_bytes))
        self.assertEqual(diagnostic["response_schema_bytes"], len(json.dumps(body["response_format"]["json_schema"]["schema"]).encode()))
        self.assertEqual(diagnostic["schema_sha256"], size["wire"]["schema_sha256"])
        self.assertEqual(diagnostic["reasoning_tokens"], 20)
        self.assertEqual(diagnostic["completion_tokens"], 50)
        self.assertEqual(diagnostic["effective"]["thinking_token_budget"], 2048)
        self.assertNotIn('"schema":', json.dumps([p.to_dict() for p in predictions]))
        self.assertIsNone(_take_final_answer(self.provider.results[0]))

    def test_hard_budget_refuses_before_http_and_does_not_consume_attempt(self):
        with patch.dict(os.environ, {"OR_HARNESS_INPUT_BUDGET_TOKENS": "200"}):
            result, predictions = self.plan(3)
        self.assertEqual(result["model_calls_made"], 0)
        self.assertEqual(self.provider.bodies, [])
        self.assertTrue(all(p.trace.model_info["failure"]["kind"] == "request_over_budget" for p in predictions))
        self.assertEqual(selected_attempts(self.h, self.task["task_id"]), [])

    def test_array_and_keyed_responses_produce_equal_signals_scores_and_selection(self):
        with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "json_object"}):
            old = MockHttp()
        for decision in (0, 1):
            with self.subTest(decision=decision):
                def mutate(payload):
                    rows = payload["predictions"]
                    for row in rows.values() if isinstance(rows, dict) else rows:
                        row["capability_gain"]["decision"] = decision
                old.mutate = self.provider.mutate = mutate
                self.task["task_id"] = "equal-hplus-" + str(decision)
                self.h.world_model = self.h.strategy_predictions.provider = old
                array_result, array_predictions = self.plan(3)
                self.h.world_model = self.h.strategy_predictions.provider = self.provider
                keyed_result, keyed_predictions = self.plan(3)
                for a, b in zip(array_predictions, keyed_predictions):
                    for name in ("benefit", "cost", "risk", "uncertainty", "capability_gain"):
                        av, bv = getattr(a, name), getattr(b, name)
                        self.assertEqual(av.to_dict() if av else None, bv.to_dict() if bv else None)
                    self.assertEqual(a.status, b.status)
                    self.assertEqual(a.trace.model_info["hplus"]["decision"], decision)
                    self.assertEqual(a.trace.model_info["hplus"]["decision_status"], "explicit")
                    self.assertEqual(b.trace.model_info["hplus"]["decision"], decision)
                    self.assertEqual(a.trace.model_info["candidate_id"], b.trace.model_info["candidate_id"])
                    self.assertEqual(a.trace.model_info["candidate_digest"], b.trace.model_info["candidate_digest"])
                    self.assertEqual(a.trace.model_info["execution_policy"], b.trace.model_info["execution_policy"])
                self.assertEqual(array_result["selected_score"]["utility"], keyed_result["selected_score"]["utility"])
                ai = next(i for i, p in enumerate(array_predictions) if p.prediction_id == array_result["selected_prediction_id"])
                bi = next(i for i, p in enumerate(keyed_predictions) if p.prediction_id == keyed_result["selected_prediction_id"])
                self.assertEqual(ai, bi)

    def test_binary_hplus_with_missing_or_unknown_gcr_for_each_candidate_count(self):
        # PS G + R schema tightening requires valid benefit (finite [0,1] value
        # and baseline.kind, including 'unknown' without baseline.value) and
        # the 3 core risk events (timeout probability may remain null/omitted),
        # while cost and uncertainty remain optional/nullable.
        for n in (1, 2, 3):
            for decision in (0, 1):
                for unknown in (False, True):
                    with self.subTest(n=n, decision=decision, unknown=unknown):
                        def mutate(payload):
                            for row in payload["predictions"].values():
                                digest = row["candidate_digest"]
                                row.clear()
                                row.update(
                                    candidate_digest=digest,
                                    benefit={
                                        **{k: FAITHFUL_G_CONVENTION[k] for k in ("kind", "metric", "unit")},
                                        "value": 0.6,
                                        "baseline": {"kind": "unknown"},
                                    },
                                    risk={"events": [
                                        {"event": "implementation_failure", "probability": 0.05},
                                        {"event": "environment_failure", "probability": 0.02},
                                        {"event": "timeout", "probability": None},
                                    ]},
                                    capability_gain={"decision": decision},
                                )
                                if unknown:
                                    row.update(cost={"output_tokens": None})
                        self.provider.mutate = mutate
                        self.task["task_id"] = f"unknown-gcr-{n}-{decision}-{unknown}"
                        before = len(self.provider.bodies)
                        result, predictions = self.plan(n)
                        self.assertEqual(len(self.provider.bodies) - before, 1)
                        self.assertIsNone(self.provider.results[-1]["error"])
                        self.assertIsNotNone(result["selected_prediction_id"])
                        for prediction in predictions:
                            self.assertEqual(prediction.status, "valid", prediction.notes)
                            self.assertAlmostEqual(prediction.benefit.value, 0.6)
                            self.assertEqual(prediction.benefit.baseline.kind, "unknown")
                            self.assertIsNone(prediction.benefit.baseline.value)
                            self.assertIsNone(prediction.cost)
                            self.assertEqual(prediction.trace.model_info["hplus"]["decision"], decision)
                            self.assertEqual(prediction.trace.model_info["hplus"]["decision_status"], "explicit")
        # Omitting or nulling benefit / risk is now rejected by the PS schema.
        for bad_name, bad_mutate in (
            ("missing_benefit", lambda row: row.pop("benefit")),
            ("null_benefit", lambda row: row.update(benefit=None)),
            ("missing_risk", lambda row: row.pop("risk")),
            ("short_risk_events", lambda row: row.update(risk={"events": [{"event": "timeout", "probability": None}]})),
        ):
            with self.subTest(rejected=bad_name):
                self.task["task_id"] = "ps-reject-" + bad_name
                self.provider.mutate = lambda p, fn=bad_mutate: fn(p["predictions"]["candidate_0"])
                result, predictions = self.plan(1)
                self.assertIsNone(result["selected_prediction_id"])
                self.assertEqual(predictions[0].status, "invalid")
                self.assertIsNotNone(self.provider.results[-1]["error"])

    def test_frozen_history_and_candidates_are_unchanged_by_mode(self):
        candidates = [CandidateRef.from_dict({"action_type": "execute_strategy", **c}) for c in self.candidates(3)]
        context = self.h.build_prediction_context(self.task, "E", candidates=candidates)
        before = copy.deepcopy(context.to_dict())
        with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "json_object"}):
            old = MockHttp()
        array = build_joint_strategy_outcome_request(context, candidates, provider=old)
        keyed = build_joint_strategy_outcome_request(context, candidates, provider=self.provider)
        self.assertEqual(array["prediction_context"], keyed["prediction_context"])
        self.assertEqual(array["candidates"], keyed["candidates"])
        self.assertEqual(context.to_dict(), before)


class TestSchemaFailures(SchemaCase):
    def check_failure(self, *, expected=None, n=3):
        result, predictions = self.plan(n)
        self.assertIsNone(result["selected_prediction_id"])
        self.assertTrue(all(p.status == "invalid" for p in predictions))
        self.assertEqual(len(self.provider.bodies), 1)
        self.assertEqual(result["model_calls_made"], 1)
        self.assertEqual(sum(p.trace.call_cost is not None for p in predictions), 1)
        self.assertEqual(result["planning_cost"]["cost"].get("llm_tokens"), 150)
        self.assertEqual(selected_attempts(self.h, self.task["task_id"]), [])
        if expected:
            self.assertIn(expected, self.provider.results[-1]["error"])
        return predictions

    def test_one_missing_or_invalid_hplus_fails_the_entire_joint_response(self):
        for n in (1, 2, 3):
            for label, change in invalid_hplus_mutations():
                with self.subTest(n=n, case=label):
                    self.task["task_id"] = f"invalid-hplus-{n}-{label}"
                    self.provider.bodies.clear()
                    self.provider.mutate = lambda payload, change=change: change(next(iter(payload["predictions"].values())))
                    predictions = self.check_failure(expected="capability_gain", n=n)
                    self.assertEqual(self.provider.bodies[0]["response_format"]["type"], "json_schema")
                    self.assertIn("capability_gain", self.provider.results[-1]["diagnostics"]["schema_validation_error"])
                    self.assertTrue(all(p.trace.model_info["failure"]["kind"] == "unusable_payload" for p in predictions))

    def test_missing_extra_candidate_unknown_field_wrong_digest_and_wrong_wire(self):
        changes = [lambda p: p["predictions"].pop("candidate_1"),
            lambda p: p["predictions"].update(unknown=copy.deepcopy(p["predictions"]["candidate_0"])),
            lambda p: p.update(extra_summary="unrequested"),
            lambda p: p["predictions"]["candidate_0"].update(candidate_id="candidate_0"),
            lambda p: p["predictions"]["candidate_0"].update(candidate_digest="wrong"),
            lambda p: p.update(predictions=list(p["predictions"].values()))]
        for i, change in enumerate(changes):
            with self.subTest(i=i):
                self.task["task_id"] = "bad-shape-" + str(i)
                self.provider.bodies.clear()
                self.provider.mutate = change
                self.check_failure()

    def test_wrong_field_types_and_illegal_numbers_are_not_accepted(self):
        changes = [lambda r: r.update(uncertainty=.3), lambda r: r["cost"].update(tool_calls=-1),
            lambda r: r["cost"].update(output_tokens="100"), lambda r: r["benefit"].update(value=2),
            lambda r: r.update(risk={"events": [{"event": "timeout", "probability": True}]}),
            lambda r: r.update(capability_gain={"decision": 2}),
            lambda r: r.update(extra_note="unrequested"), lambda r: r["benefit"].update(extra="unrequested")]
        for i, change in enumerate(changes):
            with self.subTest(i=i):
                self.task["task_id"] = "bad-field-" + str(i)
                self.provider.bodies.clear()
                self.provider.mutate = lambda p, change=change: change(p["predictions"]["candidate_0"])
                self.check_failure()

    def test_duplicate_keys_at_every_level_even_with_identical_values(self):
        def duplicate(payload, level):
            raw = json.dumps(payload)
            if level == "root":
                return '{"predictions":' + json.dumps(payload["predictions"]) + ',"predictions":' + json.dumps(payload["predictions"]) + '}'
            if level == "candidate":
                value = json.dumps(payload["predictions"]["candidate_0"])
                return raw.replace('"candidate_0": ' + value, '"candidate_0": ' + value + ',"candidate_0":' + value)
            return raw.replace('"value": 0.7', '"value": 0.7,"value":0.7')
        for level in ("root", "candidate", "field"):
            with self.subTest(level=level):
                self.provider.bodies.clear()
                self.provider.raw_content = lambda p, level=level: duplicate(p, level)
                self.check_failure(expected="duplicate JSON key")
                self.assertIn("strict_parse_error", self.provider.results[0]["diagnostics"])

    def test_incomplete_length_is_truncated_but_complete_legal_length_is_accepted(self):
        self.provider.finish_reason = "length"
        self.provider.raw_content = lambda p: json.dumps(p)[:-5]
        predictions = self.check_failure()
        self.assertEqual(predictions[0].trace.model_info["failure"]["kind"], "truncated")
        self.provider.raw_content = None
        result, predictions = self.plan(3)
        self.assertIsNotNone(result["selected_prediction_id"])
        self.assertTrue(all(p.status == "valid" for p in predictions))

    def test_network_or_timeout_failure_does_not_retry_or_fall_back(self):
        for i, error in enumerate((urllib.error.URLError("unavailable"), TimeoutError("timed out"),
            urllib.error.HTTPError("https://synthetic.invalid/v1/chat/completions", 400,
                                  "unsupported schema", {}, io.BytesIO(b'unsupported schema')))):
            with self.subTest(i=i):
                self.task["task_id"] = "http-failure-" + str(i)
                self.provider.error = error
                before = len(self.provider.bodies)
                result, predictions = self.plan(3)
                self.assertEqual(len(self.provider.bodies) - before, 1)
                self.assertTrue(all(p.status == "invalid" for p in predictions))
                self.assertIsNone(result["selected_prediction_id"])
                self.assertEqual(result["model_calls_made"], 1)
                self.assertEqual(selected_attempts(self.h, self.task["task_id"]), [])
                self.assertTrue(predictions[0].trace.model_info["provider_diagnostics"]["schema_used"])

    def test_missing_baseline_remains_a_parser_failure_not_an_invented_value(self):
        # In json_schema mode, PS G tightening rejects missing benefit.baseline upfront.
        self.provider.mutate = lambda p: [row["benefit"].pop("baseline") for row in p["predictions"].values()]
        result, predictions = self.plan(3)
        self.assertIsNone(result["selected_prediction_id"])
        self.assertTrue(all(p.status == "invalid" for p in predictions))
        self.assertIn("baseline", self.provider.results[-1]["error"])
        # In json_object mode, the parser still rejects missing baseline without inventing one.
        with patch.dict(os.environ, {"OR_WM_RESPONSE_FORMAT": "json_object"}):
            legacy_provider = MockHttp()
        legacy_provider.mutate = lambda p: [row["benefit"].pop("baseline") for row in p["predictions"]]
        self.h.world_model = self.h.strategy_predictions.provider = legacy_provider
        self.task["task_id"] = "missing-baseline-json-object"
        result, predictions = self.plan(3)
        self.assertIsNone(result["selected_prediction_id"])
        self.assertTrue(all(p.benefit.value is None for p in predictions))
        self.assertTrue(all("baseline" in p.trace.unsupported_fields["benefit"] for p in predictions))


class TestSchemaSignalContract(unittest.TestCase):
    def request(self, convention=None):
        return prepare_keyed_request({"prediction_protocol": "wm-so-joint/1", "candidates": [{
            "candidate_id": "one", "candidate_digest": "exact-digest", "benefit_convention": convention or FAITHFUL_G_CONVENTION}]})

    def validate(self, request, prediction):
        schema = joint_response_schema(request)
        payload = {"predictions": {"one": {"candidate_digest": "exact-digest", **prediction}}}
        validate_schema_value(payload, schema)
        if jsonschema is not None:
            jsonschema.Draft7Validator.check_schema(schema)
            jsonschema.Draft7Validator(schema).validate(payload)
        return keyed_payload_to_array(payload, request, schema)["predictions"][0]

    def test_all_supported_conventions_baselines_optional_fields_and_uncertainty_object(self):
        conventions = [FAITHFUL_G_CONVENTION,
            {"kind": "solution_quality", "metric": "normalized_quality", "unit": "ratio"},
            {"kind": "valid_progress", "metric": "progress", "unit": "steps"},
            {"kind": "correct_infeasibility_diagnosis", "metric": "diagnosis", "unit": "probability"}]
        for convention in conventions:
            for baseline in ({"kind": "unknown"}, {"kind": "declared", "value": 1, "metric": "reference", "unit": "unit",
                    "ref": {"ref_type": "context", "ref_id": "available", "note": "real input reference"}, "note": "declared"}):
                with self.subTest(convention=convention, baseline=baseline):
                    raw = {**content(convention), "risk": {"events": [
                        {"event": "implementation_failure", "probability": .05, "basis": "execution conditions"},
                        {"event": "environment_failure", "probability": .02, "basis": "execution conditions"},
                        {"event": "timeout", "probability": .1, "severity": 3,
                         "severity_unit": "seconds", "basis": "execution conditions", "notes": "one text"}]},
                        "uncertainty": {"execution_randomness": .2, "knowledge_gap": .3,
                            "source": "model_self_report", "basis": "current work", "missing": {}, "notes": ["uncalibrated"]}}
                    raw["benefit"].update(baseline=baseline, interval=[.1, .9], interval_kind="mean", interval_coverage=.8,
                        feasible=True, notes="a single note", progress_shape={"phase": "declared"}, scope="attempt")
                    if convention["kind"] == "valid_progress":
                        raw["benefit"]["value"] = 12  # not every supported benefit is normalized G
                        raw["benefit"]["interval"] = [10, 14]
                    row = self.validate(self.request(convention), raw)
                    self.assertEqual({k: v for k, v in row.items() if k not in ("candidate_id", "candidate_digest")}, raw)
                    candidate = CandidateRef(action_type="execute_strategy", strategy_id="s")
                    prediction = parse_strategy_outcome_payload(raw, candidate, benefit_convention=convention,
                        context=SimpleNamespace(snapshot_id="frozen-schema-fixture", effective_input_digest="fixture"))
                    self.assertEqual(prediction.status, "valid", prediction.notes)
                    self.assertEqual(prediction.uncertainty.source, "model_self_report")

    def test_full_hplus_binary_decisions_and_nullable_unknown_signals(self):
        for decision in (0, 1, 0.0, 1.0):
            raw = content(FAITHFUL_G_CONVENTION)
            raw["capability_gain"] = {"decision": decision, "assessment": "expected", "claim": "Scoped reduction",
                "applies_to": "finite integer intervals", "basis": ["captured input"], "notes": None,
                "expected_changes": [{"metric": "work", "direction": "decrease", "value": 1, "unit": "steps",
                    "interval": [0, 2], "baseline": {"kind": "declared", "value": 3},
                    "beneficial_direction": "decrease", "value_kind": "absolute", "notes": "one observation"}],
                "evidence_required": ["verify reduced and original results"],
                "verification_conditions": [{"condition": "check original constraints", "check_basis": "captured result",
                    "evaluable": False, "prediction_made": True, "fact_bound": False, "effect_verified": False, "notes": []}],
                "degradation_risk": {"events": [{"event": "environment_failure", "probability": None}]},
                "uncertainty": "transfer unmeasured", "claimed": True}
            self.validate(self.request(), raw)
            prediction = parse_strategy_outcome_payload(raw, CandidateRef(action_type="execute_strategy", strategy_id="s"),
                benefit_convention=FAITHFUL_G_CONVENTION,
                context=SimpleNamespace(snapshot_id="frozen-schema-fixture", effective_input_digest="fixture"))
            self.assertEqual(prediction.status, "valid", prediction.notes)
        # Non-tightened conventions retain permissive optionality; tightened
        # FAITHFUL_G_CONVENTION allows nullable cost/uncertainty and null timeout
        # probability while requiring benefit and the 3 core risk events.
        faithful_fields = {k: FAITHFUL_G_CONVENTION[k] for k in ("kind", "metric", "unit")}
        for raw in (
            {
                "benefit": {**faithful_fields, "value": 0.5, "baseline": {"kind": "unknown"}},
                "risk": {"events": [
                    {"event": "implementation_failure", "probability": 0.1},
                    {"event": "environment_failure", "probability": 0.02},
                    {"event": "timeout", "probability": None},
                ]},
                "capability_gain": {"decision": 0},
            },
            {
                "benefit": {**faithful_fields, "value": 0.5, "baseline": {"kind": "unknown"}},
                "cost": {"output_tokens": None},
                "uncertainty": {"execution_randomness": None},
                "risk": {"events": [
                    {"event": "implementation_failure", "probability": None},
                    {"event": "environment_failure", "probability": None},
                    {"event": "timeout", "probability": None},
                ]},
                "capability_gain": {"decision": 1, "assessment": "insufficient_basis"},
                "unsupported_fields": {"cost": "unknown"},
            },
        ):
            row = self.validate(self.request(), raw)
            self.assertEqual({k: v for k, v in row.items() if k not in ("candidate_id", "candidate_digest")}, raw)

    def test_complex_r_event_duplication_is_still_checked_by_original_parser(self):
        raw = content(FAITHFUL_G_CONVENTION)
        raw["risk"] = {"events": [
            {"event": "implementation_failure", "probability": .05},
            {"event": "timeout", "probability": .1},
            {"event": "timeout", "probability": .2},
        ]}
        self.validate(self.request(), raw)
        prediction = parse_strategy_outcome_payload(raw, CandidateRef(action_type="execute_strategy", strategy_id="s"),
                                                    benefit_convention=FAITHFUL_G_CONVENTION)
        timeout_events = [e for e in prediction.risk.events if e.event == "timeout"]
        self.assertEqual(len(timeout_events), 2)
        self.assertTrue(all(e.probability is None for e in timeout_events))
        self.assertIn("duplicate", prediction.trace.unsupported_fields["risk.timeout"])

    def test_all_r_events_and_diagnostic_events_keep_their_existing_vocabulary(self):
        from or_harness.world_model.contracts import R_EVENTS
        raw = content(FAITHFUL_G_CONVENTION)
        raw["risk"] = {"events": [{"event": name, "probability": .2} for name in
                                 (*R_EVENTS, "task_check_failed", "budget_exhausted")]}
        self.validate(self.request(), raw)
        prediction = parse_strategy_outcome_payload(raw, CandidateRef(action_type="execute_strategy", strategy_id="s"),
            benefit_convention=FAITHFUL_G_CONVENTION,
            context=SimpleNamespace(snapshot_id="frozen-schema-fixture", effective_input_digest="fixture"))
        self.assertEqual(prediction.status, "valid", prediction.notes)
        self.assertEqual([e.event for e in prediction.risk.events], [*R_EVENTS, "task_check_failed", "budget_exhausted"])

    @unittest.skipIf(jsonschema is None, "independent validation requires the test-only jsonschema package")
    def test_hplus_requirements_agree_with_independent_validator(self):
        schema = joint_response_schema(self.request())
        base = {"predictions": {"one": {"candidate_digest": "exact-digest", **content(FAITHFUL_G_CONVENTION)}}}
        jsonschema.Draft7Validator.check_schema(schema)
        validator = jsonschema.Draft7Validator(schema)
        for label, change in invalid_hplus_mutations():
            with self.subTest(case=label):
                payload = copy.deepcopy(base)
                change(payload["predictions"]["one"])
                with self.assertRaises(ValueError):
                    validate_schema_value(payload, schema)
                with self.assertRaises(jsonschema.ValidationError):
                    validator.validate(payload)

    @unittest.skipIf(jsonschema is None, "independent validation requires the test-only jsonschema package")
    def test_generated_vocabulary_and_standard_validator_agree_on_bad_types_and_bounds(self):
        schema = joint_response_schema(self.request())
        base = {"predictions": {"one": {"candidate_digest": "exact-digest", **content(FAITHFUL_G_CONVENTION)}}}
        changes = [lambda p: p["predictions"]["one"]["cost"].update(retries=-.1),
            lambda p: p["predictions"]["one"].update(uncertainty={"knowledge_gap": 1.1}),
            lambda p: p["predictions"]["one"].update(risk={"events": [{"event": "timeout", "probability": True}]}),
            lambda p: p["predictions"]["one"].update(capability_gain={"decision": False}),
            lambda p: p["predictions"]["one"].update(uncertainty=.2),
            lambda p: p["predictions"]["one"].update(evidence_basis="not an array"),
            lambda p: p["predictions"]["one"]["benefit"].update(interval=[.1]),
            lambda p: p["predictions"].update(extra={})]
        for change in changes:
            p = copy.deepcopy(base)
            change(p)
            with self.assertRaises(ValueError):
                validate_schema_value(p, schema)
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.Draft7Validator(schema).validate(p)

    def test_strict_json_rejects_nested_duplicates_and_non_json_constants(self):
        for raw in ('{"x":1,"x":1}', '{"predictions":{"one":{"value":2,"value":2}}}', '{"value":NaN}'):
            with self.assertRaises(ValueError):
                strict_json_loads(raw)
        payload = strict_json_loads(
            '{"predictions":{"one":{"candidate_digest":"exact-digest",'
            '"benefit":{"kind":"effective_completion","metric":"task_check_passed_given_faithful_execution",'
            '"unit":"probability","value":0.7,"baseline":{"kind":"unknown"}},'
            '"risk":{"events":[{"event":"implementation_failure","probability":0.1},'
            '{"event":"environment_failure","probability":0.02},{"event":"timeout","probability":null}]},'
            '"capability_gain":{"decision":0},"cost":{"output_tokens":1e400}}}}'
        )
        with self.assertRaisesRegex(ValueError, "not finite"):
            keyed_payload_to_array(payload, self.request(), joint_response_schema(self.request()))

    def test_actual_keys_and_digests_are_preserved_in_request_order(self):
        request = prepare_keyed_request({"prediction_protocol": "wm-so-joint/1", "candidates": [
            {"candidate_id": cid, "candidate_digest": "digest-" + cid} for cid in ("custom/z", "β", "candidate_42")]})
        payload = {"predictions": {row["candidate_id"]: {"candidate_digest": row["candidate_digest"],
            "capability_gain": {"decision": 0}, "cost": {"output_tokens": None, "retries": .25}}
            for row in reversed(request["candidates"])}}
        before = copy.deepcopy(payload)
        converted = keyed_payload_to_array(payload, request, joint_response_schema(request))
        self.assertEqual([row["candidate_id"] for row in converted["predictions"]], ["custom/z", "β", "candidate_42"])
        for row in converted["predictions"]:
            self.assertEqual({k: v for k, v in row.items() if k != "candidate_id"}, before["predictions"][row["candidate_id"]])
        self.assertEqual(payload, before)

    def test_complete_three_candidate_example_matches_the_actual_generator(self):
        path = Path(__file__).resolve().parent / "fixtures/joint_schema_three_candidates.json"
        example = json.loads(path.read_text())
        self.assertEqual(example["response_wire_format"], JOINT_KEYED_WIRE_VERSION)
        schema = example["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema, joint_response_schema(example))
        self.assertEqual(len(schema["properties"]["predictions"]["required"]), 3)
        payload = {"predictions": {r["candidate_id"]: {"candidate_digest": r["candidate_digest"], **content(r["benefit_convention"])}
                                   for r in example["candidates"]}}
        validate_schema_value(payload, schema)
        if jsonschema is not None:
            jsonschema.Draft7Validator.check_schema(schema)
            jsonschema.Draft7Validator(schema).validate(payload)
