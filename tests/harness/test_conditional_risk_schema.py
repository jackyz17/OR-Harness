"""Build 8.3.1: conditional R grammar and existing incomplete-R recovery."""
import copy
import unittest

from or_harness.world_model.contracts import FAITHFUL_G_CONVENTION
from or_harness.world_model.joint_schema import (
    joint_response_schema, keyed_payload_to_array, validate_schema_value,
)
from test_build73_joint import content

try:
    import jsonschema
except ImportError:
    jsonschema = None


def request(clock):
    return {
        "risk_convention": {"probability_policy": {"events": {
            "implementation_failure": {"probability_required": True},
            "environment_failure": {"probability_required": True},
            "timeout": {"probability_required": clock is not None},
        }}},
        "prediction_context": {"execution_constraints": {
            "host_wall_clock": None if clock is None else {"candidate_wall_s": clock}}},
        "candidates": [{"candidate_id": "one", "candidate_digest": "d",
                        "benefit_convention": FAITHFUL_G_CONVENTION}],
    }


def payload(clock):
    row = content(FAITHFUL_G_CONVENTION)
    if clock is not None:
        row["risk"]["events"][2]["probability"] = 0.0
    return {"predictions": {"one": {"candidate_digest": "d", **row}}}


class TestConditionalRiskSchema(unittest.TestCase):
    def assert_schema(self, req, raw, valid):
        schema = joint_response_schema(req)
        if valid:
            validate_schema_value(raw, schema)
        else:
            with self.assertRaises(ValueError):
                validate_schema_value(raw, schema)
        if jsonschema is not None:
            jsonschema.Draft7Validator.check_schema(schema)
            self.assertEqual(jsonschema.Draft7Validator(schema).is_valid(raw), valid)

    def test_numeric_required_for_core_with_clock(self):
        req = request(120.0)
        self.assert_schema(req, payload(120.0), True)
        for i in range(3):
            for value in (None, True, "0.1", -0.1, 1.1):
                with self.subTest(event=i, value=value):
                    raw = payload(120.0)
                    raw["predictions"]["one"]["risk"]["events"][i]["probability"] = value
                    self.assert_schema(req, raw, False)
            raw = payload(120.0)
            raw["predictions"]["one"]["risk"]["events"][i].pop("probability")
            self.assert_schema(req, raw, False)

    def test_no_clock_only_timeout_core_probability_can_be_unknown(self):
        req = request(None)
        raw = payload(None)
        self.assert_schema(req, raw, True)
        raw["predictions"]["one"]["risk"]["events"][2]["probability"] = None
        self.assert_schema(req, raw, True)
        for i in (0, 1):
            invalid = copy.deepcopy(raw)
            invalid["predictions"]["one"]["risk"]["events"][i].pop("probability")
            self.assert_schema(req, invalid, False)

    def test_candidate_local_clock_overrides_shared(self):
        req = request(None)
        req["candidates"][0]["prediction_context"] = {"execution_constraints": {
            "host_wall_clock": {"candidate_wall_s": 20}}}
        self.assert_schema(req, payload(None), False)
        self.assert_schema(req, payload(20), True)

    def test_legacy_request_and_hplus_degradation_risk_unchanged(self):
        req = request(20)
        raw = payload(20)
        raw["predictions"]["one"]["capability_gain"]["degradation_risk"] = {
            "events": [{"event": "environment_failure", "probability": None}]}
        self.assert_schema(req, raw, True)
        raw["predictions"]["one"]["risk"]["events"][0].pop("probability")
        self.assert_schema(req, raw, False)
        req.pop("risk_convention")
        self.assert_schema(req, raw, True)

    def test_business_diagnostic_remains_optional(self):
        req = request(20)
        raw = payload(20)
        raw["predictions"]["one"]["risk"]["events"].append({"event": "task_check_failed"})
        self.assert_schema(req, raw, True)

    def test_recovery_is_r_only_and_lossless(self):
        req = request(20)
        raw = payload(20)
        raw["predictions"]["one"]["risk"]["events"][1].pop("probability")
        schema = joint_response_schema(req)
        with self.assertRaises(ValueError):
            keyed_payload_to_array(raw, req, schema)
        diagnostics = {}
        before = copy.deepcopy(raw)
        row = keyed_payload_to_array(raw, req, schema, diagnostics=diagnostics)["predictions"][0]
        self.assertIn("risk_schema_violation", diagnostics)
        self.assertNotIn("probability", row["risk"]["events"][1])
        self.assertEqual(raw, before)
        for field in ("benefit", "candidate_digest", "capability_gain"):
            broken = copy.deepcopy(raw)
            broken["predictions"]["one"].pop(field)
            with self.assertRaises(ValueError):
                keyed_payload_to_array(broken, req, schema, diagnostics={})
