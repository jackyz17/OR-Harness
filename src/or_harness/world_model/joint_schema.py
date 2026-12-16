"""Optional HTTP grammar and lossless keyed-wire -> wm-so-joint/1 adapter.

No capability probes, model calls, defaults for missing predictions, or schema
copies in saved predictions. Signal structure comes from contracts.py; the
ordinary parser remains responsible for cross-field prediction semantics.
"""
import copy
import hashlib
import json
import math

from or_harness.world_model.contracts import (
    STRATEGY_OUTCOME_PAYLOAD_FIELDS, strategy_outcome_json_schema,
)

JOINT_KEYED_WIRE_VERSION = "wm-so-joint-keyed/1"
JOINT_SCHEMA_VERSION = "wm-so-joint-schema/1"


def strict_json_loads(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key: " + repr(key)[:120])
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("non-finite JSON constant: " + value)

    return json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)


def prepare_keyed_request(request):
    request = copy.deepcopy(request)
    marker = request.get("response_wire_format")
    if marker not in (None, JOINT_KEYED_WIRE_VERSION):
        raise ValueError("unsupported joint response wire format: " + str(marker))
    request["response_wire_format"] = JOINT_KEYED_WIRE_VERSION
    contract = request.setdefault("output_contract", {})
    contract.update(allowed_fields=["predictions"],
        candidate_count=len(request.get("candidates") or []),
        item_fields=["candidate_digest", *STRATEGY_OUTCOME_PAYLOAD_FIELDS],
        identity="predictions keys are exactly the requested candidate_ids; copy each candidate_digest unchanged",
        predictions_type="object", wire_format=JOINT_KEYED_WIRE_VERSION)
    return request


def _tighten_risk_for_request(item, request, row):
    """Constrain new live R requests, not legacy captures or H+ degradation risk.

    The provider grammar uses only per-item numeric bounds and anyOf. Event
    identity/uniqueness remains the ordinary R parser's responsibility (array
    contains/tuple constraints are not portable across grammar backends).
    """
    policy = (request.get("risk_convention") or {}).get("probability_policy")
    if not isinstance(policy, dict) or not isinstance(policy.get("events"), dict):
        return
    if "risk" not in item.get("required", ()):
        return
    shared = request.get("prediction_context") or {}
    local = row.get("prediction_context") or {}
    constraints = local.get("execution_constraints", shared.get("execution_constraints")) or {}
    clock = constraints.get("host_wall_clock") or {}
    seconds = clock.get("candidate_wall_s") if isinstance(clock, dict) else None
    try:
        has_clock = type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0
    except (OverflowError, ValueError):
        has_clock = False

    events = item["properties"]["risk"]["properties"]["events"]
    original = events["items"]
    numeric = copy.deepcopy(original)
    numeric["properties"]["probability"] = {"type": "number", "minimum": 0, "maximum": 1}
    numeric["required"].append("probability")

    # Preserve the declared non-scoring business diagnostics, including their
    # optional probability; any other diagnostic with a number is still legal.
    diagnostic = copy.deepcopy(original)
    diagnostic["properties"]["event"] = {"type": "string", "enum": [
        "task_check_failed", "reported_infeasibility", "budget_exhausted"]}
    alternatives = [numeric, diagnostic]
    if not has_clock:
        unknown_timeout = copy.deepcopy(original)
        unknown_timeout["properties"]["event"] = {"type": "string", "const": "timeout"}
        unknown_timeout["properties"]["probability"] = {"type": "null"}
        alternatives.append(unknown_timeout)
    events["items"] = {"anyOf": alternatives}


def joint_response_schema(request, *, strict_risk=True):
    rows = request.get("candidates")
    if not isinstance(rows, list) or not rows:
        raise ValueError("joint JSON schema requires the actual nonempty candidate list")
    properties = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("joint JSON schema requires candidate objects")
        cid, digest = row.get("candidate_id"), row.get("candidate_digest")
        if not isinstance(cid, str) or not cid or cid in properties:
            raise ValueError("joint JSON schema requires unique nonempty candidate_ids")
        if not isinstance(digest, str) or not digest:
            raise ValueError("joint JSON schema requires each actual candidate_digest")
        item = strategy_outcome_json_schema(row.get("benefit_convention") or request.get("benefit_convention"),
            scope=(row.get("candidate") or {}).get("scope"))
        if strict_risk:
            _tighten_risk_for_request(item, request, row)
        item["properties"] = {"candidate_digest": {"type": "string", "const": digest}, **item["properties"]}
        item["required"] = ["candidate_digest", *item["required"]]
        properties[cid] = item
    return {"type": "object", "properties": {"predictions": {
        "type": "object", "properties": properties, "required": list(properties),
        "additionalProperties": False}}, "required": ["predictions"], "additionalProperties": False}


def schema_diagnostics(schema):
    encoded = json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"schema_version": JOINT_SCHEMA_VERSION,
            "schema_sha256": hashlib.sha256(encoded).hexdigest(),
            "response_schema_bytes": len(json.dumps(schema).encode("utf-8"))}


def validate_schema_value(value, schema, path="$root"):
    """Check only the small JSON Schema vocabulary emitted above.

    This checks a response even if an endpoint ignores response_format. It
    does not substitute for the existing signal parser or implement general
    JSON Schema. Independent tests also validate against a standard engine.
    """
    if schema is True:
        return
    supported = {"type", "properties", "required", "additionalProperties", "const", "enum",
        "items", "minItems", "maxItems", "minLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "anyOf"}
    if set(schema) - supported:
        raise ValueError("unsupported generated schema keyword at " + path)
    if "anyOf" in schema:
        for alternative in schema["anyOf"]:
            try:
                validate_schema_value(value, alternative, path)
                break
            except ValueError:
                continue
        else:
            raise ValueError(path + ": no anyOf alternative matched (required risk probability or event fields)")
    kinds = schema.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    numeric = type(value) in (int, float)
    if numeric:
        try:
            numeric = math.isfinite(value)
        except (ValueError, OverflowError):
            numeric = False
        if not numeric:
            raise ValueError(path + ": number is not finite")
    matches = {"null": value is None, "object": isinstance(value, dict),
        "array": isinstance(value, list), "string": isinstance(value, str),
        "boolean": type(value) is bool, "number": numeric}
    if kinds and not any(matches.get(kind, False) for kind in kinds):
        raise ValueError(f"{path}: expected {kinds}, got {type(value).__name__}")
    if "const" in schema and value != schema["const"]:
        raise ValueError(path + ": const/identity mismatch")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(path + ": value is outside enum")
    if isinstance(value, dict):
        missing = set(schema.get("required", [])) - set(value)
        if missing:
            raise ValueError(f"{path}: missing required fields {sorted(missing)}")
        properties = schema.get("properties", {})
        extra = set(value) - set(properties)
        additional = schema.get("additionalProperties", True)
        if extra and additional is False:
            raise ValueError(f"{path}: unexpected fields {sorted(extra)}")
        for key, item in value.items():
            rule = properties.get(key, additional)
            if rule is not False:
                validate_schema_value(item, rule, path + "." + key)
    elif isinstance(value, list):
        for bound, check in (("minItems", len(value) < schema.get("minItems", 0)),
                             ("maxItems", len(value) > schema.get("maxItems", len(value)))):
            if check:
                raise ValueError(path + ": violates " + bound)
        for i, item in enumerate(value):
            validate_schema_value(item, schema.get("items", True), f"{path}[{i}]")
    elif isinstance(value, str) and len(value) < schema.get("minLength", 0):
        raise ValueError(path + ": violates minLength")
    elif numeric:
        for key, invalid in (("minimum", lambda n: value < n), ("maximum", lambda n: value > n),
                             ("exclusiveMinimum", lambda n: value <= n), ("exclusiveMaximum", lambda n: value >= n)):
            if key in schema and invalid(schema[key]):
                raise ValueError(path + ": violates " + key)


def keyed_payload_to_array(payload, request, schema, *, diagnostics=None):
    try:
        validate_schema_value(payload, schema)
    except ValueError as strict_error:
        # If a provider ignores the grammar or emits an incomplete R item,
        # keep the established bounded repair/degraded-R path. Do NOT relax
        # candidate identity, G, C, H+, or the original R structural checks.
        # The ordinary parser will mark each missing/invalid R as unknown;
        # no probability is invented. Direct callers remain strict by default.
        if diagnostics is None:
            raise
        relaxed = joint_response_schema(request, strict_risk=False)
        if schema == relaxed:
            raise
        try:
            validate_schema_value(payload, relaxed)
        except ValueError:
            raise strict_error
        diagnostics["risk_schema_violation"] = str(strict_error)[:500]
    # A second identity check remains in predict_joint after this adapter.
    # Never repair a digest, discard extra fields or infer identity by position.
    by_id = {cid: {"candidate_id": cid, **copy.deepcopy(value)}
             for cid, value in payload["predictions"].items()}
    return {"predictions": [by_id[row["candidate_id"]] for row in request["candidates"]]}
