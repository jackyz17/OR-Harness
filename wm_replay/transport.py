"""Raw experiment recording over the framework HTTP transport and signal parser."""
import json
import os
import time
import urllib.request
from types import SimpleNamespace

from or_harness.deadline_http import read_url
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.joint_schema import (
    strict_json_loads, keyed_payload_to_array, joint_response_schema, JOINT_KEYED_WIRE_VERSION)
from or_harness.world_model.provider import _strip_code_fence
from or_harness.world_model.strategy_prediction import parse_strategy_outcome_payload


def parse(envelope, request):
    choices = envelope.get("choices") or []
    if not choices:
        raise ValueError("WM response contains no choices")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("WM response contains no answer content")
    payload = strict_json_loads(_strip_code_fence(content))
    if request.get("response_wire_format") == JOINT_KEYED_WIRE_VERSION:
        payload = keyed_payload_to_array(payload, request, joint_response_schema(request))
    view = request.get("prediction_context") or {}
    context = SimpleNamespace(snapshot_id=view.get("snapshot_id"), task_digest=view.get("task_digest"),
                              effective_input_digest=view.get("effective_input_digest"))
    if not context.snapshot_id:
        raise ValueError("captured request has no frozen input snapshot identity")
    provider_result = {"usage": envelope.get("usage") or {}, "latency_s": 0}
    if request["prediction_protocol"] == "wm-so/1":
        prediction = parse_strategy_outcome_payload(payload, CandidateRef.from_dict(request["candidate"]),
            benefit_convention=request["benefit_convention"], provider_result=provider_result, context=context)
        return [prediction]
    # This is identity/transport adaptation. Numeric definitions and validation
    # are exclusively parse_strategy_outcome_payload / the official schema.
    if not isinstance(payload, dict) or set(payload) != {"predictions"} or not isinstance(payload["predictions"], list):
        raise ValueError("joint response must contain only the predictions array")
    expected = {r["candidate_id"]: r for r in request["candidates"]}
    by_id = {}
    for row in payload["predictions"]:
        if not isinstance(row, dict):
            raise ValueError("joint item is not an object")
        cid = row.get("candidate_id")
        if not isinstance(cid, str) or cid not in expected or cid in by_id:
            raise ValueError("unknown or duplicate candidate identity")
        if row.get("candidate_digest") != expected[cid]["candidate_digest"]:
            raise ValueError("candidate digest mismatch")
        allowed = set(request["output_contract"]["item_fields"]) | {"candidate_id"}
        if set(row) - allowed:
            raise ValueError("unexpected joint output fields")
        by_id[cid] = row
    if set(by_id) != set(expected):
        raise ValueError("joint response omitted a candidate")
    predictions = []
    for cid, item in expected.items():
        value = {k: v for k, v in by_id[cid].items() if k not in ("candidate_id", "candidate_digest")}
        p = parse_strategy_outcome_payload(value, CandidateRef.from_dict(item["candidate"]),
                                          benefit_convention=item["benefit_convention"], context=context)
        if p.status != "valid":
            raise ValueError("invalid joint prediction: " + str(p.notes))
        predictions.append(p)
    return predictions


def request(body, config):
    start = time.monotonic()
    req = urllib.request.Request(config["base_url"].rstrip("/") + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode(), headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ.get(config.get("api_key_env", "OR_WM_API_KEY"), "")})
    raw = read_url(req, timeout=float(config.get("timeout_s", 360)),
                   deadline=start + float(config.get("timeout_s", 360)), phase="planning")
    return raw.decode("utf-8"), time.monotonic() - start
