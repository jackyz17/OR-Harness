"""One complete-request input budget, transparent delivery and row-wise trimming.

Selected material is retained unless the full messages/template/schema input
exceeds its allowance. Legacy character settings are diagnostic references only.
Stored evidence, signal semantics, candidate identity and retrieval order stay intact.
"""
from __future__ import annotations

import copy
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from or_harness.strategy.evidence_views import (
    gcr_evidence_budget_chars,
    history_feedback_budget_chars,
    noncore_budget_chars,
)

#: Calibrated for a conservative OVER-estimate of tokens, never an exact
#: tokenizer: a tokenizer count is used when the provider exposes one.
ASCII_CHARS_PER_TOKEN = 3.0
#: CJK text is roughly one token per character (often more), not four
#: characters per token: the old default badly under-counted it.
CJK_TOKENS_PER_CHAR = 1.2
NON_ASCII_TOKENS_PER_CHAR = 1.0
_CJK_PATTERN = re.compile(
    "[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f\u3000-\u303f"
    "\u3040-\u30ff\uac00-\ud7af\uf900-\ufaff]")


def character_counts(text):
    # Identical categories to _is_cjk(), counted in C rather than a Python
    # branch for every character of every complete request.
    ascii_chars = len(text.encode("ascii", "ignore"))
    cjk_chars = len(_CJK_PATTERN.findall(text))
    return ascii_chars, cjk_chars, len(text) - ascii_chars - cjk_chars

#: Core fields are never shortened: that would change the prediction question.
PROTECTED_CONTEXT_KEYS = (
    "joint_problem",
    "execution_constraints",
    "solving_context",
    "strategy_outcome_calibration",
    "task_id",
    "task_digest",
    "effective_input_digest",
    "snapshot_id",
    "context_id",
    "context_version",
    "episode_id",
)
PROTECTED_REQUEST_KEYS = (
    "risk_convention",
    "benefit_convention",
    "cost_scope",
    "output_contract",
    "hplus_convention",
    "prediction_context",
    "candidate",
    "request_kind",
)

SIGNAL_BLOCKS = ("g_candidate_evidence", "cost_evidence", "implementation_r_evidence")
_MATCH_FIELDS = {"similarity", "relevance", "grade", "relevance_weight",
                 "unknown_conditions", "differences", "execution_policy_compatible", "policy_reference"}


def _joint_contexts(request):
    return [("shared", request["prediction_context"])] + [
        (row["candidate_id"], row["prediction_context"]) for row in request["candidates"]]


def resolve_joint_material(value, table, _trail=()):
    """Expand request-local facts for audit/coverage only; no store references."""
    if isinstance(value, list):
        return [resolve_joint_material(v, table, _trail) for v in value]
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    if "history_ref" in value:
        ref = value["history_ref"]
        if ref not in table:
            raise ValueError(f"dangling joint history reference: {ref}")
        if ref in _trail:
            raise ValueError(f"cyclic history reference: {ref}")
        body = resolve_joint_material(table[ref]["value"], table, (*_trail, ref))
        extra = {k: resolve_joint_material(v, table, _trail) for k, v in value.items() if k != "history_ref"}
        if not isinstance(body, dict):
            if extra:
                raise ValueError("non-object shared material cannot have annotations")
            return body
        return {**body, **extra}
    return {k: resolve_joint_material(v, table, _trail) for k, v in value.items()}


def _prune_joint_material(request):
    used = set()
    def visit(value):
        if isinstance(value, dict):
            if "history_ref" in value:
                ref = value["history_ref"]
                if ref not in table:
                    raise ValueError(f"unresolved joint history reference: {ref}")
                if ref not in used:
                    used.add(ref)
                    visit(table[ref]["value"])
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    table = request.get("shared_history") or {}
    for _, context in _material_contexts(request):
        visit(context)
    request["shared_history"] = {key: value for key, value in table.items() if key in used}
    if used - set(table):
        raise ValueError("unresolved joint history references")


def deduplicate_joint_material(request):
    """Intern exact same-signal facts, preserving candidate applicability.

    Window/version/observed values remain part of each body. Identity by
    execution_id alone, or sharing a G body as a C/R fact, is never sufficient.
    """
    if "shared_history" in request:
        _prune_joint_material(request)
        return  # request-only interning is idempotent, never resets live refs
    groups = {}
    before = _size(strip_request_diagnostics(request))
    for _, context in _material_contexts(request):
        for signal in SIGNAL_BLOCKS:
            block = context.get(signal)
            if not isinstance(block, dict):
                continue
            for index, case in enumerate(block.get("cases") or []):
                if not case.get("evaluation_id") and not case.get("window"):
                    continue  # incomplete observation identity is not an exact shared fact
                body = {k: v for k, v in case.items() if k not in _MATCH_FIELDS}
                key = (signal, "cases", json.dumps({"body": body, "defaults": block.get("case_defaults")}, sort_keys=True, ensure_ascii=False, allow_nan=False))
                groups.setdefault(key, []).append((block["cases"], index, body,
                    {k: v for k, v in case.items() if k in _MATCH_FIELDS}))
            for field in ("global_cost", "global_history", "global_event_base_rates",
                          "solver_interface_base_rate", "global_prediction_performance", "numerical_anchor_aux"):
                body = block.get(field)
                if isinstance(body, dict) and body:
                    key = (signal, field, json.dumps(body, sort_keys=True, ensure_ascii=False, allow_nan=False))
                    groups.setdefault(key, []).append((block, field, body, {}))
        conditional = context.get("conditional_history") or {}
        for index, body in enumerate(conditional.get("profiles") or []):
            key = ("conditional_history", "profiles", json.dumps(body, sort_keys=True, ensure_ascii=False, allow_nan=False))
            groups.setdefault(key, []).append((conditional["profiles"], index, body, {}))
    table = {}
    for (signal, field, _), locations in groups.items():
        body = locations[0][2]
        if len(locations) < 2 or _size(body) < 200:
            continue
        ref = "h" + str(len(table))
        table[ref] = {"signal": signal, "field": field, "value": body}
        for parent, index, _, match in locations:
            parent[index] = {"history_ref": ref, **match}
    request["shared_history"] = table
    _share_calibration(request, table)
    _share_pair_fields(request, table)
    request.setdefault("request_diagnostics", {})["joint_material"] = {
        "candidate_count": len(request.get("candidates") or []) or 1, "shared_fact_bodies": len(table),
        "before_dedup_chars": before, "after_dedup_chars": _size(strip_request_diagnostics(request)),
        "selected": _joint_delivery(request) if request.get("candidates") else {},
        "reference_scope": "this request only; signal and complete fact content define equality"}


def _share_calibration(request, table):
    """Keep exact common statistics in one body and overlay local differences."""
    key = "strategy_outcome_calibration"
    candidates = request.get("candidates") or []
    views = [row["prediction_context"] for row in candidates if key in row["prediction_context"]]
    blocks = [view[key] for view in views]
    if len(blocks) < 2 or any(not isinstance(block, dict) or "history_ref" in block for block in blocks):
        return

    def encoded(value):
        return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    common = {}
    for field, value in blocks[0].items():
        if all(field in block and value == block[field] for block in blocks[1:]):
            # Compare JSON types as well as Python values (e.g. 0 vs false).
            original = encoded(value)
            if all(encoded(block[field]) == original for block in blocks[1:]):
                common[field] = value
    if len(blocks) == len(candidates) and all(block.keys() == common.keys() for block in blocks):
        request["prediction_context"][key] = common
        for view in views:
            del view[key]
    elif common:
        ref = "h" + str(len(table))
        entity = {"signal": key, "field": "common", "value": common}
        reference = {"history_ref": ref}
        # The per-block comma layout cancels. Count the table entry once.
        repeated = (_size(common) - _size(reference)) * len(blocks)
        if repeated <= _size({ref: entity}) - 2 + bool(table):
            return
        table[ref] = entity
        for view, block in zip(views, blocks):
            view[key] = {**reference, **{field: value for field, value in block.items() if field not in common}}


def _pair_reference_bindings(value, pair):
    """Equal local pointers also need equal referents in their owning pair."""
    bindings = {}
    def walk(node):
        if isinstance(node, list):
            for child in node:
                if walk(child) is False:
                    return False
        elif isinstance(node, dict):
            for key, child in node.items():
                if key.endswith("_ref") and isinstance(child, str) and child.startswith("#"):
                    # An unresolved audit pointer is relative to its original
                    # Evaluation, not proof of equal hidden source content.
                    bindings[child] = {"evaluation_id": pair.get("evaluation_id")}
                    if not pair.get("evaluation_id"):
                        return False
                    continue
                alias = child[8:] if key == "steps" and isinstance(child, str) and child.startswith("same as ") else None
                if alias or key.endswith("_ref") and isinstance(child, str) and not child.startswith(("#", "orx ")):
                    reference = alias or child
                    target = pair
                    for part in re.findall(r"[^.\[\]]+", reference):
                        if isinstance(target, dict) and part in target:
                            target = target[part]
                        elif isinstance(target, list) and part.isdigit() and int(part) < len(target):
                            target = target[int(part)]
                        else:
                            return False
                    bindings[reference] = target
                elif walk(child) is False:
                    return False
        return True
    return bindings if walk(value) else None


def _share_pair_fields(request, table):
    """Exact same-role values, using the existing request-local history_ref.

    Names alone never prove equality. Full content, including unknown fields,
    nulls, scope, rule and local pointer bindings, defines each entity.
    """
    # A long repeated step is shared verbatim, never shortened or selected.
    # Planned and performed roles stay separate, including differing steps.
    for side in ("method_planned", "method_actual"):
        groups = {}
        for _, context in _material_contexts(request):
            for pair in (context.get("prediction_execution_pairs") or {}).get("pairs") or []:
                steps = (pair.get(side) or {}).get("steps")
                if isinstance(steps, list):
                    for index, step in enumerate(steps):
                        if isinstance(step, str):
                            groups.setdefault(step, []).append((steps, index))
        for body, locations in groups.items():
            if len(locations) < 2:
                continue
            ref = "h" + str(len(table))
            entity = {"signal": "prediction_execution_pairs", "field": side + ".steps[]", "value": body}
            if _size(body) * len(locations) <= _size({ref: entity}) + _size({"history_ref": ref}) * len(locations):
                continue
            table[ref] = entity
            for parent, index in locations:
                parent[index] = {"history_ref": ref}
    paths = [("cost_observed_fact", "conditions"), ("execution_conditions",), ("conditions",),
             ("execution_policy",), ("benefit", "acceptance_rule"),
             ("g_observed_fact", "acceptance_rule"), ("cost_observed_fact", "dimension_scopes"),
             ("method_planned",), ("method_actual",), ("method_deviation",),
             ("benefit", "attribution"), ("implementation_observation",)]
    # A whole conditions object may contain a source-relative audit pointer.
    # Its literal subobjects can still be equal even when the full objects
    # cannot safely be interned. Keep roles/paths distinct, and try parents
    # before children so an already shared parent is never counted twice.
    def subpaths(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                if isinstance(child, (dict, list)) and child:
                    yield (*path, key)
                    yield from subpaths(child, (*path, key))
    nested = set()
    for _, context in _material_contexts(request):
        for pair in (context.get("prediction_execution_pairs") or {}).get("pairs") or []:
            for path in paths:
                value = pair
                for key in path:
                    value = value.get(key) if isinstance(value, dict) else None
                nested.update(subpaths(value, path))
    paths += sorted(nested - set(paths), key=lambda path: (len(path), path))
    for path in paths:
        groups = {}
        for _, context in _material_contexts(request):
            for pair in (context.get("prediction_execution_pairs") or {}).get("pairs") or []:
                parent = pair
                for key in path[:-1]:
                    parent = parent.get(key) if isinstance(parent, dict) else None
                body = parent.get(path[-1]) if isinstance(parent, dict) else None
                if not isinstance(body, (dict, list)) or not body or "history_ref" in body:
                    continue
                bindings = _pair_reference_bindings(body, pair)
                if bindings is None:
                    continue
                key = json.dumps([body, bindings], ensure_ascii=False, sort_keys=True, allow_nan=False)
                groups.setdefault(key, []).append((parent, path[-1], body))
        for locations in groups.values():
            body = locations[0][2]
            # Sharing must reduce serialized size, including the entity and
            # every reference; no arbitrary per-field string truncation.
            if len(locations) < 2:
                continue
            ref = "h" + str(len(table))
            entity = {"signal": "prediction_execution_pairs", "field": ".".join(path), "value": body}
            if _size(body) * len(locations) <= _size({ref: entity}) + _size({"history_ref": ref}) * len(locations):
                continue
            table[ref] = entity
            for parent, field, _ in locations:
                parent[field] = {"history_ref": ref}


def _joint_delivery(request):
    result = {}
    for row in request["candidates"]:
        view = {**request["prediction_context"], **row["prediction_context"]}
        result[row["candidate_id"]] = {key: len((view.get(key) or {}).get("cases") or [])
                                       for key in SIGNAL_BLOCKS}
    return result

#: Keys that are LOCAL diagnostics, never model input. The provider receives
#: a request WITHOUT them, so the budget must measure the same object that is
#: actually serialized and sent (``request_size`` describes that sent object;
#: including it in the measured body would understate the real payload).
WIRE_EXCLUDED_REQUEST_KEYS = ("request_size", "request_diagnostics")


def strip_request_diagnostics(request: Dict[str, Any]) -> Dict[str, Any]:
    """The request AS SENT: a shallow copy without local-only diagnostics."""
    return {key: value for key, value in (request or {}).items()
            if key not in WIRE_EXCLUDED_REQUEST_KEYS}


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                          default=str))


def _is_cjk(code_point: int) -> bool:
    return (
        0x4E00 <= code_point <= 0x9FFF      # CJK unified ideographs
        or 0x3400 <= code_point <= 0x4DBF   # extension A
        or 0x20000 <= code_point <= 0x2FA1F  # extension B-F
        or 0x3000 <= code_point <= 0x303F   # CJK punctuation
        or 0x3040 <= code_point <= 0x30FF   # hiragana / katakana
        or 0xAC00 <= code_point <= 0xD7AF   # hangul syllables
        or 0xF900 <= code_point <= 0xFAFF   # compatibility ideographs
    )


def estimate_tokens(text: str) -> Dict[str, Any]:
    """A LABELLED conservative token estimate for one text.

    ``label`` is always ``labeled_conservative_estimate``; a caller with a
    real tokenizer must not use this value as a token count.
    """
    text = str(text or "")
    from or_harness.planning_runtime import count, check
    check("token_estimation")
    count("token_text_scans")
    ascii_chars, cjk_chars, other_chars = character_counts(text)
    tokens = (ascii_chars / ASCII_CHARS_PER_TOKEN
              + cjk_chars * CJK_TOKENS_PER_CHAR
              + other_chars * NON_ASCII_TOKENS_PER_CHAR)
    return {
        "tokens": int(math.ceil(tokens)),
        "basis": "labeled_conservative_estimate",
        "estimator": (
            f"tokens = ascii/{ASCII_CHARS_PER_TOKEN:g} + "
            f"cjk*{CJK_TOKENS_PER_CHAR:g} + other*"
            f"{NON_ASCII_TOKENS_PER_CHAR:g}, rounded up; a CONSERVATIVE "
            "ESTIMATE, not a tokenizer count"),
        "chars": len(text),
        "ascii_chars": ascii_chars,
        "cjk_chars": cjk_chars,
        "other_non_ascii_chars": other_chars,
    }


def _provider_token_count(provider: Any, text: str) -> Optional[int]:
    """Use the provider's own tokenizer when it exposes one."""
    counter = getattr(provider, "count_tokens", None)
    if not callable(counter):
        return None
    try:
        value = counter(text)
    except TypeError:
        try:
            value = counter(text=text)
        except Exception:
            return None
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < 0 or math.isnan(float(value)) or math.isinf(float(value)):
        return None
    return int(math.ceil(float(value)))


def measure_text(text: str, *, provider: Any = None) -> Dict[str, Any]:
    """Measure one piece of text: real tokenizer when available, else estimate."""
    real = _provider_token_count(provider, text)
    if real is not None:
        return {"tokens": real, "basis": "provider_tokenizer",
                "estimator": ("the provider's own count_tokens(); a real "
                              "token count, not an estimate"),
                "chars": len(text)}
    return estimate_tokens(text)


def measure_request(request: Dict[str, Any], system_prompt: str = "",
                    *, provider: Any = None) -> Dict[str, Any]:
    """Account messages, chat framing and grammar without counting diagnostics.

    A deployment-matched chat tokenizer takes precedence. Schema allowance
    remains separate from observed prompt usage because grammar handling is
    endpoint-specific. A string counter alone cannot tokenize chat framing.
    """
    from or_harness.planning_runtime import count, check
    check("request_serialization")
    count("full_request_measurements")
    count("full_request_serializations", 2)
    wire = strip_request_diagnostics(request)
    body = json.dumps(wire, ensure_ascii=False, default=str)
    prompt = str(system_prompt or "")
    builder = getattr(provider, "budget_payload", None)
    payload = builder(wire, prompt) if callable(builder) else {
        "messages": [{"role": "system", "content": prompt},
                     {"role": "user", "content": body}]}
    if not callable(builder) and request.get("response_wire_format"):
        from or_harness.world_model.joint_schema import joint_response_schema
        payload["response_format"] = {
            "type": "json_schema", "json_schema": {"schema": joint_response_schema(request)}}
    complete = json.dumps(payload, ensure_ascii=False, default=str)
    measured = None
    counter = getattr(provider, "count_request_tokens", None)
    if callable(counter):
        # A configured but broken tokenizer must be diagnosed, not silently
        # replaced by a seemingly accurate string count.
        value = counter(payload)
        if isinstance(value, dict):
            measured = dict(value)
        elif isinstance(value, int) and not isinstance(value, bool):
            measured = {"tokens": value, "basis": "provider_request_tokenizer",
                        "is_estimate": False}
        elif value is not None:
            raise ValueError("request tokenizer must return a token count, details object, or None")
        if measured is not None:
            count = measured.get("tokens")
            if (isinstance(count, bool) or not isinstance(count, (int, float))
                    or not math.isfinite(count) or count < 0):
                raise ValueError("request tokenizer returned an invalid token count")
    if measured is None:
        count("full_request_token_estimates")
        measured = measure_text(complete, provider=provider)
        measured["is_estimate"] = True
        if measured["basis"] == "provider_tokenizer":
            measured["basis"] = "provider_string_tokenizer_envelope_estimate"
            measured["estimator"] = "string-tokenized chat envelope; actual model template/grammar token usage unverified"
        else:
            measured["estimator"] += "; serialized chat envelope includes roles/template fields and schema; server usage unverified"
    measured.setdefault("basis", "provider_request_tokenizer")
    measured.setdefault("is_estimate", False)
    measured.setdefault("estimator", "provider full-request tokenizer")
    measured["tokens"] = int(math.ceil(measured["tokens"]))
    measured.update(body_chars=len(body), system_prompt_chars=len(prompt), chars=len(complete),
        measurement_scope="messages + chat template/envelope + separate JSON Schema allowance",
        schema_chars=_size(payload["response_format"]) if payload.get("response_format") else 0,
        server_usage_verified=False)
    return measured


def input_token_budget(*, candidate_count: int = 1, provider: Any = None) -> Dict[str, Any]:
    """Effective input allowance, independent of the actual generation cap."""
    from or_harness.world_model.context import _input_budget_chars
    chars, basis = _input_budget_chars()
    try:
        configured = (provider.describe() or {}).get("max_output_tokens") if provider else None
    except Exception:
        configured = None
    reserve = int(configured) if configured is not None else basis["reserved_output_tokens"]
    return {"tokens": basis["input_tokens"], "declared_tokens": basis["budget_tokens"],
        "reserved_output_tokens": reserve, "total_context_tokens": basis["input_tokens"] + reserve,
        "candidate_count": candidate_count, "configured_output_limit": configured,
        "chars_per_token": basis["chars_per_token"], "char_bound": chars,
        "source": basis["source"], "output_reserve_subtracted_from_input": False,
        "char_reference_only": True}


# ---------------------------------------------------------------------------
# Explicit fine-grained tools, not independent automatic budget authorities
# ---------------------------------------------------------------------------


def trim_history_block(block: Dict[str, Any], max_chars: int, *,
                       stage: str = "request") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Reduce ONE provider history block to ``max_chars``, per-row first.

    The block is already ordered by value (labeled cases first, execution
    errors last, then relevance), so rows are dropped from the TAIL. Every
    dropped row's reference is reported; when even the counts-only summary
    is too large the block becomes an explicit omission report (never a
    silent empty history).
    """
    block = copy.deepcopy(block or {})
    before = _size(block)
    info: Dict[str, Any] = {
        "stage": stage,
        "before_chars": before,
        "dropped_pairs": 0,
        "dropped_refs": [],
        "dropped_comparisons": 0,
        "summarised": False,
    }
    pairs = block.get("pairs") if isinstance(block.get("pairs"), list) else []
    while _size(block) > max_chars and pairs:
        row = pairs.pop()
        if isinstance(row, dict):
            ref = row.get("detail_ref") or row.get("evaluation_id")
            if ref and len(info["dropped_refs"]) < 20:
                info["dropped_refs"].append(str(ref))
        info["dropped_pairs"] += 1
        block["pairs"] = pairs
        available = block.get("n_pairs_available")
        if available is not None:
            block["n_pairs_omitted"] = max(
                0, int(available) - len(pairs))
        else:
            block["n_pairs_omitted"] = int(
                block.get("n_pairs_omitted") or 0) + 1
        block["n_pairs_included"] = len(pairs)
        block["n_pairs_provider_dropped"] = int(
            block.get("n_pairs_provider_dropped") or 0) + 1
    if _size(block) > max_chars and block.get("same_task_comparisons"):
        info["dropped_comparisons"] = len(block["same_task_comparisons"])
        block["same_task_comparisons"] = []
        block["same_task_comparisons_note"] = (
            "side-by-side comparisons were omitted to keep the request "
            "within its size bound; the pair rows and `orx calibration` "
            "retain the facts")
    if _size(block) > max_chars and not pairs:
        summary = {
            "omitted_for_size": True,
            "feedback_version": block.get("feedback_version"),
            "provider_view_version": block.get("provider_view_version"),
            "n_pairs_total": block.get("n_pairs_total"),
            "n_pairs_available": block.get("n_pairs_available"),
            "n_pairs_included": 0,
            "n_pairs_omitted": block.get("n_pairs_omitted"),
            "budget_chars": max_chars,
            "detail_ref": "orx calibration",
            "note": ("the provider-only history block was reduced to counts "
                     "to keep the request within its size bound; every "
                     "dropped case and field remains in the stored block, "
                     "`orx calibration` and the evaluation store"),
        }
        block = summary
        info["summarised"] = True
        info["dropped_pairs"] = len(pairs) if pairs else info["dropped_pairs"]
    if info["dropped_pairs"]:
        block.setdefault("omission_note", (
            f"{info['dropped_pairs']} pair(s) were dropped to keep the "
            "request within its size bound; the stored block and "
            "`orx calibration` retain them"))
        if info["dropped_refs"]:
            block["dropped_pair_refs"] = info["dropped_refs"]
    info["after_chars"] = _size(block)
    return block, info


def _cap_list(block: Dict[str, Any], path: Tuple[str, ...], limit: int,
              removed: List[Dict[str, Any]]) -> None:
    node: Any = block
    for key in path[:-1]:
        if not isinstance(node, dict) or key not in node:
            return
        node = node[key]
    key = path[-1]
    if not isinstance(node, dict):
        return
    value = node.get(key)
    if isinstance(value, list) and len(value) > limit:
        removed.append({"field": ".".join(path),
                        "n_removed": len(value) - limit})
        node[key] = value[:limit]


def trim_evidence_block(block: Dict[str, Any], max_chars: int, *,
                        kind: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Reduce one G/C/R evidence block ceiling, keeping the applicable part.

    The selection inside each block is already relevance-ordered, so dropping
    tail list entries is deterministic. Counts/notes record what was removed
    and ``detail_ref`` points at the full population in the stored context.
    """
    block = copy.deepcopy(block or {})
    before = _size(block)
    if kind == "local_attempt_changes":
        # A group is an indivisible earlier/later contrast. Generic field
        # shortening can silently destroy its meaning.
        while block.get("groups") and _size(block) > max_chars:
            block["groups"].pop()
        return block, {"before_chars": before, "after_chars": _size(block)}
    removed: List[Dict[str, Any]] = []
    detail_ref = {
        "implementation_r_evidence": (
            "orx calibration #technical_r / stored prediction context"),
        "cost_evidence": "orx calibration #conditional_cost / stored context",
        "retrieval_evidence": "orx inspect --bank experience / stored context",
        "capability": "stored prediction context",
    }.get(kind, "stored prediction context")
    if kind == "g_candidate_evidence":
        from or_harness.world_model.history_retrieval import (
            refresh_g_history_coverage,
        )
        refresh_g_history_coverage(block)
    elif kind == "implementation_r_evidence":
        from or_harness.world_model.history_retrieval import (
            refresh_r_history_coverage,
        )
        node = block
        if "event_definitions" in node:
            node.pop("event_definitions", None)
            removed.append({"field": "event_definitions",
                            "ref": "request.risk_convention.event_definitions"})
        # Global and candidate-interface rates are compact scalar counts;
        # keep both even when local case bodies are reduced.
        for entry in (block.get("cases") or []):
            if isinstance(entry, dict):
                for key in ("source_refs",):
                    values = entry.get(key)
                    if isinstance(values, list) and len(values) > 3:
                        removed.append({"field": key,
                                        "n_removed": len(values) - 3})
                        entry[key] = values[:3]
        refresh_r_history_coverage(block)
    elif kind == "cost_evidence":
        from or_harness.world_model.history_retrieval import (
            refresh_c_history_coverage,
        )
        conditions = block.get("current_conditions")
        if isinstance(conditions, dict):
            _cap_list(conditions, ("reusable_artifacts",), 2, removed)
        refresh_c_history_coverage(block)
    elif kind == "retrieval_evidence":
        hits = block.get("hits")
        if isinstance(hits, list) and len(hits) > 8:
            removed.append({"field": "hits", "n_removed": len(hits) - 8})
            block["hits"] = hits[:8]
        for key in ("recommendations", "vector_recall"):
            value = block.get(key)
            if isinstance(value, list) and len(value) > 5:
                removed.append({"field": key, "n_removed": len(value) - 5})
                block[key] = value[:5]
    elif kind == "capability":
        from or_harness.world_model.context import _compact_capability
        if "sources" in block or "notes" in block or "evidence" in block:
            compact = _compact_capability(block)
            compact["budget_trimmed"] = True
            block = compact
            removed.append({"field": "per-source detail",
                            "ref": detail_ref})
    # Generic tail reduction when the specific edits were not enough.
    while _size(block) > max_chars:
        progress = False
        for key, value in list(block.items()):
            if isinstance(value, list) and len(value) > 0:
                block[key] = value[:-1]
                removed.append({"field": key, "n_removed": 1})
                progress = True
            elif isinstance(value, dict) and key not in ("note",):
                for inner, inner_value in list(value.items()):
                    if isinstance(inner_value, list) and inner_value:
                        value[inner] = inner_value[:-1]
                        removed.append(
                            {"field": f"{key}.{inner}", "n_removed": 1})
                        progress = True
                        break
            if progress:
                break
        if not progress:
            break
    if kind == "cost_evidence":
        from or_harness.world_model.history_retrieval import (
            refresh_c_history_coverage,
        )
        refresh_c_history_coverage(block)
    elif kind == "implementation_r_evidence":
        from or_harness.world_model.history_retrieval import (
            refresh_r_history_coverage,
        )
        refresh_r_history_coverage(block)
    elif kind == "g_candidate_evidence":
        from or_harness.world_model.history_retrieval import (
            refresh_g_history_coverage,
        )
        refresh_g_history_coverage(block)
    if removed:
        block["budget_trim"] = {
            "removed": removed,
            "detail_ref": detail_ref,
            "note": ("this block was reduced to its own provider budget; "
                     "the full population stays in the stored context"),
        }
    info = {"before_chars": before, "after_chars": _size(block),
            "removed": removed}
    return block, info


def apply_provider_block_budgets(view: Dict[str, Any]) -> Dict[str, Any]:
    """Compatibility entry: local character references no longer trim views.

    Only enforce_full_request_budget may remove selected provider material.
    """
    return view


# ---------------------------------------------------------------------------
# whole-request enforcement
# ---------------------------------------------------------------------------

def _core_sizes(request: Dict[str, Any], system_prompt: str) -> Dict[str, Any]:
    context = request.get("prediction_context")
    context = context if isinstance(context, dict) else {}
    core_context = {key: _size(context[key]) for key in PROTECTED_CONTEXT_KEYS
                    if key in context}
    core_request = {key: _size(request[key]) for key in PROTECTED_REQUEST_KEYS
                    if key in request and key != "prediction_context"}
    if request.get("shared_history"):
        core_request["shared_history"] = _size(request["shared_history"])
    if request.get("candidates"):
        core_request["candidates"] = _size([
            {key: value for key, value in row.items() if key != "prediction_context"}
            for row in request["candidates"]])
        for cid, view in _joint_contexts(request)[1:]:
            core_context.update({cid + ":" + key: _size(view[key]) for key in PROTECTED_CONTEXT_KEYS if key in view})
    return {
        "system_prompt_chars": len(system_prompt or ""),
        "request_contract_chars": core_request,
        "context_core_chars": core_context,
        "core_chars": (len(system_prompt or "") + sum(core_request.values())
                       + sum(core_context.values())),
        "note": ("these fields are never truncated by the budget: the "
                 "current task, the candidate, the execution constraints and "
                 "the prediction contract"),
    }


def _changes_audit(request):
    block = request.get("prediction_context", {}).get("local_attempt_changes") or {}
    audit = copy.deepcopy((request.get("request_diagnostics") or {}).get("attempt_changes") or {})
    audit.setdefault("n_groups_selected", len(block.get("groups") or []))
    audit.update(before_chars=_size(block) if block else 0, last_group_removal_reason=None)
    return audit


def _finish_changes_audit(request, audit, stages):
    block = request.get("prediction_context", {}).get("local_attempt_changes") or {}
    delivered = len(block.get("groups") or [])
    audit.update(n_groups_delivered=delivered, after_chars=_size(block) if block else 0,
                 n_groups_removed_by_budget=audit["n_groups_selected"] - delivered)
    if audit["n_groups_selected"] and not delivered:
        removals = [s for s in stages if s.get("block") == "local_attempt_changes"]
        audit["last_group_removal_reason"] = removals[-1]["stage"] if removals else "no_valid_selected_group"
    return audit


def _material_contexts(request):
    if request.get("candidates"):
        return _joint_contexts(request)
    return [("shared", request.setdefault("prediction_context", {}))]


_NONCORE = ("harness_capability", "capability_version", "prediction_reminders", "notes")
_MATERIAL = (*SIGNAL_BLOCKS, "prediction_execution_pairs", "retrieval_evidence",
             "local_attempt_changes", "hplus_feedback", "conditional_history", *_NONCORE)
_ROW_FIELDS = {**dict.fromkeys(SIGNAL_BLOCKS, "cases"),
               "prediction_execution_pairs": "pairs", "retrieval_evidence": "hits",
               "strategic_knowledge": "hits", "local_attempt_changes": "groups",
               "hplus_feedback": "settled_examples", "conditional_history": "profiles"}


def _rows(key, block):
    field = _ROW_FIELDS.get(key)
    return (block.get(field) or []) if field and isinstance(block, dict) else block if isinstance(block, list) else []


def _read_fact(value, table):
    """Read-only fact view for counts/ranking; never mutate the returned body."""
    if isinstance(value, dict) and "history_ref" in value:
        ref = value["history_ref"]
        if ref not in table:
            raise ValueError(f"dangling joint history reference: {ref}")
        return {**table[ref]["value"], **{k: v for k, v in value.items() if k != "history_ref"}}
    return value


def _knowledge_hits(block):
    return [row for row in (block or {}).get("hits") or []
            if row.get("layer") == "strategic_knowledge"
            or str(row.get("identity", "")).startswith("strategic_knowledge:")]


def _complete_knowledge(row):
    content = row.get("content") or row
    body = content.get("body") or (content.get("rule") or {}).get("body")
    def whole(value):
        if isinstance(value, dict):
            return value.get("state") != "whole_value_by_reference" and not value.get("clipped") and all(whole(v) for v in value.values())
        if isinstance(value, list):
            return all(whole(v) for v in value)
        return True
    return bool(body) and whole(body)


def _knowledge_snapshot(view, block):
    count = len(_knowledge_hits(block))
    knowledge = (view.get("capability_version") or {}).get("knowledge_content") or {}
    inventory = knowledge.get("knowledge_entries")
    inventory_scope = knowledge.get("inventory_scope", "unknown")
    if type(inventory) is not int or inventory < 0:
        inventory = None
    empty_inventory = inventory == 0 and inventory_scope == "frozen_bank"
    inventory_state = ("empty_frozen_baseline" if empty_inventory else "nonempty_frozen_baseline"
                       if inventory else "unknown")
    semantic = block.get("semantic") or {}
    degraded = [row for row in block.get("degraded") or []
                if row.get("part") in (None, "retrieval.semantic", "retrieval.semantic.strategic_knowledge")]
    if semantic.get("status") == "degraded" and not degraded:
        degraded = [{"part": "retrieval.semantic", "reason": semantic.get("reason", "channel degraded")}]
    ran = ("semantic" in (block.get("channels_run") or []) or semantic.get("status") == "ok")
    retrieval_state = "degraded" if degraded else "completed" if ran else "not_run"
    state = ("retrieval_degraded" if degraded else "available" if count
             else "knowledge_absent_in_frozen_baseline" if empty_inventory
             else "no_relevant_retrieval" if ran else "retrieval_not_run")
    return {
        "_selected_keys": [_material_identity(row, {}) for row in _knowledge_hits(block)],
        "complete_semantic_selected_count": sum(_complete_knowledge(row) for row in _knowledge_hits(block)),
        "count_unit": "rows", "count_scope": "subset_of_retrieval_evidence",
        "available_count": count, "filtered_count": count, "selected_count": count,
        "count_source": "unique selected strategic hits; frozen inventory recorded separately",
        "inventory_count": inventory, "inventory_state": inventory_state,
        "inventory_scope": inventory_scope,
        "retrieval_state": retrieval_state, "channels": list(block.get("channels_run") or []),
        "degraded": copy.deepcopy(degraded), "availability_state": state,
    }


def _knowledge_availability(source, count):
    trimmed = max(0, source["selected_count"] - count)
    return {
        "state": "budget_trimmed" if trimmed else source["availability_state"],
        "inventory_state": source["inventory_state"],
        "inventory_scope": source["inventory_scope"],
        "retrieval_state": source["retrieval_state"],
        "selected_count": source["selected_count"], "delivered_count": count,
        "trimmed_count": trimmed,
        "absence_scope": "only an explicitly empty frozen inventory establishes absence; empty retrieval does not",
    }


def _knowledge_floor(request, selection, prompt, provider, bound):
    """Best selected full rule that fits beside all non-removable material.

    This is a feasibility check within the same request budget, not a new
    quota or retrieval gate. No rule body is shortened or fabricated.
    """
    minimal = copy.deepcopy(request)
    for _, view in _material_contexts(minimal):
        for key in _MATERIAL:
            value = view.get(key)
            if key in _NONCORE:
                view.pop(key, None)
            elif isinstance(value, dict):
                value[_ROW_FIELDS.get(key, key)] = []
                if key == "prediction_execution_pairs":
                    value["same_task_comparisons"] = []
            elif isinstance(value, list):
                view[key] = []
    _refresh_material(minimal, selection)
    seen, options, unfit = set(), [], []
    table = request.get("shared_history") or {}
    for cid, view in _material_contexts(request):
        for rank, row in enumerate(_knowledge_hits(view.get("retrieval_evidence") or {})):
            identity = _material_identity(row, table)
            if identity in seen:
                continue
            seen.add(identity)
            if not _complete_knowledge(row):
                continue
            probe = copy.deepcopy(minimal)
            target = dict(_material_contexts(probe))[cid]
            target.setdefault("retrieval_evidence", {})["hits"] = [copy.deepcopy(row)]
            _refresh_material(probe, selection)
            size = measure_request(probe, prompt, provider=provider)
            if size["tokens"] <= bound:
                options.append((rank, identity, size["tokens"]))
            else:
                unfit.append(identity)
    chosen = min(options) if options else None
    for key, data in selection.items():
        if key.endswith(":strategic_knowledge"):
            data.update(_anchor=chosen[1] if chosen else None, _anchor_checked=True, _unfit=unfit)
    return {"feasible": bool(chosen), "anchor_material_id": chosen[1] if chosen else None,
        "minimal_input_tokens": chosen[2] if chosen else None,
        "reason": "full_selected_rule_fits" if chosen else "no_selected_rule" if not seen
                  else "no_complete_rule_fits_remaining_mandatory_material",
        "infeasible_selected_count": len(unfit)}


def _refresh_material(request, selection=None):
    from or_harness.world_model.history_retrieval import (
        refresh_c_history_coverage, refresh_g_history_coverage, refresh_r_history_coverage)
    refresh = dict(zip(SIGNAL_BLOCKS, (refresh_g_history_coverage,
                                      refresh_c_history_coverage, refresh_r_history_coverage)))
    table = request.get("shared_history") or {}
    for cid, view in _material_contexts(request):
        for key in SIGNAL_BLOCKS:
            block = view.get(key)
            if not isinstance(block, dict):
                continue
            expanded = {k: _read_fact(v, table) for k, v in block.items()}
            expanded["cases"] = [_read_fact(row, table) for row in block.get("cases") or []]
            # Coverage refresh mutates only these small metadata dictionaries;
            # full methods, observed values and global fact bodies are read-only.
            for field in ("selection", "reference_coverage"):
                if field in expanded:
                    expanded[field] = copy.deepcopy(expanded[field])
            refresh[key](expanded)
            for field in ("selection", "reference_coverage", "evidence_status", "support", "numerical_anchor_aux"):
                if field in expanded:
                    block[field] = expanded[field]
        pairs = view.get("prediction_execution_pairs")
        if isinstance(pairs, dict):
            count = len(pairs.get("pairs") or [])
            pairs["n_pairs_included"] = count
            selected = pairs.setdefault("n_pairs_selected", count)
            display_omitted = (pairs.get("display_capped") or {}).get("dropped_for_display", 0)
            removed = max(0, selected - display_omitted - count)
            pairs["n_pairs_provider_dropped"] = removed
            compaction = pairs.get("provider_compaction")
            if isinstance(compaction, dict):
                compaction.update(n_pairs_displayed=count, n_pairs_dropped_for_size=removed)
                for _ in range(5):
                    compaction["after_chars"] = _size(pairs)
            available = pairs.get("n_pairs_available", pairs.get("n_pairs_total"))
            if available is not None:
                pairs["n_pairs_omitted"] = max(0, int(available) - count)
        block = view.get("retrieval_evidence")
        if isinstance(block, dict):
            from or_harness.world_model.context import _evidence_classes_of
            hits = block.get("hits") or []
            block["n_hits"] = len(hits)
            block["evidence_classes"] = _evidence_classes_of(hits)
            ids = {str(row.get("evidence_id") or str(row.get("identity", "")).partition(":")[2]) for row in hits}
            identities = {row.get("identity") for row in hits}
            semantic = block.get("semantic") or {}
            for layer, field in (("execution_evidence", "execution_id"), ("strategic_knowledge", "entry_id")):
                if layer in semantic:
                    semantic[layer] = [row for row in semantic[layer] if str(row.get(field)) in ids]
            structural = block.get("structural") or {}
            if "recommendations" in structural:
                structural["recommendations"] = [row for row in structural["recommendations"]
                    if row.get("evidence") != "strategic_entry" or any(str(ref) in ids for ref in row.get("evidence_refs") or [])]
            dedup = block.get("deduplication") or {}
            if "unique_content" in dedup:
                dedup["unique_content"] = len(hits)
            if "content_channels" in dedup:
                dedup["content_channels"] = {k: v for k, v in dedup["content_channels"].items() if k in identities}
            source = (selection or {}).get(cid + ":strategic_knowledge")
            if source:
                block["strategic_knowledge_availability"] = _knowledge_availability(
                    source, len(_knowledge_hits(block)))
        feedback = view.get("hplus_feedback")
        if isinstance(feedback, dict) and "settled_examples" in feedback:
            count = len(feedback["settled_examples"])
            feedback["n_included"] = count
            source = (selection or {}).get(cid + ":hplus_feedback")
            if source and source["selected_count"] > count:
                feedback.update(n_selected=source["selected_count"],
                                n_budget_trimmed=source["selected_count"] - count)
        conditional = view.get("conditional_history")
        if isinstance(conditional, dict):
            conditional["n_profiles_included"] = len(conditional.get("profiles") or [])
            profiles = [_read_fact(p, table) for p in conditional.get("profiles") or []]
            actual = {p.get("profile_id"): p for p in profiles}
            global_ = next((p for p in actual.values() if p.get("condition_level") == "global"), None)
            for axis, profile_id in (conditional.get("profile_axes") or {}).items():
                if profile_id in actual:
                    continue
                level = "task_state_level" if axis == "task_state" else "action_level"
                reason_axis = "task_state" if axis == "task_state" else "action"
                # These objects also participate in incremental JSON accounting.
                conditional["profile_axes"] = {**conditional["profile_axes"], axis: global_["profile_id"] if global_ else None}
                conditional[level] = "global" if global_ else "unavailable_after_budget_trimming"
                conditional["matched_conditions"] = {**(conditional.get("matched_conditions") or {}), axis: {}}
                conditional["fallback_reason"] = {**(conditional.get("fallback_reason") or {}),
                    reason_axis: "profile_trimmed_by_input_budget"}
            if not global_:
                conditional["same_population_as_global"] = []
            if (not conditional["n_profiles_included"]
                    and ((selection or {}).get(cid + ":conditional_history") or {}).get("selected_count")
                    and (cid == "shared" or "conditional_history" not in request["prediction_context"])):
                view.pop("conditional_history")  # no permanent empty-statistics core
    if "shared_history" in request:
        _prune_joint_material(request)


def _nested_lists(value, path=()):
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, list) and child:
                yield value, key, child, (*path, key)
            elif isinstance(child, dict):
                yield from _nested_lists(child, (*path, key))


def _material_identity(value, table):
    import hashlib
    row = _read_fact(value, table)
    if isinstance(row, dict):
        identity = {k: row[k] for k in ("evaluation_id", "execution_id", "prediction_id", "identity", "group_id", "receipt_ref", "profile_id") if row.get(k)}
        if not identity:
            identity = {k: v for k, v in row.items() if k not in _MATCH_FIELDS}
    else:
        identity = row
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:20]


def _reference_counts(request):
    from collections import Counter
    counts = Counter()
    def visit(value):
        if isinstance(value, dict):
            if "history_ref" in value:
                counts[value["history_ref"]] += 1
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    for _, view in _material_contexts(request):
        visit(view)
    for entry in (request.get("shared_history") or {}).values():
        visit(entry["value"])
    return counts, visit


def _marginal_chars(value, table, counts, size_fn):
    from collections import Counter
    removed = Counter()
    def refs(node):
        if isinstance(node, dict):
            if "history_ref" in node:
                removed[node["history_ref"]] += 1
            for child in node.values():
                refs(child)
        elif isinstance(node, list):
            for child in node:
                refs(child)
    refs(value)
    freed, released = size_fn(value), set()
    while True:
        unused = [ref for ref, n in removed.items() if n >= counts[ref] and ref not in released]
        if not unused:
            break
        for ref in unused:
            if ref not in table:
                raise ValueError("dangling material reference")
            released.add(ref)
            freed += size_fn(table[ref]) + len(ref) + 4
            refs(table[ref]["value"])
    return freed, released


def _trim_conditional_profile(contexts, table, counts, size_fn, ordinary_rank):
    """Once ordinary tails are gone, fall back by the cost of a shared body."""
    local = {cid for cid, view in contexts[1:] if "conditional_history" in view}
    inheriting = [cid for cid, _ in contexts[1:] if cid not in local] or (
        ["shared"] if len(contexts) == 1 else [])
    groups = {}
    for cid, view in contexts:
        rows = (view.get("conditional_history") or {}).get("profiles") or []
        for index, row in enumerate(rows):
            fact = _read_fact(row, table)
            # Keep the local G/C/R witnesses and the full-rule anchor ahead of
            # conditional fallback. Keep each global available for its axes.
            rank = (1.5, 1) if fact.get("condition_level") == "global" else (1, 1.5)
            if rank < ordinary_rank:
                key = row.get("history_ref") or (cid, index)
                groups.setdefault(key, []).append((cid, rows, index, row, fact, rank))
    if not groups:
        return None

    def affected(cid):
        return inheriting if cid == "shared" else [cid]

    def order(group):
        audience = {candidate for cid, *_ in group for candidate in affected(cid)}
        freed, _ = _marginal_chars([row for _, _, _, row, _, _ in group], table, counts, size_fn)
        # A shared body consumes fewer characters per candidate it informs.
        return max(entry[-1] for entry in group), -freed / max(1, len(audience)), len(audience), group[0][4].get("profile_id", "")

    group = min(groups.values(), key=order)
    losses = []
    for cid, rows, index, row, fact, _ in reversed(group):
        rows.pop(index)
        losses.append({"candidate_id": cid, "affected_candidates": affected(cid),
            **_profile_reference(row, table), "conditions": fact.get("conditions") or {},
            "n_observations": fact.get("n_observations"), "n_distinct_episodes": fact.get("n_distinct_episodes"),
            "support": fact.get("support") or {}})
    return {"stage": "full_request", "candidate_id": group[0][0], "block": "conditional_history",
        "field": "profiles", "category": "conditional_history", "material_id": _material_identity(group[0][3], table),
        "removed_profiles": list(reversed(losses)), "removed_rows": len(losses),
        "reason": "profile_trimmed_by_input_budget"}


def _trim_one(request, stages, selection=None, *, size_fn=_size, deadline=None,
              stop_before_knowledge_floor=False):
    """One ranked tail: effective coverage, local retention, marginal release.

    Grade vocabularies are reported, not falsely compared across signals.
    Neither names nor candidate IDs participate in the preference key.
    """
    from or_harness.planning_runtime import check
    from or_harness.deadline import check_deadline
    check("budget_trimming")
    check_deadline(deadline, stage="budget_trimming")
    table = request.get("shared_history") or {}
    counts, _ = _reference_counts(request)
    contexts = _material_contexts(request)
    choices, live, initial = [], {}, {}
    selection = selection or {}
    anchor = next((data.get("_anchor") for data in selection.values() if data.get("_anchor")), None)
    floor_checked = any(data.get("_anchor_checked") for data in selection.values())
    unfit = {identity for data in selection.values() for identity in data.get("_unfit") or []}
    knowledge_count = sum(1 for _, v in contexts
        for row in _knowledge_hits(v.get("retrieval_evidence") or {})
        if not anchor or _material_identity(row, table) == anchor)
    def add(cid, key, parent, field, rows, positions, category, priority=2):
        if not positions:
            return
        values = [rows[i] for i in positions]
        ids = {_material_identity(row, table) for row in values}
        source = selection.get(cid + ":" + key) or {}
        selected_ids = set(source.get("_selected_keys") or ids)
        if key == "retrieval_evidence":
            knowledge_ids = set((selection.get(cid + ":strategic_knowledge") or {}).get("_selected_keys") or [])
            selected_ids = knowledge_ids if category == "strategic_knowledge" else selected_ids - knowledge_ids
        elif field == "same_task_comparisons":
            selected_ids = set(source.get("_comparison_keys") or ids)
        initial.setdefault(category, set()).update(selected_ids)
        live.setdefault(category, set()).update(ids)
        index = positions[-1]
        row = rows[index]
        nominal = size_fn(row)
        marginal, released = _marginal_chars(row, table, counts, size_fn)
        last = len(positions) <= 1 and key not in _NONCORE
        identity = _material_identity(row, table)
        protection = 2 if category == "strategic_knowledge" and knowledge_count == 1 and (
            identity == anchor or not floor_checked) else int(last)
        if category == "strategic_knowledge" and identity in unfit:
            protection, priority = 0, 1
        local_fraction = len(positions) / max(1, len(selected_ids))
        choices.append({"candidate_id": cid, "block": key, "parent": parent, "field": field,
            "rows": rows, "index": index, "category": category, "protection": protection,
            "priority": priority, "local_fraction": local_fraction, "marginal": marginal,
            "nominal": nominal, "released": released, "identity": _material_identity(row, table)})
    for cid, view in contexts:
        for key in _MATERIAL:
            value = view.get(key)
            if not value or key == "conditional_history":
                continue
            rows = _rows(key, value)
            if rows:
                field = _ROW_FIELDS.get(key, key)
                parent = value if isinstance(value, dict) else view
                if key == "retrieval_evidence":
                    knowledge = {id(row) for row in _knowledge_hits(value)}
                    positions = [i for i, row in enumerate(rows) if id(row) in knowledge]
                    if anchor and knowledge_count == 1:
                        others = [i for i in positions if _material_identity(rows[i], table) != anchor]
                        if others:
                            positions = others
                    add(cid, key, parent, field, rows, positions, "strategic_knowledge")
                    add(cid, key, parent, field, rows, [i for i, row in enumerate(rows) if id(row) not in knowledge], "retrieval_execution")
                else:
                    add(cid, key, parent, field, rows, list(range(len(rows))), key,
                        1 if key == "local_attempt_changes" else 0 if key in _NONCORE else 2)
            if key == "prediction_execution_pairs" and isinstance(value, dict) and value.get("same_task_comparisons"):
                r = value["same_task_comparisons"]
                add(cid, key, value, "same_task_comparisons", r, list(range(len(r))), "paired_comparisons", 1)
            if key in _NONCORE and isinstance(value, dict):
                for parent, field, rows, path in _nested_lists(value):
                    add(cid, key, parent, field, rows, list(range(len(rows))), key, 0)
    # Scalar-only background must not outlive the last feasible full rule.
    # Lists still use their fine-grained tails before their empty wrapper.
    optional = [(cid, key, view) for cid, view in contexts
                for key in _NONCORE if view.get(key) and not _rows(key, view[key])
                and not any(_nested_lists(view[key]))]
    if optional:
        cid, key, view = min(optional, key=lambda item: _material_identity(item[2][item[1]], table))
        removed = view.pop(key)
        stages.append({"stage": "full_request", "candidate_id": cid, "block": key,
                       "category": key, "material_id": _material_identity(removed, table),
                       "removed_rows": 1,
                       "field": "optional_background", "reason": "total_input_budget"})
        _refresh_material(request, selection)
        return True
    def order(item):
        family = item["category"]
        fraction = len(live[family]) / max(1, len(initial[family]))
        return (item["protection"], item["priority"], -fraction, -item["local_fraction"],
                -item["marginal"], item["identity"])
    item = min(choices, key=order, default=None)
    ordinary_rank = (item["protection"], item["priority"]) if item else (3, 0)
    if ordinary_rank > (1, 1.5):
        profile_trim = _trim_conditional_profile(contexts, table, counts, size_fn, ordinary_rank)
        if profile_trim:
            stages.append(profile_trim)
            _refresh_material(request, selection)
            return True
    if item is None or stop_before_knowledge_floor and item["protection"] == 2:
        return False
    value = item["rows"].pop(item["index"])
    removed = resolve_joint_material(value, table)
    refs = {name: removed[name] for name in ("evaluation_id", "execution_id", "identity", "group_id", "detail_ref", "prediction_id", "receipt_ref") if isinstance(removed, dict) and removed.get(name)}
    entry = {"stage": "full_request", "candidate_id": item["candidate_id"], "block": item["block"],
        "field": item["field"], "category": item["category"], "material_id": item["identity"],
        "removed_rows": 1, "removed_reference": refs, "reason": "total_input_budget"}
    if item["identity"] in unfit and item["category"] == "strategic_knowledge":
        entry["reason"] = "complete_rule_exceeds_feasible_input"
    from or_harness.world_model.provider import _truthy_env
    if _truthy_env("OR_HARNESS_WM_MATERIAL_DEBUG"):
        entry.update(criterion="coverage_then_local_retention_then_marginal_release",
            effective_retention=len(live[item["category"]]) / max(1, len(initial[item["category"]])),
            local_retention=item["local_fraction"], grade=removed.get("grade", removed.get("relevance")) if isinstance(removed, dict) else None,
            nominal_chars=item["nominal"], marginal_chars_estimate=item["marginal"],
            released_shared_entities=sorted(item["released"]), protection=item["protection"])
    stages.append(entry)
    _refresh_material(request, selection)
    return True


def _trim_with_request_tokenizer(request, prompt, provider, budget, current,
                                  selected, stages, *, deadline=None):
    """Bounded speculative prefixes, then full-template validation.

    A real tokenizer is not run per deletion. The last batch is narrowed by
    replaying prefixes, always retaining a known fitting, fully counted body.
    Character estimates guide diagnostics/cache only; no fixed calibration
    factor converts them into claimed model tokens.
    """
    from or_harness.planning_runtime import count
    from or_harness.world_model.provider import HttpChatProvider
    from or_harness.world_model.request_meter import RequestEstimateCache
    shadow = copy.copy(provider) if isinstance(provider, HttpChatProvider) else None
    meter = None
    if shadow is not None:
        shadow.tokenizer = None
        if RequestEstimateCache.eligible(shadow):
            seed = measure_request(request, prompt, provider=shadow)
            meter = RequestEstimateCache(request, prompt, shadow, seed, deadline=deadline)
    size_fn = meter.size if meter is not None else _size
    while current["tokens"] > budget:
        checkpoint, prefix = copy.deepcopy(request), copy.deepcopy(stages)
        n = 0
        for _ in range(8):
            estimate_before = meter.measure(request) if meter is not None else None
            if not _trim_one(request, stages, selected, size_fn=size_fn, deadline=deadline,
                             stop_before_knowledge_floor=True):
                break
            n += 1
            count("budget_trim_iterations")
            if meter is not None:
                estimate = meter.measure(request)
                stages[-1].update(marginal_tokens=estimate_before["tokens"] - estimate["tokens"],
                    marginal_token_basis="incremental_character_estimate_not_model_tokens")
        if not n:
            break
        current = measure_request(request, prompt, provider=provider)
        if current["tokens"] > budget:
            continue
        best_request, best_stages, best_size = copy.deepcopy(request), copy.deepcopy(stages), current
        low, high = 1, n - 1
        while low <= high:
            k = (low + high) // 2
            trial, trial_stages = copy.deepcopy(checkpoint), copy.deepcopy(prefix)
            for _ in range(k):
                estimate_before = meter.measure(trial) if meter is not None else None
                if not _trim_one(trial, trial_stages, selected, size_fn=size_fn,
                        deadline=deadline, stop_before_knowledge_floor=True):
                    break
                if meter is not None:
                    estimate = meter.measure(trial)
                    trial_stages[-1].update(marginal_tokens=estimate_before["tokens"] - estimate["tokens"],
                        marginal_token_basis="incremental_character_estimate_not_model_tokens")
            measured = measure_request(trial, prompt, provider=provider)
            if measured["tokens"] <= budget:
                best_request, best_stages, best_size = trial, trial_stages, measured
                high = k - 1
            else:
                low = k + 1
        request.clear()
        request.update(best_request)
        stages[:] = best_stages
        current = best_size
        break
    # Final authority includes complete actual messages, template and schema.
    return measure_request(request, prompt, provider=provider)


def _material_count(key, block):
    if key in _NONCORE and not isinstance(block, list):
        return int(bool(block))
    return len(_rows(key, block))


def _profile_reference(row, table):
    profile = _read_fact(row, table)
    return {"profile_id": profile.get("profile_id"), "condition_level": profile.get("condition_level"),
        **({"history_ref": row["history_ref"]} if "history_ref" in row else {})}


def _delivery_snapshot(request):
    result = {}
    table = request.get("shared_history") or {}
    for cid, view in _material_contexts(request):
        history = view.get("history_retrieval") or request.get("prediction_context",{}).get("history_retrieval") or {}
        for key in _MATERIAL:
            block = view.get(key)
            if block is None:
                continue
            count = _material_count(key, block)
            data = block if isinstance(block, dict) else {}
            selection = data.get("selection") or {}
            available = filtered = count
            channels = data.get("channels_run") or []
            degraded = data.get("degraded") or []
            count_source = "selected material before total-budget trimming"
            if key in SIGNAL_BLOCKS:
                coverage = data.get("reference_coverage") or {}
                filtered = selection.get("n_condition_relevant", sum(
                    (coverage.get(grade) or {}).get("n_cases_available", 0)
                    for grade in ("strict", "broader_reference")) or count)
                available = selection.get("n_pool", (history.get("accounting") or {}).get("pool_size", filtered))
                channels = history.get("queries") or []
                degraded = degraded or history.get("degraded") or []
                count_source = "shared recall pool / signal relevance selection"
            elif key == "prediction_execution_pairs":
                available = data.get("n_pairs_total", data.get("n_pairs_available", count))
                filtered = data.get("n_pairs_available", count)
                channels = ["published_paired_feedback"]
                count_source = "published pairs / eligible pairs / display selection"
            elif key == "retrieval_evidence":
                available = data.get("n_hits", count)
                count_source = "unique retrieval hits before total-budget trimming"
                result[cid + ":strategic_knowledge"] = _knowledge_snapshot(
                    {**request.get("prediction_context", {}), **view}, data)
            elif key == "hplus_feedback":
                available = filtered = data.get("n_applicable", count)
                count_source = "eligible settled feedback / structural display selection"
            elif key == "conditional_history":
                available = data.get("n_profiles_available", count)
                filtered = count
                channels = [data.get("source") or "unavailable_publication"]
                count_source = "published summary / supported condition matching / total input budget"
            mismatch = key == "retrieval_evidence" and data.get("n_hits", count) != count
            result[cid + ":" + key] = {
                "_selected_keys": [_material_identity(row, table) for row in _rows(key, block)],
                "_comparison_keys": [_material_identity(row, {}) for row in data.get("same_task_comparisons") or []],
                "before_chars": _size(block),
                "count_unit": "block" if key in _NONCORE and not isinstance(block, list) else "rows",
                "available_count": available, "filtered_count":filtered, "selected_count":count,
                "count_source": count_source,
                "filter_excluded_count": max(0, available - filtered),
                "selection_omitted_count": max(0, filtered - count),
                "selection_omission_reason": "structural selection/display limit" if filtered > count else None,
                "reported_count_mismatch": mismatch,
                "channels": channels,
                "degraded":copy.deepcopy(degraded),
                "availability_state":"source_count_mismatch" if mismatch else "retrieval_degraded" if degraded else "available" if count else "no_relevant_evidence"}
            if key == "hplus_feedback":
                result[cid + ":" + key]["row_field"] = "settled_examples"
            elif key == "conditional_history":
                result[cid + ":" + key]["selected_profile_refs"] = [
                    _profile_reference(row, table) for row in _rows(key, block)]
    if "shared_history" in request:
        count = len(request.get("shared_history") or {})
        result["shared:shared_history"] = {"count_unit":"unique_shared_bodies", "available_count":count,
            "before_chars": _size(request.get("shared_history") or {}),
            "filtered_count":count, "selected_count":count, "channels":[], "degraded":[],
            "availability_state":"available" if count else "no_relevant_evidence"}
    return result


def _delivery_report(request, before, stages, *, provider=None, sendable=True):
    views = dict(_material_contexts(request))
    result = {}
    for identity, original in before.items():
        cid, key = identity.split(":", 1)
        if key == "strategic_knowledge":
            retrieval = views[cid].get("retrieval_evidence") or {}
            block = {"hits": _knowledge_hits(retrieval),
                     "availability": retrieval.get("strategic_knowledge_availability")}
        else:
            block = (request.get("shared_history") or {}) if key == "shared_history" else views[cid].get(key)
        count = len(block) if key == "shared_history" else _material_count(key, block)
        removals = ([row for row in stages
                     if row.get("candidate_id") == cid and row.get("block") == key]
                    if key != "shared_history"
                    else stages if count < original["selected_count"] else [])
        if key == "conditional_history":
            losses = [{**profile, "reason": row["reason"]} for row in stages
                for profile in row.get("removed_profiles") or [] if profile["candidate_id"] == cid]
            removals = losses
        size = (measure_text(json.dumps(block, ensure_ascii=False, default=str), provider=provider)
                if block is not None else {"tokens": 0, "chars": 0, "basis": "empty"})
        result[identity] = {
            **{k: v for k, v in original.items() if not k.startswith("_")},
            "retained_count": count, "delivered_count": count if sendable else 0,
            "trimmed_count": max(0, original["selected_count"] - count),
            "trim_reasons": sorted({r["reason"] for r in removals}),
            "state": "request_not_sendable" if not sendable else "budget_trimmed" if removals else original["availability_state"],
            "tokens": size["tokens"], "token_basis": size["basis"], "chars": size["chars"],
            "token_scope": "serialized block; shared bodies counted separately once",
        }
        if key == "strategic_knowledge":
            trimmed = max(0, original["selected_count"] - count)
            removals = [row for row in stages if row.get("candidate_id") == cid
                        and row.get("block") == "retrieval_evidence"] if trimmed else []
            result[identity].update(
                complete_semantic_retained_count=sum(_complete_knowledge(row) for row in _knowledge_hits(retrieval)),
                complete_semantic_delivered_count=sum(_complete_knowledge(row) for row in _knowledge_hits(retrieval)) if sendable else 0,
                complete_semantic_state=("request_not_sendable" if not sendable else "full_selected_rule_delivered" if any(_complete_knowledge(row) for row in _knowledge_hits(retrieval))
                    else "budget_trimmed" if trimmed else "selected_rule_body_unavailable" if count else original["availability_state"]),
                state="request_not_sendable" if not sendable else "budget_trimmed" if trimmed else original["availability_state"],
                trim_reasons=sorted({row["reason"] for row in removals}),
                token_scope="subset of retrieval_evidence; not additive to its token/count totals")
        elif key == "conditional_history":
            table = request.get("shared_history") or {}
            result[identity]["delivered_profile_refs"] = [
                _profile_reference(row, table)
                for row in (block or {}).get("profiles") or []] if sendable else []
            result[identity]["trimmed_profiles"] = losses
            result[identity]["fallback_reason"] = copy.deepcopy((block or {}).get("fallback_reason") or {})
    return result


def _cost_delivery(request, material, sendable):
    """Audit candidate-specific C applicability after reference and budget handling."""
    from itertools import combinations
    from or_harness.adapters.solver import canonical_solver_interface

    selection = (request.get("request_diagnostics") or {}).get("cost_history") or {}
    table = request.get("shared_history") or {}
    views = dict(_material_contexts(request))
    report, ids = {}, {}
    for cid, audit in selection.items():
        source = cid if "cost_evidence" in views[cid] else "shared"
        block = views[source].get("cost_evidence") or {}
        rows = [_read_fact(row, table) for row in block.get("cases") or []] if sendable else []
        delivered = {row.get("evaluation_id") or row.get("execution_id") for row in rows}
        ids[cid] = delivered - {None}
        solver = canonical_solver_interface((block.get("current_conditions") or {}).get("solver"))
        stats = material.get(source + ":cost_evidence") or {}
        report[cid] = {
            **{key: value for key, value in audit.items() if key not in ("selected_ids", "display_omitted")},
            "strict_included": sum(row.get("grade") == "strict" for row in rows),
            "broader_included": sum(row.get("grade") == "broader_reference" for row in rows),
            "same_interface_included": sum((row.get("work", {}).get("interfaces") or []) == [solver] for row in rows),
            "material_omission": {
                "state": stats.get("state"),
                "display_limit": audit["display_omitted"],
                "budget_trimmed": [eid for eid in audit["selected_ids"] if eid not in delivered] if sendable else [],
                "withheld_when_unsendable": audit["selected_ids"] if not sendable else [],
                "trim_reasons": stats.get("trim_reasons") or [],
                "missing": block.get("missing") or [],
            },
        }
    overlap = []
    for a, b in combinations(ids, 2):
        both, either = ids[a] & ids[b], ids[a] | ids[b]
        overlap.append({"candidates": [a, b], "shared_cases": len(both), "unique_cases": len(either),
                        "jaccard": round(len(both) / len(either), 6) if either else None})
    return {"candidates": report, "candidate_case_overlap": overlap}


def _protected_request(request):
    # Exclude material before copying; the former order deep-copied every
    # case only to discard it when measuring the protected core.
    excluded = {*_MATERIAL, "budget_limits"}
    def context(view):
        return {k: copy.deepcopy(v) for k, v in view.items() if k not in excluded}
    core = {}
    for key, value in strip_request_diagnostics(request).items():
        if key == "shared_history":
            continue
        if key == "prediction_context":
            core[key] = context(value)
        elif key == "candidates":
            core[key] = [{k: context(v) if k == "prediction_context" else copy.deepcopy(v)
                          for k, v in row.items()} for row in value]
        else:
            core[key] = copy.deepcopy(value)
    if request.get("shared_history"):
        core["shared_history"] = request["shared_history"]
        _prune_joint_material(core)
        if not core["shared_history"]:
            del core["shared_history"]
    return core


def enforce_full_request_budget(request: Dict[str, Any], system_prompt: str,
                                *, provider: Any = None, deadline=None,
                                _incremental=True) -> Dict[str, Any]:
    from or_harness.planning_runtime import stage
    with stage("request_budget"):
        return _enforce_full_request_budget(request, system_prompt, provider=provider,
            deadline=deadline, _incremental=_incremental)


def _enforce_full_request_budget(request, system_prompt, *, provider=None,
                                 deadline=None, _incremental=True):
    """The only trimming authority: complete messages, template and schema.

    Local character settings are diagnostic references, never ceilings.
    Ordered cases remain atomic; no stored evidence or signal is rewritten.
    """
    from or_harness.deadline import check_deadline
    from or_harness.planning_runtime import check, count
    check("request_budget")
    check_deadline(deadline, stage="request_budget")
    budget = input_token_budget(
        candidate_count=len(request.get("candidates") or []) or 1, provider=provider)
    before = measure_request(request, system_prompt, provider=provider)
    selected = _delivery_snapshot(request)
    changes_audit = _changes_audit(request)
    joint_audit = copy.deepcopy((request.get("request_diagnostics") or {}).get("joint_material") or {})
    protected = _protected_request(request)
    core = measure_request(protected, system_prompt, provider=provider)
    core_sizes = {**_core_sizes(protected, system_prompt), "tokens": core["tokens"], "token_basis": core["basis"]}
    del protected
    from or_harness.world_model.request_meter import RequestEstimateCache
    checkpoint = (copy.deepcopy(request) if _incremental
        and before["tokens"] > budget["tokens"] and core["tokens"] <= budget["tokens"]
        and RequestEstimateCache.eligible(provider) else None)
    _refresh_material(request, selected)
    current = measure_request(request, system_prompt, provider=provider)
    knowledge_floor = None
    if current["tokens"] > budget["tokens"] and core["tokens"] <= budget["tokens"]:
        knowledge_floor = _knowledge_floor(request, selected, system_prompt, provider, budget["tokens"])
    stages = []
    meter = None
    if checkpoint is not None and current["tokens"] > budget["tokens"]:
        try:
            candidate_meter = RequestEstimateCache(request, system_prompt, provider, current, deadline=deadline)
            initial = candidate_meter.measure(request)
            if all(initial.get(k) == current.get(k) for k in
                   ("tokens", "chars", "body_chars", "ascii_chars", "cjk_chars", "other_non_ascii_chars")):
                meter = candidate_meter
            else:
                count("incremental_budget_fallbacks")
        except (ValueError, TypeError):
            count("incremental_budget_fallbacks")
    tokenized = current.get("basis", "").startswith("configured_chat_template") or current.get("is_estimate") is False
    if core["tokens"] <= budget["tokens"] and tokenized and current["tokens"] > budget["tokens"]:
        current = _trim_with_request_tokenizer(request, system_prompt, provider, budget["tokens"],
            current, selected, stages, deadline=deadline)
    elif core["tokens"] <= budget["tokens"]:
        try:
            while current["tokens"] > budget["tokens"]:
                check_deadline(deadline, stage="budget_trimming")
                if not _trim_one(request, stages, selected,
                        size_fn=meter.size if meter is not None else _size, deadline=deadline):
                    break
                count("budget_trim_iterations")
                previous = current
                current = meter.measure(request) if meter is not None else measure_request(request, system_prompt, provider=provider)
                stages[-1].update(marginal_tokens=previous["tokens"] - current["tokens"],
                    marginal_token_basis=current["basis"])
        except (ValueError, TypeError):
            if meter is None:
                raise
            count("incremental_budget_fallbacks")
            request.clear()
            request.update(checkpoint)
            return _enforce_full_request_budget(request, system_prompt, provider=provider,
                deadline=deadline, _incremental=False)
    if meter is not None:
        authoritative = measure_request(request, system_prompt, provider=provider)
        if any(authoritative.get(k) != current.get(k) for k in
               ("tokens", "chars", "body_chars", "ascii_chars", "cjk_chars", "other_non_ascii_chars")):
            # A mismatch in either direction could over-trim valid evidence.
            # Restore the untrimmed request and replay the exact old sequence.
            count("incremental_budget_fallbacks")
            request.clear()
            request.update(checkpoint)
            return _enforce_full_request_budget(request, system_prompt, provider=provider,
                deadline=deadline, _incremental=False)
        current = authoritative
    check("request_budget")
    check_deadline(deadline, stage="request_budget")
    over = current["tokens"] > budget["tokens"]
    changes = _finish_changes_audit(request, changes_audit, stages)
    if request.get("candidates"):
        joint_audit.update(delivered=_joint_delivery(request),
            shared_chars=_size(request["prediction_context"]) + _size(request.get("shared_history") or {}),
            candidate_material_chars={row["candidate_id"]: _size(row["prediction_context"])
                                      for row in request["candidates"]},
            retained_shared_fact_bodies=len(request.get("shared_history") or {}),
            gcr_soft_reference_chars=gcr_evidence_budget_chars(), attempt_changes=changes)
    material = _delivery_report(request, selected, stages, provider=provider, sendable=not over)
    cost_delivery = _cost_delivery(request, material, not over)
    return {
        **current, "token_basis": current["basis"],
        "context_fragment_chars": _size(request.get("prediction_context") or {}),
        "bound_tokens": budget["tokens"], "bound_chars": budget["char_bound"], "budget": budget,
        "within_bound": not over, "sendable": not over,
        "before": {"tokens": before["tokens"], "chars": before["chars"]},
        "core": core_sizes, "joint_material": joint_audit, "attempt_changes": changes,
        "material_delivery": material,
        **({"cost_history": cost_delivery} if cost_delivery["candidates"] else {}),
        "strategic_knowledge_floor": knowledge_floor,
        "intermediate_accounting": "bounded_prefix_batches_with_final_full_counter" if tokenized
            else "cached_character_estimate_with_final_complete_check",
        "delivery_scope": ("final assembled request, not a transport receipt; "
                           "provider_called records invocation separately"),
        "soft_allocation_chars": {
            "history_feedback": history_feedback_budget_chars(),
            "gcr_evidence": gcr_evidence_budget_chars(), "noncore": noncore_budget_chars()},
        "n_trim_stages": len(stages), "trimming": stages,
        "over_budget": ({
            "excess_tokens": current["tokens"] - budget["tokens"],
            "core_chars": core_sizes["core_chars"],
            "reason": ("protected_core_exceeds_input_budget" if core["tokens"] > budget["tokens"]
                       else "irreducible_material_exceeds_input_budget"),
        } if over else None),
        "wire": {"excluded_keys": list(WIRE_EXCLUDED_REQUEST_KEYS),
                 "measurement_scope": ("complete messages plus template/schema accounting; "
                                       "local diagnostics excluded")},
    }
