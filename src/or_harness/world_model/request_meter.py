"""Exact incremental JSON character accounting for the labelled estimator.

Only the existing linear character estimator is accelerated. A real tokenizer,
custom request builder, or unsupported JSON type keeps the exact full-request
path. No sum of independently rounded token counts is used.
"""
from __future__ import annotations

import json
import math


class _Piece:
    __slots__ = ("ascii", "cjk", "other", "chars", "compact", "escaped")

    def __init__(self, ascii=0, cjk=0, other=0, chars=0, compact=0, escaped=0):
        self.ascii, self.cjk, self.other = ascii, cjk, other
        self.chars, self.compact, self.escaped = chars, compact, escaped

    def add(self, other):
        self.ascii += other.ascii
        self.cjk += other.cjk
        self.other += other.other
        self.chars += other.chars
        self.compact += other.compact
        self.escaped += other.escaped


class RequestEstimateCache:
    @staticmethod
    def eligible(provider):
        from or_harness.world_model.provider import HttpChatProvider, WorldModelProvider
        if provider is None:
            return True
        if isinstance(provider, HttpChatProvider):
            return (provider.tokenizer is None
                    and getattr(provider.budget_payload, "__func__", None) is HttpChatProvider.budget_payload
                    and getattr(provider._chat_body, "__func__", None) is HttpChatProvider._chat_body
                    and getattr(provider.count_tokens, "__func__", None) is HttpChatProvider.count_tokens
                    and getattr(provider.count_request_tokens, "__func__", None) is HttpChatProvider.count_request_tokens)
        return (not callable(getattr(provider, "budget_payload", None))
                and not callable(getattr(provider, "count_request_tokens", None))
                and getattr(getattr(provider, "count_tokens", None), "__func__", None)
                is WorldModelProvider.count_tokens)

    def __init__(self, request, system_prompt, provider, seed, *, deadline=None):
        from or_harness.planning_runtime import count
        from or_harness.world_model.request_budget import (
            strip_request_diagnostics, _MATERIAL, SIGNAL_BLOCKS, _NONCORE, _material_contexts)
        self.deadline = deadline
        self.cache = {}
        self.seed = dict(seed)
        self.nodes = 0
        wire = strip_request_diagnostics(request)
        builder = getattr(provider, "budget_payload", None)
        if callable(builder):
            payload = builder(wire, system_prompt)
        else:
            payload = {"messages": [{"role": "system", "content": system_prompt},
                                    {"role": "user", "content": ""}]}
            if request.get("response_wire_format"):
                from or_harness.world_model.joint_schema import joint_response_schema
                payload["response_format"] = {"type": "json_schema", "json_schema": {
                    "schema": joint_response_schema(request)}}
        messages = payload.get("messages")
        if (not isinstance(messages, list) or len(messages) != 2
                or messages[0].get("role") != "system" or messages[1].get("role") != "user"):
            raise ValueError("unsupported chat envelope")
        messages[1]["content"] = ""
        self.template = self._text(json.dumps(payload, ensure_ascii=False, default=str))
        for key, value in wire.items():
            if key not in ("prediction_context", "candidates", "shared_history"):
                self._freeze(value)
        for row in request.get("candidates") or []:
            for key, value in row.items():
                if key != "prediction_context":
                    self._freeze(value)
        changing = {"cases", "pairs", "hits", "groups", "selection", "reference_coverage",
                    "evidence_status", "support", "numerical_anchor_aux", "provider_compaction",
                    "n_pairs_included", "n_pairs_selected", "n_pairs_provider_dropped", "n_pairs_omitted",
                    "n_hits", "semantic", "structural", "deduplication", "evidence_classes",
                    "strategic_knowledge_availability", "n_included", "n_selected", "n_budget_trimmed",
                    "settled_examples", "profiles", "n_profiles_included"}
        from or_harness.world_model.request_budget import _rows
        for _, view in _material_contexts(request):
            for key, value in view.items():
                if key not in _MATERIAL:
                    self._freeze(value)
                elif key not in _NONCORE and isinstance(value, dict):
                    for name, child in value.items():
                        if name not in changing:
                            self._freeze(child)
                    for row in _rows(key, value):
                        self._freeze(row)
        for entry in (request.get("shared_history") or {}).values():
            self._freeze(entry)

    @staticmethod
    def _text(text, compact=None):
        from or_harness.world_model.request_budget import character_counts
        ascii, cjk, other = character_counts(text)
        return _Piece(ascii, cjk, other, len(text), len(text) if compact is None else compact,
                      text.count('"') + text.count('\\'))

    def _check(self):
        from or_harness.planning_runtime import check
        from or_harness.deadline import check_deadline
        check("budget_trimming")
        check_deadline(self.deadline, stage="budget_trimming")

    def _freeze(self, value):
        from or_harness.planning_runtime import count
        self._check()
        # Keeping the object alongside the id prevents id reuse as metadata
        # dictionaries are replaced. Only proven unmodified facts are frozen.
        text = json.dumps(value, ensure_ascii=False, default=str)
        compact = len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str))
        count("request_block_serializations", 2)
        self.cache[id(value)] = (value, self._text(text, compact))

    def piece(self, value):
        from or_harness.planning_runtime import count
        self.nodes += 1
        if self.nodes % 64 == 0:
            self._check()
        entry = self.cache.get(id(value))
        if entry is not None and entry[0] is value:
            count("request_piece_cache_hits")
            return entry[1]
        if isinstance(value, dict):
            result = self._text("{}")
            for i, (key, child) in enumerate(value.items()):
                if not isinstance(key, str):
                    raise ValueError("incremental JSON accounting requires string keys")
                if i:
                    result.add(self._text(", ", 1))
                result.add(self.piece(key))
                result.add(self._text(": ", 1))
                result.add(self.piece(child))
            return result
        if isinstance(value, list):
            result = self._text("[]")
            for i, child in enumerate(value):
                if i:
                    result.add(self._text(", ", 1))
                result.add(self.piece(child))
            return result
        if not isinstance(value, (str, int, float, bool, type(None))):
            raise ValueError("unsupported incremental JSON value")
        piece = self._text(json.dumps(value, ensure_ascii=False))
        self.cache[id(value)] = (value, piece)
        return piece

    def size(self, value):
        return self.piece(value).compact

    def measure(self, request):
        from or_harness.planning_runtime import count
        from or_harness.world_model.request_budget import (
            strip_request_diagnostics, ASCII_CHARS_PER_TOKEN,
            CJK_TOKENS_PER_CHAR, NON_ASCII_TOKENS_PER_CHAR)
        self._check()
        count("incremental_request_measurements")
        body = self.piece(strip_request_diagnostics(request))
        ascii = self.template.ascii + body.ascii + body.escaped
        cjk, other = self.template.cjk + body.cjk, self.template.other + body.other
        result = dict(self.seed)
        result.update(tokens=math.ceil(ascii / ASCII_CHARS_PER_TOKEN
            + cjk * CJK_TOKENS_PER_CHAR + other * NON_ASCII_TOKENS_PER_CHAR),
            body_chars=body.chars, chars=self.template.chars + body.chars + body.escaped,
            ascii_chars=ascii, cjk_chars=cjk, other_non_ascii_chars=other)
        return result
