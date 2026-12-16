"""World-model providers: the library-side interface + one minimal adapter.

Layer split (the deployment owns the model, the library owns the contract):

- OR-Harness: input assembly, prediction contract, explicit invocation,
  result validation, frozen records, cost & feedback linkage.
- Provider adapter: hands the prediction request to a configured model
  capability, returns the model's raw result plus whatever usage/error
  information it exposes.
- Caller / deployment: model name, service address, credentials, timeout,
  output limits, call budget.

The default provider is :class:`NotConfiguredProvider` — with it, every
prediction request returns ``not_configured`` and NO network activity ever
happens. Prediction calls use only the explicit ``wm-so/1`` strategy-outcome
service. Recall, cost diagnostics, execution and recording make no model call.

:class:`HttpChatProvider` is the one minimal adapter (OpenAI-compatible
chat/completions over stdlib urllib). No multi-vendor routing, no model
registry, no automatic failover. Credentials are passed at construction
and never persisted: ``describe()`` reports only the model name and
non-sensitive configuration.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any, Dict, Optional

#: Version of the request schema this module builds (mirrored into the
#: prediction's model_info so stored records stay interpretable).
PROTOCOL_VERSION = "openai-chat/1"

class ProviderError(Exception):
    """A provider call failed (timeout, HTTP error, bad payload).

    Carries whatever partial call cost is known — a failed call may still
    have consumed resources."""

    def __init__(self, message, *, usage=None, latency_s=None, diagnostics=None):
        super().__init__(message)
        self.provider_result = {"usage": usage, "latency_s": latency_s,
                                "error": str(message), "payload": None}
        if diagnostics is not None:
            self.provider_result["diagnostics"] = diagnostics


class _DiagnosticChatResult(dict):
    # A private in-memory attribute, deliberately NOT a mapping item:
    # ordinary JSON serialization cannot accidentally expose the raw answer.
    __slots__ = ("_final_answer_text",)


def _take_final_answer(result):
    if isinstance(result, _DiagnosticChatResult):
        content = result._final_answer_text
        result._final_answer_text = None
        return content
    return None


_FENCE_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n(?P<body>.*?)\n?\s*```\s*$", re.DOTALL)


def _strip_code_fence(content: str) -> str:
    """Extract the JSON body from a markdown code fence when the model
    wrapped its answer in ```json ... ``` despite instructions. Bare JSON
    passes through unchanged; prose around the fence is NOT salvaged (the
    error stays honest)."""
    match = _FENCE_RE.match(content)
    if match:
        return match.group("body").strip()
    return content.strip()


def _truthy_env(name: str) -> bool:
    """True only for an explicit opt-in value of ``name``.

    Accepted spellings are ``1``, ``true``, ``yes`` and ``on``
    (case-insensitive); unset, empty, ``0``, ``false``, ``no``, ``off`` and
    anything else are False. There is no "maybe": an unrecognised value
    leaves the default in force rather than half-enabling a behaviour, so a
    typo cannot silently change the wire format."""
    import os
    raw = os.environ.get(name)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class WorldModelProvider:
    """The provider contract. ``predict`` receives the assembled request
    (input view + action spec + output guidance) and returns a dict:

    ``{"payload": <model JSON or None>, "usage": {...} | None,
       "error": str | None, "latency_s": float}``

    Subclasses implement the actual model call. ``describe`` returns the
    model identity and non-sensitive configuration summary.

    ``timeout_s`` (optional): the caller's remaining time budget for THIS
    call. A provider that can bound its own wait (e.g. an HTTP client)
    uses ``min(timeout_s, its own configured timeout)``; a synchronous
    provider that CANNOT be safely interrupted mid-call must declare that
    limitation honestly — the budget is a request, not a guarantee, and
    the caller re-checks the clock after the call returns."""

    name = "abstract"

    def predict(self, request: Dict[str, Any],
                timeout_s: Optional[float] = None) -> Dict[str, Any]:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        return {"provider": self.name}

    def prepare_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Optional explicit wire adaptation BEFORE prompt/budget selection."""
        return request

    def count_tokens(self, text: str) -> Optional[int]:
        """The provider's OWN token count for ``text``, or ``None``.

        The request budget measures the WHOLE request with a real tokenizer
        when the endpoint exposes one. A provider that cannot tokenize its
        model's input honestly returns ``None`` (the base contract) and the
        budget falls back to a labelled conservative estimate — it never
        presents an estimate as a tokenizer count.
        """
        return None


class NotConfiguredProvider(WorldModelProvider):
    """The default: predictions are not enabled. Every call returns the
    explicit ``not_configured`` result — no network, no model, no cost."""

    name = "not-configured"

    def predict(self, request: Dict[str, Any],
                timeout_s: Optional[float] = None) -> Dict[str, Any]:
        return {
            "payload": None,
            "usage": None,
            "error": "world-model provider is not configured: pass a "
                     "WorldModelProvider to ORHarness(world_model=...) to "
                     "enable outcome predictions",
            "latency_s": 0.0,
            "not_configured": True,
        }


class HttpChatProvider(WorldModelProvider):
    """Minimal OpenAI-compatible chat/completions adapter (stdlib only).

    Configuration comes entirely from the constructor — the deployment
    environment owns the model name, endpoint, credentials, and limits.
    The API key lives only in the request header; it is never persisted,
    logged, or included in ``describe()``.

    Endpoint-specific settings are read from the environment here because
    an endpoint's own defaults are not ours to assume.

    ``OR_WM_NO_RESPONSE_FORMAT``: some endpoints reject
    ``response_format`` outright, and an unsupported field must be
    removable without editing code in the field. It is a subtractive
    opt-out — the key is sent unless the variable is set truthy — so an
    unconfigured environment keeps the previous behaviour exactly.

    ``OR_WM_RESPONSE_FORMAT``: unset/json_object preserves the original mode;
    json_schema opts joint calls into a fixed-candidate-key grammar. Other
    requests retain json_object. An explicit mode conflicts with the old
    truthy opt-out and is rejected, never silently overridden.

    ``OR_WM_ENABLE_THINKING``: thinking is OFF by default. Measured on
    one endpoint (Qwen3.8-27B via llmapi.paratera.com/v1, same request):
    36.3s / 1291 reasoning tokens by default vs 4.5s / 0 with the key
    sent, and ``reasoning_tokens`` is counted INSIDE
    ``completion_tokens`` (325 total of which 291 were reasoning), so
    thinking competes with the answer for ``max_tokens``. Without a finite
    budget, a truthy value preserves the legacy behaviour: omit the keys
    and let the endpoint's native default apply. With a finite budget,
    explicitly enable thinking in ``chat_template_kwargs`` instead.

    ``OR_WM_THINKING_TOKEN_BUDGET``: optional non-negative integer forwarded
    as ``thinking_token_budget``. It requires thinking to be enabled and
    must be smaller than ``max_output_tokens`` to leave answer space. It
    never replaces the total output limit. Unset or empty values retain
    the legacy wire format. Sending these fields requests a limit; it does
    not establish that the endpoint enforced it.

    ``OR_WM_TOKENIZER_PATH`` optionally loads a deployment-matched local
    Hugging Face tokenizer (transformers required; no download or custom
    code). Without one, request budgets use a labelled conservative estimate.
    """

    name = "http-chat"

    def __init__(self, base_url: str, model: str, api_key: str, *,
                 timeout_s: float = 300.0, max_output_tokens: int = 8192,
                 temperature: float = 0.2, tokenizer: Any = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.max_output_tokens = int(max_output_tokens)
        self.temperature = float(temperature)
        self.tokenizer = tokenizer
        import os
        tokenizer_path = os.environ.get("OR_WM_TOKENIZER_PATH", "").strip()
        if self.tokenizer is None and tokenizer_path:
            try:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_path, local_files_only=True, trust_remote_code=False)
            except Exception as exc:
                raise ValueError(
                    "OR_WM_TOKENIZER_PATH could not load a local tokenizer; "
                    "no download was attempted") from exc
        # Whether the JSON-mode hint is sent. Read ONCE at construction so
        # the body built for a call cannot disagree with what ``describe()``
        # reports about that same call.
        self.send_response_format = not _truthy_env(
            "OR_WM_NO_RESPONSE_FORMAT")
        raw_format = os.environ.get("OR_WM_RESPONSE_FORMAT", "").strip().lower()
        if raw_format and raw_format not in ("json_object", "json_schema"):
            raise ValueError("OR_WM_RESPONSE_FORMAT must be json_object or json_schema")
        if raw_format and not self.send_response_format:
            raise ValueError("OR_WM_RESPONSE_FORMAT conflicts with OR_WM_NO_RESPONSE_FORMAT")
        self.response_format_mode = (raw_format or "json_object") if self.send_response_format else None
        # Whether the model is asked to reason before answering. OFF by
        # default: thinking is charged inside the SAME output budget and
        # was measured to dominate both the token spend and the wall
        # clock. Read once, for the same reason as the field above.
        self.enable_thinking = _truthy_env("OR_WM_ENABLE_THINKING")
        raw_budget = os.environ.get("OR_WM_THINKING_TOKEN_BUDGET", "").strip()
        self.thinking_token_budget = None
        if raw_budget:
            try:
                self.thinking_token_budget = int(raw_budget)
            except ValueError as exc:
                raise ValueError("OR_WM_THINKING_TOKEN_BUDGET must be a non-negative integer") from exc
        self._validate_thinking_budget()

    def _validate_thinking_budget(self) -> None:
        budget = self.thinking_token_budget
        if budget is None:
            return
        if type(budget) is not int or budget < 0:
            raise ValueError("OR_WM_THINKING_TOKEN_BUDGET must be a non-negative integer")
        if not self.enable_thinking:
            raise ValueError("OR_WM_THINKING_TOKEN_BUDGET requires OR_WM_ENABLE_THINKING to be enabled")
        if budget >= self.max_output_tokens:
            raise ValueError(
                f"OR_WM_THINKING_TOKEN_BUDGET ({budget}) must be less than "
                f"max_output_tokens ({self.max_output_tokens}) to leave answer space")

    def describe(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "protocol": PROTOCOL_VERSION,
            "model": self.model,
            "base_url": self.base_url,
            "timeout_s": self.timeout_s,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "send_response_format": self.send_response_format,
            "response_format_mode": self.response_format_mode,
            "enable_thinking": self.enable_thinking,
            "thinking_token_budget": self.thinking_token_budget,
            # No credentials here, ever.
        }

    def prepare_request(self, request):
        from or_harness.world_model.joint_schema import JOINT_KEYED_WIRE_VERSION, prepare_keyed_request
        active = self.response_format_mode == "json_schema" and request.get("prediction_protocol") == "wm-so-joint/1"
        if not active and request.get("response_wire_format") is not None:
            raise ValueError("joint keyed response wire format is not enabled for this provider/request")
        return prepare_keyed_request(request) if active else request

    def _chat_body(self, request: Dict[str, Any], prompt: Optional[str] = None):
        from or_harness.planning_runtime import count, check
        check("request_serialization")
        count("full_request_serializations")
        from or_harness.world_model.strategy_prediction import system_prompt_for_request
        prompt = system_prompt_for_request(request) if prompt is None else prompt
        from or_harness.world_model.joint_schema import (
            JOINT_KEYED_WIRE_VERSION, joint_response_schema, schema_diagnostics,
        )
        schema = joint_response_schema(request) if request.get("response_wire_format") == JOINT_KEYED_WIRE_VERSION else None
        response_format = ({"type": "json_schema", "json_schema": {
            "name": "joint_strategy_prediction", "strict": True, "schema": schema}}
            if schema is not None else {"type": "json_object"})
        format_diagnostics = {"response_format": response_format["type"] if self.send_response_format else "omitted",
                              "schema_used": schema is not None}
        if schema is not None:
            format_diagnostics.update(schema_diagnostics(schema), response_wire_format=JOINT_KEYED_WIRE_VERSION,
                schema_enforcement="unverified",
                schema_accounting="HTTP grammar parameter; separately reserved in the input budget, not a server prompt-token claim")
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(
                    request, ensure_ascii=False, default=str)},
            ],
            # JSON mode is ON by default and OMITTED (never null) when the
            # deployment disables it: an endpoint that rejects the field
            # must not receive ``"response_format": null`` in its place.
            **({"response_format": response_format}
               if self.send_response_format else {}),
            "max_tokens": self.max_output_tokens,
            "temperature": self.temperature,
        }
        if not self.enable_thinking:
            # Ask the endpoint NOT to reason before answering. vLLM serving
            # Qwen3 reads the flag from ``chat_template_kwargs``: a
            # top-level ``enable_thinking`` is a no-op there, so the model
            # still emits reasoning tokens, and on a large strategy-outcome
            # prompt (~8.5k) they consume the whole ``max_tokens`` — the
            # reply ends with ``finish_reason="length"`` and
            # ``content=null``, which every prediction reads as "model
            # returned no content". Send BOTH keys: the
            # ``chat_template_kwargs`` form for vLLM(Qwen3), and the
            # top-level form which other endpoints read. With the switch on
            # and NO finite budget, preserve the legacy endpoint-default path.
            body["enable_thinking"] = False
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if self.thinking_token_budget is not None:
            body["chat_template_kwargs"] = {"enable_thinking": True}
            body["thinking_token_budget"] = self.thinking_token_budget
        return body, format_diagnostics

    def budget_payload(self, request: Dict[str, Any], system_prompt: str = ""):
        """The same credential-free HTTP body used by predict()."""
        return self._chat_body(self.prepare_request(request), system_prompt)[0]

    def count_tokens(self, text):
        return (len(self.tokenizer.encode(text, add_special_tokens=False))
                if self.tokenizer is not None else None)

    def count_request_tokens(self, payload: Dict[str, Any]):
        """Local deployment-supplied chat template; never a server usage claim."""
        if self.tokenizer is None:
            return None
        kwargs = payload.get("chat_template_kwargs") or {}
        tokens = self.tokenizer.apply_chat_template(
            payload["messages"], tokenize=True, add_generation_prompt=True, **kwargs)
        if isinstance(tokens, Mapping):
            tokens = tokens["input_ids"]
        if hasattr(tokens, "tolist"):
            tokens = tokens.tolist()
        if tokens and isinstance(tokens[0], list):
            tokens = tokens[0]
        schema = (payload.get("response_format") or {}).get("json_schema")
        allowance = (len(self.tokenizer.encode(
            json.dumps(schema, ensure_ascii=False), add_special_tokens=False))
            if schema else 0)
        return {
            "tokens": len(tokens) + allowance,
            "basis": "configured_chat_template" + ("+schema_allowance" if schema else ""),
            "tokenizer_name": getattr(self.tokenizer, "name_or_path", None),
            "message_template_tokens": len(tokens),
            "schema_allowance_tokens": allowance,
            "is_estimate": bool(schema),
            "server_usage_verified": False,
            "estimator": ("deployment-supplied model chat template; grammar schema "
                          "reserved separately, not asserted as server prompt usage"),
        }

    def predict(self, request: Dict[str, Any],
                timeout_s: Optional[float] = None, *,
                deadline: Optional[float] = None) -> Dict[str, Any]:
        """One explicit POST to {base_url}/chat/completions.

        Returns the parsed payload and usage, or a structured error with
        whatever partial cost is known. No retries are attempted here —
        the caller decides whether to re-issue (each real attempt's cost
        is recorded separately).

        ``timeout_s``: the caller's remaining time budget for this call.
        The effective socket timeout is ``min(timeout_s, self.timeout_s)``
        — the provider never waits longer than the caller's budget allows.

        A socket timeout bounds one blocking operation only. With a caller
        budget/deadline, a disposable HTTP transport is separately terminated
        at the absolute monotonic deadline, including a trickling response.
        No caller budget retains the existing socket-only behaviour.
        """
        # Validate the values that will actually be sent, even if a caller
        # changed this instance's output limit or thinking flag after init.
        from or_harness.deadline import check_deadline
        if deadline is None and timeout_s is not None:
            deadline = time.monotonic() + float(timeout_s)
        check_deadline(deadline, "planning")
        self._validate_thinking_budget()
        effective_timeout = self.timeout_s
        if timeout_s is not None:
            effective_timeout = max(0.001, min(float(timeout_s),
                                               self.timeout_s))
        # Archived predictions are inspected without invoking a provider.
        from or_harness.world_model.strategy_prediction import (
            STRATEGY_OUTCOME_PROTOCOL_VERSION,
            JOINT_STRATEGY_OUTCOME_PROTOCOL_VERSION, system_prompt_for_request,
        )
        from or_harness.world_model.request_budget import (
            strip_request_diagnostics,
        )
        # The budget diagnostics are LOCAL: never serialize them onto the
        # wire, whatever caller assembled the request.
        request = strip_request_diagnostics(self.prepare_request(request))
        protocol = request.get("prediction_protocol")
        if protocol not in (STRATEGY_OUTCOME_PROTOCOL_VERSION, JOINT_STRATEGY_OUTCOME_PROTOCOL_VERSION):
            raise ValueError("unsupported prediction protocol: expected wm-so/1 or wm-so-joint/1")
        body, format_diagnostics = self._chat_body(request)
        schema = ((body.get("response_format") or {}).get("json_schema") or {}).get("schema")
        from or_harness.world_model.joint_schema import strict_json_loads, keyed_payload_to_array, JOINT_KEYED_WIRE_VERSION
        from or_harness.planning_runtime import count, stage
        with stage("request_serialization"):
            count("full_request_serializations")
            encoded_body = json.dumps(body).encode("utf-8")
        if schema is not None:
            format_diagnostics["http_body_bytes"] = len(encoded_body)
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=encoded_body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST")
        started = time.monotonic()
        try:
            from or_harness.deadline_http import read_url
            raw = read_url(req, timeout=effective_timeout, deadline=deadline,
                           phase="planning").decode("utf-8", "replace")
            latency = time.monotonic() - started
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:500]
            except Exception:
                pass
            raise ProviderError(
                f"HTTP {exc.code}: {detail or exc.reason}",
                latency_s=time.monotonic() - started, diagnostics=format_diagnostics) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"request failed: {exc}", latency_s=time.monotonic() - started,
                                diagnostics=format_diagnostics) from exc
        try:
            envelope = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"non-JSON response: {exc}", latency_s=latency, diagnostics=format_diagnostics) from exc
        choices = envelope.get("choices") or []
        if not choices:
            raise ProviderError("response has no choices", usage=envelope.get("usage"), latency_s=latency,
                                diagnostics=format_diagnostics)
        first = choices[0]
        content = first.get("message", {}).get("content")
        # ``finish_reason`` is the AUTHORITATIVE evidence of how the answer
        # ended. A MISSING field is recorded as ``None`` — never assumed to
        # mean the model stopped on purpose.
        finish_reason = first.get("finish_reason")
        usage = envelope.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = details.get("reasoning_tokens")
        payload = None
        parse_error = None
        if isinstance(content, str):
            if content.strip():
                cleaned = _strip_code_fence(content)
                try:
                    payload = strict_json_loads(cleaned)
                except ValueError as exc:
                    format_diagnostics["strict_parse_error"] = str(exc)[:500]
                    parse_error = f"model content is not valid JSON: {exc}"
                else:
                    if schema is not None:
                        try:
                            payload = keyed_payload_to_array(payload, request, schema,
                                                             diagnostics=format_diagnostics)
                        except ValueError as exc:
                            format_diagnostics["schema_validation_error"] = str(exc)[:500]
                            parse_error = f"model content violates keyed JSON Schema: {exc}"
                            payload = None
            else:
                parse_error = ("model content is empty: the endpoint "
                               "returned no answer text")
        elif content is None:
            parse_error = "model returned no content"
        else:
            # Some endpoints return a structured content list rather than a
            # string. Reported honestly instead of being coerced.
            parse_error = (f"model content has unexpected type "
                           f"{type(content).__name__}")
        raw_content_chars = len(content) if isinstance(content, str) else None
        if content is None:
            content_kind = "null"
        elif isinstance(content, str):
            content_kind = "empty" if not content.strip() else "text"
        else:
            content_kind = type(content).__name__
        result = {
            "payload": payload,
            # The FULL usage object is passed through: the token口径
            # (prompt + completion, with reasoning/cached as sub-facts) is
            # decided ONCE in ``world_model.usage``, not here. Keeping
            # ``prompt_tokens`` in the block is what closed the "completion
            # only" gap — it was parsed and then discarded before.
            "usage": dict(usage) if usage else None,
            "error": parse_error,
            "latency_s": latency,
            # Everything a reader needs to tell WHY a call produced no
            # usable answer, without re-running it or reading today's
            # config. Counts only — the reasoning TEXT is never retained.
            "diagnostics": {
                **format_diagnostics,
                "finish_reason": finish_reason,
                "content_kind": content_kind,
                "raw_content_chars": raw_content_chars,
                "reasoning_tokens": reasoning_tokens,
                "completion_tokens": usage.get("completion_tokens"),
                # Request construction alone cannot verify server enforcement.
                "thinking_budget_enforcement": (
                    "unverified" if self.thinking_token_budget is not None else "not_requested"),
                "effective": {
                    # Adapter request configuration, not observed server limits.
                    "max_tokens": self.max_output_tokens,
                    "thinking_token_budget": self.thinking_token_budget,
                    "chat_template_kwargs": body.get("chat_template_kwargs"),
                    "temperature": self.temperature,
                    "timeout_s": effective_timeout,
                    "provider_timeout_s": self.timeout_s,
                    "hard_deadline_enforced": deadline is not None,
                    "model": self.model,
                },
            },
        }
        if (protocol == JOINT_STRATEGY_OUTCOME_PROTOCOL_VERSION
                and _truthy_env("OR_WM_DUMP_FAILED_RESPONSE")
                and isinstance(content, str) and content.strip()):
            result = _DiagnosticChatResult(result)
            result._final_answer_text = content
        return result
