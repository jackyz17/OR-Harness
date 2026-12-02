"""WM request configuration only; no live model or OpenClaw is invoked."""
import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from or_harness.world_model.provider import HttpChatProvider, ProviderError


class TestFiniteThinking(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "OR_WM_ENABLE_THINKING": "",
            "OR_WM_THINKING_TOKEN_BUDGET": "",
            "OR_WM_NO_RESPONSE_FORMAT": "",
        })
        env.start()
        self.addCleanup(env.stop)

    def finite(self, budget="2048", *, total=12288):
        os.environ["OR_WM_ENABLE_THINKING"] = "1"
        os.environ["OR_WM_THINKING_TOKEN_BUDGET"] = budget
        return HttpChatProvider("https://wm.invalid/v1", "Qwen3.8-27B", "test-key",
                                max_output_tokens=total)

    def capture(self, provider, *, protocol="wm-so/1", usage=None):
        if usage is None:
            usage = {"completion_tokens": 325,
                     "completion_tokens_details": {"reasoning_tokens": 291}}
        envelope = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                    "usage": usage}
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(envelope).encode())) as send:
            result = provider.predict({"prediction_protocol": protocol})
        send.assert_called_once()
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://wm.invalid/v1/chat/completions")
        return json.loads(request.data), result

    def test_finite_request_explicitly_enables_template_for_both_protocols(self):
        for protocol in ("wm-so/1", "wm-so-joint/1"):
            with self.subTest(protocol=protocol):
                body, _ = self.capture(self.finite(), protocol=protocol)
                self.assertEqual(body["model"], "Qwen3.8-27B")
                self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
                self.assertEqual(body["thinking_token_budget"], 2048)
                self.assertEqual(body["max_tokens"], 12288)
                self.assertNotIn("thinking_budget", body)

    def test_no_budget_preserves_legacy_thinking_on_wire(self):
        os.environ["OR_WM_ENABLE_THINKING"] = "1"
        for budget in (None, "", "  "):
            with self.subTest(budget=budget):
                if budget is None:
                    os.environ.pop("OR_WM_THINKING_TOKEN_BUDGET", None)
                else:
                    os.environ["OR_WM_THINKING_TOKEN_BUDGET"] = budget
                body, _ = self.capture(HttpChatProvider("https://wm.invalid/v1", "Qwen3.8-27B", "test-key"))
                self.assertNotIn("thinking_token_budget", body)
                self.assertNotIn("chat_template_kwargs", body)
                self.assertNotIn("enable_thinking", body)
                self.assertEqual(body["max_tokens"], 8192)

    def test_no_budget_preserves_legacy_thinking_off_wire(self):
        os.environ.pop("OR_WM_THINKING_TOKEN_BUDGET", None)
        for enabled in (None, "0", "false", "off"):
            with self.subTest(enabled=enabled):
                if enabled is None:
                    os.environ.pop("OR_WM_ENABLE_THINKING", None)
                else:
                    os.environ["OR_WM_ENABLE_THINKING"] = enabled
                body, _ = self.capture(HttpChatProvider("https://wm.invalid/v1", "Qwen3.8-27B", "test-key"))
                self.assertIs(body["enable_thinking"], False)
                self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
                self.assertNotIn("thinking_token_budget", body)

    def test_budget_requires_thinking_on_before_any_http_call(self):
        for enabled in ("", "0", "false", "off", "high"):
            with self.subTest(enabled=enabled), patch("urllib.request.urlopen") as send:
                os.environ["OR_WM_ENABLE_THINKING"] = enabled
                os.environ["OR_WM_THINKING_TOKEN_BUDGET"] = "2048"
                with self.assertRaisesRegex(ValueError, "OR_WM_ENABLE_THINKING"):
                    HttpChatProvider("https://wm.invalid/v1", "Qwen3.8-27B", "test-key")
                send.assert_not_called()

    def test_invalid_budgets_are_rejected(self):
        for budget in ("-1", "-2048", "2.5", "1e3", "NaN", "inf", "true", "invalid"):
            with self.subTest(budget=budget):
                with self.assertRaisesRegex(ValueError, "OR_WM_THINKING_TOKEN_BUDGET"):
                    self.finite(budget)

    def test_budget_must_leave_answer_space_in_actual_total(self):
        for budget, total in (("2048", 2048), ("2049", 2048), ("8192", 8192)):
            with self.subTest(budget=budget, total=total):
                with self.assertRaisesRegex(ValueError, "max_output_tokens"):
                    self.finite(budget, total=total)

    def test_zero_budget_is_explicit_and_does_not_replace_total(self):
        body, _ = self.capture(self.finite("0", total=1))
        self.assertEqual(body["thinking_token_budget"], 0)
        self.assertEqual(body["max_tokens"], 1)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})

    def test_strictly_smaller_budget_is_allowed_without_clamping(self):
        body, _ = self.capture(self.finite(total=2049))
        self.assertEqual(body["thinking_token_budget"], 2048)
        self.assertEqual(body["max_tokens"], 2049)

    def test_changed_output_limit_is_revalidated_before_sending(self):
        provider = self.finite()
        provider.max_output_tokens = 2048
        with patch("urllib.request.urlopen") as send:
            with self.assertRaisesRegex(ValueError, "max_output_tokens"):
                provider.predict({"prediction_protocol": "wm-so/1"})
            send.assert_not_called()

    def test_changed_thinking_switch_is_revalidated_before_sending(self):
        provider = self.finite()
        provider.enable_thinking = False
        with patch("urllib.request.urlopen") as send:
            with self.assertRaisesRegex(ValueError, "OR_WM_ENABLE_THINKING"):
                provider.predict({"prediction_protocol": "wm-so/1"})
            send.assert_not_called()

    def test_diagnostics_separate_request_from_observation(self):
        usage = {"completion_tokens": 4096,
                 "completion_tokens_details": {"reasoning_tokens": 3072}}
        body, result = self.capture(self.finite(), usage=usage)
        self.assertEqual(result["usage"], usage)
        diagnostics = result["diagnostics"]
        self.assertEqual(diagnostics["completion_tokens"], 4096)
        self.assertEqual(diagnostics["reasoning_tokens"], 3072)
        self.assertEqual(diagnostics["finish_reason"], "stop")
        self.assertEqual(diagnostics["effective"]["thinking_token_budget"], 2048)
        self.assertEqual(diagnostics["effective"]["chat_template_kwargs"], body["chat_template_kwargs"])
        self.assertEqual(diagnostics["thinking_budget_enforcement"], "unverified")

    def test_missing_reasoning_usage_is_not_invented(self):
        _, result = self.capture(self.finite(), usage={"completion_tokens": 5})
        self.assertIsNone(result["diagnostics"]["reasoning_tokens"])
        self.assertEqual(result["diagnostics"]["thinking_budget_enforcement"], "unverified")
        self.assertEqual(result["usage"], {"completion_tokens": 5})

    def test_unsupported_parameter_never_retries_without_budget(self):
        provider = self.finite()
        error = urllib.error.HTTPError("https://wm.invalid/v1/chat/completions", 400,
            "unsupported parameter", {}, io.BytesIO(b'thinking_token_budget unsupported'))
        with patch("urllib.request.urlopen", side_effect=error) as send:
            with self.assertRaises(ProviderError):
                provider.predict({"prediction_protocol": "wm-so/1"})
        send.assert_called_once()
        body = json.loads(send.call_args.args[0].data)
        self.assertEqual(body["thinking_token_budget"], 2048)

    def test_host_thinking_is_independent_and_environment_is_not_mutated(self):
        for host_mode in ("off", "high"):
            with self.subTest(host_mode=host_mode):
                os.environ["THINKING"] = host_mode
                before = dict(os.environ)
                body, _ = self.capture(HttpChatProvider("https://wm.invalid/v1", "Qwen3.8-27B", "test-key"))
                self.assertEqual(dict(os.environ), before)
                self.assertIs(body["enable_thinking"], False)
                provider = self.finite()
                before = dict(os.environ)
                body, _ = self.capture(provider)
                self.assertEqual(dict(os.environ), before)
                self.assertEqual(os.environ["THINKING"], host_mode)
                self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
                os.environ["OR_WM_ENABLE_THINKING"] = ""
                os.environ["OR_WM_THINKING_TOKEN_BUDGET"] = ""

    def test_environment_is_read_once_at_construction(self):
        provider = self.finite()
        os.environ["OR_WM_ENABLE_THINKING"] = "0"
        os.environ["OR_WM_THINKING_TOKEN_BUDGET"] = "8192"
        body, _ = self.capture(provider)
        self.assertEqual(body["thinking_token_budget"], 2048)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(provider.describe()["thinking_token_budget"], 2048)
