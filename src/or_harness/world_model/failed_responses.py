"""Opt-in host diagnostics, never prediction/knowledge artifacts.

OR_WM_FAILED_RESPONSE_DIR is required when raw capture is enabled. It must
be an absolute, private directory outside OR_HARNESS_HOME, excluded from
the solving Agent's filesystem/mounts. Mode 0700 does NOT isolate processes
sharing a UID: the deployment must enforce that host/Agent boundary.
SafePythonExecutor does not mount the host home, but external Agent tools
need their own filesystem isolation. No raw answers are put in the home.
"""
import json
import os
from pathlib import Path
import tempfile

from or_harness.world_model.usage import token_breakdown


def dump_failed_response(home, *, call_id, candidates, failure, receipt, final_answer):
    """Publish one private file after a joint call failed, without overwriting.

    Callers handle failures of diagnostics separately from prediction status.
    Only allowlisted metadata and message.content are written, never the
    envelope, input context, credentials or reasoning text.
    """
    configured = os.environ.get("OR_WM_FAILED_RESPONSE_DIR", "").strip()
    if not configured:
        raise ValueError("OR_WM_FAILED_RESPONSE_DIR is required for host-only diagnostics")
    directory = Path(configured).expanduser()
    if not directory.is_absolute():
        raise ValueError("OR_WM_FAILED_RESPONSE_DIR must be an absolute host-only directory")
    directory = directory.resolve()
    memory_home = Path(home).resolve()
    if directory == memory_home or memory_home in directory.parents:
        raise ValueError("OR_WM_FAILED_RESPONSE_DIR must be outside OR_HARNESS_HOME")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.stat().st_mode & 0o077:
        raise PermissionError("failed-response directory must be private (0700)")

    usage = token_breakdown(receipt.get("usage") or {})
    record = {
        "wm_call_id": call_id,
        "task_id": candidates[0]["candidate"].get("task_id"),
        "episode_id": candidates[0]["candidate"].get("episode_id"),
        "prediction_mode": "joint", "candidate_count": len(candidates),
        "expected_candidates": [{key: row[key] for key in ("candidate_id", "candidate_digest")}
                                for row in candidates],
        "failure": dict(failure),
        "finish_reason": (receipt.get("diagnostics") or {}).get("finish_reason"),
        "usage": {key: usage[key] for key in ("prompt_tokens", "completion_tokens",
                    "reasoning_tokens", "cached_tokens", "llm_tokens", "basis")},
        "latency_s": receipt.get("latency_s"),
        "final_answer_text": final_answer,
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                prefix=f".{call_id}.", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            json.dump(record, output, ensure_ascii=False, allow_nan=False)
        os.link(temporary, directory / (call_id + ".json"))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
