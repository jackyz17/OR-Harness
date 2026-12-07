"""A cancellable stdlib HTTP read, including DNS/connect/slow response bodies.

The disposable transport process owns no harness/store/index. Credentials and
payload travel over stdin, never argv. communicate(timeout=...) enforces the
absolute monotonic deadline independently of urllib's per-operation timeout.
No worker pool, retries, global signals or shared scheduling state.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Optional


def read_url(request: urllib.request.Request, *, timeout: float,
             deadline: Optional[float] = None,
             phase: str = "preprocessing") -> bytes:
    # Keep the unbudgeted API (including embedding-index rebuilds) unchanged.
    if deadline is None:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    from or_harness.deadline import check_deadline, remaining, PlanningDeadlineExceeded
    check_deadline(deadline, phase)
    payload = json.dumps({
        "url": request.full_url, "method": request.get_method(),
        "headers": dict(request.header_items()),
        "body": base64.b64encode(request.data or b"").decode("ascii"),
        "timeout": min(timeout, remaining(deadline, phase)),
    }).encode("utf-8")
    check_deadline(deadline, phase)
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--transport"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        try:
            output, _ = process.communicate(payload, timeout=remaining(deadline, phase))
        except subprocess.TimeoutExpired:
            raise PlanningDeadlineExceeded(phase) from None
        check_deadline(deadline, phase)
        if process.returncode != 0:
            raise urllib.error.URLError("HTTP transport exited without a response")
        result = json.loads(output)
        if result["kind"] == "http_error":
            raise urllib.error.HTTPError(request.full_url, result["code"],
                result["reason"], result["headers"],
                io.BytesIO(base64.b64decode(result["body"])))
        if result["kind"] != "ok":
            raise urllib.error.URLError(result.get("detail", "HTTP transport failed"))
        raw = base64.b64decode(result["body"])
        check_deadline(deadline, phase)
        return raw
    finally:
        # Cancellation (including KeyboardInterrupt) must leave no socket or
        # unreaped transport. Never abandon a running executor/thread.
        if process.poll() is None:
            process.kill()
        process.communicate()
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                pipe.close()


def _transport() -> None:
    message = json.loads(sys.stdin.buffer.read())
    request = urllib.request.Request(message["url"],
        data=base64.b64decode(message["body"]), headers=message["headers"],
        method=message["method"])
    try:
        with urllib.request.urlopen(request, timeout=message["timeout"]) as response:
            result = {"kind": "ok", "body": base64.b64encode(response.read()).decode("ascii")}
    except urllib.error.HTTPError as exc:
        try:
            result = {"kind": "http_error", "code": exc.code, "reason": str(exc.reason),
                "headers": dict(exc.headers),
                "body": base64.b64encode(exc.read()).decode("ascii")}
        finally:
            exc.close()
    except Exception as exc:
        result = {"kind": "error", "detail": f"{type(exc).__name__}: {exc}"}
    sys.stdout.buffer.write(json.dumps(result).encode("utf-8"))


if __name__ == "__main__":
    _transport()
