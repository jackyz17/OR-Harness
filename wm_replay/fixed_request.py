"""Preserve captured User Prompt bytes and the complete candidate identity set."""
import copy
import json
from pathlib import Path
import zipfile

from .common import digest, finite


def bundles(path):
    path = Path(path)
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            pairs = [(name, archive.read(name)) for name in sorted(archive.namelist())
                     if name.endswith(("02_request_full.json", ".http.json"))]
    elif path.is_dir():
        paths = sorted(set(path.rglob("02_request_full.json")) | set(path.rglob("*.http.json")))
        pairs = [(str(p.relative_to(path)), p.read_bytes()) for p in paths]
    else:
        pairs = [(path.name, path.read_bytes())]
    result = []
    if not pairs:
        raise ValueError("no complete HTTP request bundles found")
    for name, raw in pairs:
        body = json.loads(raw)
        user = [m for m in body.get("messages") or [] if m.get("role") == "user"]
        if len(user) != 1 or not isinstance(user[0].get("content"), str):
            raise ValueError("one captured user message is required")
        request = json.loads(user[0]["content"])
        if [m.get("role") for m in body.get("messages") or []] != ["system","user"]:
            raise ValueError("captured WM request must have one system followed by one user message")
        if request.get("prediction_protocol") not in ("wm-so/1", "wm-so-joint/1"):
            raise ValueError("unsupported captured WM protocol")
        result.append({"sample_id": digest([name, body])[:24], "mode": "fixed",
                       "capture": name, "body": body, "request": request, "labels": {},
                       "source_hash": digest(body), "user_hash": digest(user[0]["content"])})
    return result


def vary(body, group, base_dir):
    result = copy.deepcopy(body)
    for field in ("model", "temperature", "top_p", "seed", "max_tokens"):
        if field in group:
            result[field] = group[field]
    if group.get("system_prompt"):
        prompt = (Path(base_dir) / group["system_prompt"]).resolve().read_text()
        systems = [m for m in result["messages"] if m["role"] == "system"]
        if len(systems) != 1:
            raise ValueError("one system message is required")
        systems[0]["content"] = prompt
    if "thinking_token_budget" in group:
        budget = group["thinking_token_budget"]
        if type(budget) is not int or budget < 0 or budget >= result["max_tokens"]:
            raise ValueError("thinking budget must be non-negative and below max_tokens")
        result["chat_template_kwargs"] = {**result.get("chat_template_kwargs", {}), "enable_thinking": True}
        result["thinking_token_budget"] = budget
        if result.get("enable_thinking") is False:
            result["enable_thinking"] = True
    if "enable_thinking" in group:
        enabled = group["enable_thinking"]
        if type(enabled) is not bool:
            raise ValueError("enable_thinking must be boolean")
        if not enabled and "thinking_token_budget" in group:
            raise ValueError("disabled thinking conflicts with budget")
        result["chat_template_kwargs"] = {**result.get("chat_template_kwargs", {}), "enable_thinking": enabled}
        result["enable_thinking"] = enabled
        if not enabled:
            result.pop("thinking_token_budget", None)
    budget = result.get("thinking_token_budget")
    if type(result.get("max_tokens")) is not int or result["max_tokens"] <= 0:
        raise ValueError("max_tokens must be positive")
    if budget is not None and (type(budget) is not int or budget < 0 or budget >= result["max_tokens"]):
        raise ValueError("captured thinking budget conflicts with generation budget")
    switches=[result.get("enable_thinking"),(result.get("chat_template_kwargs") or {}).get("enable_thinking")]
    if budget is not None and False in switches:
        raise ValueError("captured thinking budget conflicts with disabled thinking")
    for field in ("temperature","top_p"):
        if field in result and not finite(result[field]):
            raise ValueError(field+" must be finite")
    # Content is compared as strings so whitespace within the User Prompt survives.
    before = [m for m in body["messages"] if m["role"] != "system"]
    after = [m for m in result["messages"] if m["role"] != "system"]
    if before != after:
        raise ValueError("a fixed-request variant changed User Prompt")
    return result
