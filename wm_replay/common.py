"""Stable experiment identities, atomic output and explicit configuration."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from . import __version__


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as output:
            output.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as output:
            for value in values:
                output.write(encoded(value) + "\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def outside_source(path, home):
    path = Path(path).expanduser().resolve()
    if home:
        source = Path(home).expanduser().resolve()
        if path == source or source in path.parents:
            raise ValueError("replay output must be outside the protected source home")
    return path


def check_credentials(value):
    """Keep credential values out of manifests; only environment names belong here."""
    if isinstance(value,dict):
        for key,item in value.items():
            if key.lower() in ("api_key","authorization","cookie","password","access_token"):
                raise ValueError("credentials must be configured through api_key_env")
            if key=="base_url":
                from urllib.parse import urlsplit
                parsed=urlsplit(item)
                if parsed.username or parsed.password or parsed.query:
                    raise ValueError("base_url cannot contain credentials or query parameters")
            check_credentials(item)
    elif isinstance(value,list):
        for item in value:
            check_credentials(item)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def framework_identity(expected=None):
    import or_harness
    root = Path(or_harness.__file__).resolve().parents[2]
    sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if expected and expected != sha:
        raise ValueError(f"framework commit mismatch: expected {expected}, imported {sha}")
    source = root / "src/or_harness"
    hashes = {str(p.relative_to(source)): file_hash(p) for p in sorted(source.rglob("*.py"))}
    return {"commit": sha, "source_root": str(source), "source_digest": digest(hashes),
            "component_version": __version__,
            "component_source_digest": digest({p.name:file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))})}


@contextmanager
def material_environment(config):
    """Used before worker threads. Provider variants never mutate process env."""
    settings = config.get("material_env") or {}
    allowed = {"OR_HARNESS_INPUT_BUDGET_TOKENS", "OR_HARNESS_HISTORY_POOL", "OR_HARNESS_HISTORY_MAX_CASES",
               "OR_HARNESS_GCR_EVIDENCE_CHARS", "OR_HARNESS_WM_NUMERICAL_ANCHORS",
               "OR_HARNESS_WM_ATTEMPT_CHANGES", "OR_HARNESS_WM_MAX_ATTEMPT_CHANGES", "OR_CALIBRATION_WINDOW"}
    if set(settings) - allowed:
        raise ValueError("unsupported material_env keys")
    before = dict(os.environ)
    try:
        for key, value in settings.items():
            os.environ[key] = str(value)
        yield
    finally:
        for key in settings:
            if key in before:
                os.environ[key] = before[key]
            else:
                os.environ.pop(key, None)
