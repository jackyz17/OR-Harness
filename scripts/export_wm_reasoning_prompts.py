"""Export reproducible A/B/C prompts; never call a provider or alter Replay data.

Run from a Git checkout with its src on PYTHONPATH. Only literal prompt
assignments are read from old commits; old Python modules are never imported.
"""
import argparse
import ast
from contextlib import ExitStack
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from or_harness.world_model import strategy_prediction as strategy
from or_harness.world_model.conditions import digest
from or_harness.world_model.joint_schema import JOINT_KEYED_WIRE_VERSION
from or_harness.world_model.request_budget import measure_text

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "src/or_harness/world_model/strategy_prediction.py"
BASELINES = {"A": "b902001dbe8ab794ec39f00c777059be08a90a04",
             "B": "7263ac1189f44f4024e4348bb7d0e49d39ef18bd"}
NAMES = ("STRATEGY_OUTCOME_SYSTEM_PROMPT", "JOINT_OUTPUT_FORMAT_INSTRUCTIONS",
         "JOINT_KEYED_OUTPUT_FORMAT_INSTRUCTIONS", "JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT")
VARIANTS = {"single": {"prediction_protocol": "wm-so/1"},
            "joint-array": {"prediction_protocol": "wm-so-joint/1"},
            "joint-keyed": {"prediction_protocol": "wm-so-joint/1", "response_wire_format": JOINT_KEYED_WIRE_VERSION}}


def git_source(revision):
    return subprocess.check_output(["git", "show", revision + ":" + SOURCE], cwd=ROOT, text=True)


def literal_prompts(source):
    """Interpret only string constants, concatenation and literal str.replace."""
    values = {}
    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return value(node.left) + value(node.right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "replace" and len(node.args) == 2 and not node.keywords):
            return value(node.func.value).replace(*(value(a) for a in node.args))
        raise ValueError("unsupported prompt expression: " + ast.dump(node))
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in NAMES:
                values[name] = value(node.value)
    if set(values) != set(NAMES):
        raise ValueError("baseline does not contain all prompt variants")
    return values


def prompts_for_source(source):
    # Use the official dispatcher; protocol/wire selection is not reimplemented.
    with ExitStack() as stack:
        for name, value in literal_prompts(source).items():
            stack.enter_context(patch.object(strategy, name, value))
        return {name: strategy.system_prompt_for_request(req) for name, req in VARIANTS.items()}


def runtime_source_hash(source):
    """Fingerprint everything except the two intentionally edited prompt assignments."""
    lines = source.splitlines(keepends=True)
    remove = set()
    for node in ast.parse(source).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in
                ("STRATEGY_OUTCOME_SYSTEM_PROMPT", "JOINT_STRATEGY_OUTCOME_SYSTEM_PROMPT")):
            remove.update(range(node.lineno - 1, node.end_lineno))
    return hashlib.sha256("".join(line for i,line in enumerate(lines) if i not in remove).encode()).hexdigest()


def export(output, tokenizer=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    versions = {name: (revision, git_source(revision)) for name, revision in BASELINES.items()}
    versions["C"] = ("working-tree", (ROOT / SOURCE).read_text())
    measurement_provider = None
    if tokenizer:
        from transformers import AutoTokenizer
        from types import SimpleNamespace
        local = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, trust_remote_code=False)
        measurement_provider = SimpleNamespace(count_tokens=lambda text:len(local.encode(text, add_special_tokens=False)))
    manifest = {"format": "wm-mechanism-prompts/1", "versions": {},
                "measurement_scope": "system text only; not complete request or server-observed usage"}
    all_prompts = {}
    for version, (revision, source) in versions.items():
        prompts = prompts_for_source(source)
        all_prompts[version] = prompts
        info = {"source_revision": revision, "source_sha256":hashlib.sha256(source.encode()).hexdigest(),
                "runtime_source_sha256":runtime_source_hash(source), "variants": {}}
        for variant, prompt in prompts.items():
            filename = f"{version}.{variant}.txt"
            (output / filename).write_text(prompt)
            info["variants"][variant] = {
                "file": filename, "chars": len(prompt), "utf8_bytes":len(prompt.encode()),
                "text_sha256":hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_version": VARIANTS[variant]["prediction_protocol"] + ":" + digest(prompt),
                "token_measurement": measure_text(prompt, provider=measurement_provider)}
        manifest["versions"][version] = info
    for variant in VARIANTS:
        delta = difflib.unified_diff(all_prompts["B"][variant].splitlines(keepends=True),
            all_prompts["C"][variant].splitlines(keepends=True), fromfile=f"B.{variant}", tofile=f"C.{variant}")
        (output / f"B-to-C.{variant}.diff").write_text("".join(delta))
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", help="optional local deployment-matched tokenizer directory")
    args = parser.parse_args()
    result = export(args.output, args.tokenizer)
    print(json.dumps({v:{k:p["chars"] for k,p in info["variants"].items()}
                      for v,info in result["versions"].items()}, indent=2))
