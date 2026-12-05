"""Doc consistency check: every CLI flag and Python symbol the docs promise.

Run from the repo root:

    PYTHONPATH=src python3 docs/validation/examples/_check_docs.py

It fails (non-zero exit) when a documented flag does not exist in the real
parser, or when a documented import is not importable. This is the guard
against documentation drifting ahead of the code.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from or_harness.cli import build_parser  # noqa: E402

#: The documents an outer agent loads at runtime. These must stay free of
#: development history and must only name commands that really exist.
AGENT_FACING_DOCS = [
    "SKILL.md", "references/commands.md", "references/modeling.md",
    "references/strategy_outcome.md", "references/self_check.md",
    "references/episode_closeout.md", "references/world_model_contract.md",
    "references/induction.md",
]

#: Runnable examples the docs may point at. They are scripts, not prose, so
#: they are checked for EXISTENCE and (by the test suite) for running clean.
DOCUMENTED_EXAMPLES = [
    "docs/validation/examples/no_catalog.py",
    "docs/validation/examples/task_check.py",
    "docs/validation/examples/episode_closeout.py",
    "docs/validation/examples/strategy_outcome.py",
    "docs/validation/examples/prediction_context.py",
    "docs/validation/examples/contract_roundtrip.py",
    "docs/validation/examples/method_evidence.py",
    "docs/validation/examples/linkage_attribution.py",
    "docs/validation/examples/usage_accounting.py",
    "docs/validation/examples/capability_gain.py",
    "docs/validation/examples/capability_followup.py",
    "docs/validation/examples/end_to_end.py", "docs/validation/examples/unified_solving.py",
    "docs/validation/run_review_eight_demo.py",
]

#: (command, [flags]) that the docs tell an agent to use.
DOCUMENTED_FLAGS = [
    ("contract", ["--kind", "--payload", "--task", "--spec", "--episode",
                  "--benefit", "--cost", "--risk"]),
    ("profile", ["--task", "--cir", "--allow-empty-cir"]),
    ("recall", ["--task", "--top", "--exclude", "--candidate",
                "--memory-mode", "--include-unverified"]),
    ("predict-cost", ["--task", "--strategy"]),
    ("execute", ["--task", "--strategy", "--code", "--workspace", "--solver",
                 "--episode", "--prediction", "--config", "--used-entry-ids"]),
    ("choose-next", ["--decision", "--prediction", "--chosen", "--rejected",
                     "--note"]),
    ("bind-strategy", ["--prediction", "--action"]),
    ("close-episode", ["--task", "--episode", "--terminal",
                       "--finish-action", "--finish", "--min-samples"]),
    ("calibration", ["--min-samples", "--rebuild"]),
    ("archive-calibration", ["--dry-run"]),
    ("enforce-window", ["--window-episodes", "--open-grace-days",
                        "--dry-run"]),
    ("check-task", ["--check", "--episode"]),
    ("induce", ["--strategy", "--dry-run", "--force",
                "--note", "--verify", "--relation", "--review", "--submission",
                "--induction-id", "--attribute-effect"]),
    ("plan-next", ["--task", "--episode", "--candidates", "--horizon",
                   "--max-calls", "--time-budget",
                   "--benefit-kind", "--benefit-metric",
                   "--benefit-unit", "--cost-scales", "--resume"]),
    ("induction-material", ["--induction-id", "--strategy", "--task", "--limit", "--cursor",
                            "--related-top-k", "--purpose", "--query", "--executions", "--view", "--episode"]),
    ("induction-status", ["--task", "--episode"]),
    ("inspect", ["--bank", "--task", "--evaluation", "--prediction", "--entry", "--execution", "--rule-version", "--value"]),
    ("snapshot", ["--task", "--episode"]),
    ("action", ["--report", "--task", "--amend-cost", "--cost"]),
    ("budget", ["--task", "--episode", "--declare"]),
    ("record", ["--execution", "--from-staged", "--discard-staged",
                "--record-file", "--override", "--override-mode",
                "--override-source", "--force", "--usage-file",
                "--usage-source", "--prediction", "--method",
                "--method-actual", "--session", "--reason", "--cancelled",
                "--attempted-execution"]),
    ("amend-cost", ["--override", "--mode", "--source", "--force"]),
    ("retire", ["--entry", "--reason"]),
    ("exclude-execution", ["--execution", "--reason", "--superseded-by"]),
    ("restore-execution", ["--execution", "--reason"]),
    ("rebuild-index", ["--layer", "--dry-run"]),
    ("context", ["--task", "--episode", "--top", "--cir",
                 "--math", "--include-unverified", "--context-id",
                 "--no-persist", "--audit"]),
    ("maintain-snapshots", ["--apply", "--backup", "--vacuum", "--expire-open-days"]),
    ("fork-memory", ["--destination"]),
]

#: Global flags the docs promise.
DOCUMENTED_GLOBAL_FLAGS = ["--home", "--world-model", "--wm-timeout",
                           "--wm-max-tokens",
                           "--alpha",
                           "--beta", "--gamma", "--cost-weights"]

#: Python imports the docs use.
DOCUMENTED_IMPORTS = [
    ("or_harness.api", ["ORHarness"]),
    ("or_harness.world_model", [
        "StrategyOutcomePrediction",
        "CandidateRef", "BenefitEstimate", "ExpectedCost", "RiskStatement",
        "UncertaintyStatement", "PredictionTrace", "EvidenceRef",
        "HarnessCapabilityEvidence",
        "BaselineStatement", "ExpectedChange",
        "VerificationCondition", "CONTRACT_VERSION",
        "LEGACY_CONTRACT_VERSION", "detect_payload_version",
        "legacy_prediction_view", "load_contract_payload",
        "validate_strategy_outcome",
        "StrategyExecutionWindow",
        "build_execution_window", "window_id_for",
        "PredictionServiceStatus", "SERVICE_IMPLEMENTED_KINDS",
        "LEGACY_UNMAPPABLE_SCOPES", "contract_status_from_legacy_status",
        "parse_window_id", "window_identity_problems",
        "PredictionContext", "JointProblemRepresentation", "MathAttributes",
        "RetrievalView", "UnsupportedContextVersion",
        "PREDICTION_CONTEXT_VERSION", "JOINT_REPRESENTATION_VERSION",
        "MATH_ATTRIBUTE_ORIGINS", "EVIDENCE_CLASSES",
        "build_context", "build_joint_representation", "build_retrieval_view",
        "capability_evidence_with_sources", "capability_version",
        "classify_evidence",
        "context_identity_problems", "dedupe_evidence",
        "evidence_identity", "frozen_knowledge_available",
        "frozen_knowledge_view",
        "math_attributes", "memory_content_digest", "resolve_effective_cir",
        "retrieval_reuse_problems", "snapshot_conditions",
        "snapshot_from_context", "structure_problems",
        "task_with_effective_cir", "effective_input_version",
        "STRATEGY_OUTCOME_PROTOCOL_VERSION", "StrategyOutcomeService",
        "build_strategy_outcome_request", "parse_strategy_outcome_payload",
        # episode close-out and experience calibration (M4)
        "EPISODE_CLOSEOUT_VERSION", "CALIBRATION_SUMMARY_VERSION",
        "EPISODE_TERMINAL_STATES", "DEFAULT_MIN_CALIBRATION_SAMPLES",
        "EVENT_VOCABULARY_VERSION", "OBSERVABLE_RISK_EVENTS",
        "RETIRED_RISK_EVENTS", "PUBLISHED_SUMMARY_KEY",
        "CalibrationPolicy", "EpisodeCloseout", "RealOutcomeSummary",
        "StrategyPredictionEvaluation", "close_episode",
        "summarize_real_outcome", "evaluate_strategy_prediction",
        "build_calibration_summary", "calibration_summary_for_context",
        "calibration_window", "published_calibration_summary",
        "republish_calibration", "republish_if_in_window",
        "observe_episode_events", "archive_calibration_detail",
        "maybe_auto_archive", "episode_closeout_record",
    ]),
    ("or_harness.world_model.contracts", ["LEGACY_UNMAPPABLE"]),
]


def _command_flags(parser, command: str) -> set:
    for action in parser._actions:
        if hasattr(action, "choices") and action.choices \
                and command in action.choices:
            return {opt for sub in action.choices[command]._actions
                    for opt in sub.option_strings}
    raise AssertionError(f"command {command!r} not found in the parser")


def _all_commands(parser) -> set:
    out: set = set()
    for action in parser._actions:
        choices = getattr(action, "choices", None)
        if choices:
            out |= set(choices.keys() if hasattr(choices, "keys")
                       else choices)
    return out


#: `orx <command>` invocations the docs use, as (file, command) pairs. A
#: command named in prose but absent from the real parser is drift.
def _documented_orx_commands(text: str) -> set:
    return {m.group(1) for m in
            re.finditer(r"orx\s+([a-z][a-z0-9-]+)", text)}


def _check_frontmatter(path: Path) -> list:
    """The Skill frontmatter must be minimal and well-formed."""
    failures = []
    if not path.is_file():
        return [f"{path.name} is missing"]
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return [f"{path.name} does not start with YAML frontmatter"]
    end = text.find("\n---\n", 4)
    if end == -1:
        return [f"{path.name} frontmatter is not terminated"]
    block = text[4:end]
    keys = [line.split(":", 1)[0].strip()
            for line in block.splitlines()
            if line and not line.startswith((" ", "\t", "#"))
            and ":" in line]
    for required in ("name", "description"):
        if required not in keys:
            failures.append(f"{path.name} frontmatter is missing {required!r}")
    extra = [k for k in keys if k not in ("name", "description")]
    if extra:
        failures.append(
            f"{path.name} frontmatter has unnecessary keys {extra}: the "
            "skill spec needs only name + description")
    if "description" in keys:
        desc_start = block.find("description:")
        desc = block[desc_start:]
        if len(desc.strip()) < 200:
            failures.append(
                f"{path.name} description is too short to trigger reliably")
    return failures


def _check_skill_result_table(root=ROOT) -> list:
    """Check current explicit sections, including nonempty command coverage."""
    from _result_keys import result_mentions
    return result_mentions(root)[1]


def _anchors(text):
    # Fenced code can contain Python comments which are not Markdown headings.
    text = re.sub(r"(?ms)^(```|~~~).*?^\1[^\n]*$", "", text)
    found, duplicates = set(), {}
    for heading in re.findall(r"(?m)^#{1,6} (.+)$", text):
        slug = re.sub(r"[^\w\s-]", "", heading.lower()).strip().replace(" ", "-")
        suffix = duplicates.get(slug, 0)
        duplicates[slug] = suffix + 1
        found.add(slug + (f"-{suffix}" if suffix else ""))
    return found


# Critical, complementary operating material; these are resources, not prose style.
RUNTIME_REQUIRED = {
    "SKILL.md": ["### 1. Prepare", "### 2. Select", "### 3a.", "### 3b.",
                 "### 4. Commit", "### 5. Run offline induction"],
    "references/modeling.md": ["## Complete task and CIR example", "### Evidence levels", "### Shape contract",
        "### Validation", "### Health", "## File input and isolation", "## Optional GAMS-style model syntax"],
    "references/self_check.md": ["### Layer 1", "### Layer 2", "### B018", "### 0087", "### 0312",
        "### A failed verification script", "## Failed, insufficient and erroneous checks", "### Independent verification payload"],
    "references/episode_closeout.md": ["### G attribution evidence", "method_fidelity", "failure_source", "acceptance_scope",
        "acceptance_id", "source", "assessment", "evidence_refs", "evidence_status", "agent_insufficient", "invalid_standard"],
    "references/world_model_contract.md": ["## 1. Prediction inputs", "## 4. Inspect a prediction", "## Context reuse and expiry",
        "ContextExpired", "history_released", "degraded.reason"],
    "references/strategy_outcome.md": ["## 1. Plan and select", "## 2. Propose candidates", "## 3. Score",
        "## 4. Budgets", "## 5. Associating", "execution_refusal_reason"],
    "references/induction.md": ["## Take a required review", "### Review decisions", "### Keep the hypothesis outcome",
        "### Durable knowledge", "### Match the verification claim", "## Minimal submissions", "## Read material",
        "### Generalize", "### Induce implementation", "### Modeling example · Fixed setup costs in SIRL IndustryOR",
        "### New or substantively revised", "### Already covered", "### Insufficient material", "## Existing-entry use and utility",
        "new_rule", "revision", "evidence_added", "already_covered", "no_new_knowledge", "insufficient_evidence"],
}


def check_runtime_docs(root=ROOT):
    """Validate links/anchors and the complete eight-file runtime boundary."""
    import json
    from urllib.parse import unquote
    root = Path(root).resolve()
    allowed = {(root / name).resolve() for name in AGENT_FACING_DOCS}
    failures = []
    for name in AGENT_FACING_DOCS:
        path = root / name
        if not path.is_file():
            failures.append(f"missing runtime file: {name}")
            continue
        text = path.read_text()
        for marker in RUNTIME_REQUIRED.get(name, []):
            if marker not in text:
                failures.append(f"{name}: missing required runtime contract {marker}")
        # No fallback to repository documentation or development executables.
        if re.search(r"(?:docs/|src/|tests/|README(?:_zh)?\.md|references/examples/|host_operations\.md|snapshot_lifecycle\.md|concepts\.md)", text):
            failures.append(f"{name}: development resource dependency in runtime text")
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if "://" in target or target.startswith("mailto:"):
                continue
            file, _, anchor = unquote(target).partition("#")
            resolved = (path.parent / file).resolve() if file else path.resolve()
            if resolved not in allowed:
                failures.append(f"{name}: link leaves runtime package: {target}")
            elif not resolved.is_file():
                failures.append(f"{name}: missing link target: {target}")
            elif anchor and anchor not in _anchors(resolved.read_text()):
                failures.append(f"{name}: missing heading anchor: {target}")
        for block in re.findall(r"(?ms)^```json\n(.*?)^```", text):
            try:
                json.loads(block)
            except ValueError as error:
                failures.append(f"{name}: invalid JSON example: {error}")
    references = root / "references"
    if references.exists():
        extra = [p.relative_to(root).as_posix() for p in references.rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and p.resolve() not in allowed]
        if extra:
            failures.append(f"unexpected runtime reference files: {sorted(extra)}")
    return failures


def check_documented_cli(root, parser):
    """Check command names and flags in explicit CLI headings."""
    failures = []
    real = _all_commands(parser)
    globals = {o for a in parser._actions for o in a.option_strings}
    for doc in AGENT_FACING_DOCS:
        path = Path(root) / doc
        if not path.exists():
            continue
        text = path.read_text()
        for command in _documented_orx_commands(text) - real:
            failures.append(f"{doc}: unknown orx command {command}")
        for heading in re.findall(r"(?m)^#{2,4} `(orx .+)`", text):
            words = re.findall(r"[a-z][a-z0-9-]*", heading)
            command = next((word for word in words if word in real), None)
            if not command:
                failures.append(f"{doc}: no installed command in {heading}")
                continue
            flags = set(re.findall(r"--[a-z][a-z0-9-]*", heading))
            unknown = flags - _command_flags(parser, command) - globals
            if unknown:
                failures.append(f"{doc}: {command} unknown flags {sorted(unknown)}")
    return failures


def main() -> int:
    import argparse
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--runtime-root", type=Path, default=ROOT,
                         help="validate only the deployed SKILL.md/references package")
    args = options.parse_args()
    runtime = args.runtime_root.resolve()
    failures = check_runtime_docs(runtime)
    parser = build_parser()
    globals_present = {opt for action in parser._actions
                       for opt in action.option_strings}
    for flag in DOCUMENTED_GLOBAL_FLAGS:
        if flag not in globals_present:
            failures.append(f"global flag {flag} documented but missing")

    for command, flags in DOCUMENTED_FLAGS:
        present = _command_flags(parser, command)
        for flag in flags:
            if flag not in present:
                failures.append(
                    f"`orx {command} {flag}` documented but missing")
        print(f"orx {command:26s} {len(flags):2d} documented flags OK")

    for module_name, symbols in DOCUMENTED_IMPORTS:
        module = __import__(module_name, fromlist=symbols)
        for symbol in symbols:
            if not hasattr(module, symbol):
                failures.append(f"{module_name}.{symbol} documented but "
                                "not importable")
        print(f"{module_name:40s} {len(symbols):2d} symbols OK")

    # The Skill frontmatter must be minimal and well-formed.
    for problem in _check_frontmatter(runtime / "SKILL.md"):
        failures.append(problem)
    print("SKILL.md frontmatter                       OK")

    # Every `orx <command>` the agent-facing docs mention must exist.
    real_commands = _all_commands(parser)
    for doc in AGENT_FACING_DOCS:
        path = runtime / doc
        if not path.exists():
            continue
        named = _documented_orx_commands(path.read_text(encoding="utf-8"))
        unknown = sorted(c for c in named if c not in real_commands)
        for command in unknown:
            failures.append(f"{doc} mentions `orx {command}`, which does "
                            "not exist")
    print(f"orx command names across docs              OK")

    # Development history must not live in the agent-facing Skill. Only
    # unambiguous milestone markers are flagged — a domain name like a
    # production mode "M1" is not development history.
    history_pattern = re.compile(
        r"(?:world-model\s+M[0-9]\b|\(M[0-9]\)|\bPhase\s+[0-9]\b|"
        r"\bM[0-9]\s+note\b|\bdeferred to\s+M[0-9]\b|"
        r"\bwaits for\s+M[0-9]\b|\blands in\s+M[0-9]\b)")
    for doc in AGENT_FACING_DOCS:
        path = runtime / doc
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for match in history_pattern.finditer(text):
            failures.append(
                f"{doc} carries development-history reference "
                f"{match.group(0)!r}: milestones belong in git history, not "
                "in the runtime Skill")
    print("no milestone/history references            OK")

    # Every markdown link target in the agent-facing docs must exist.
    for doc in AGENT_FACING_DOCS:
        path = runtime / doc
        if not path.exists():
            failures.append(f"{doc} is missing")
            continue
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#]+\.(?:md|py))\)", text):
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                failures.append(f"{doc} links to missing {target}")
        print(f"{doc:44s} links OK")

    # Explicit command sections and workflow stages identify result ownership.
    # Checking mapped command sections and actual workflow stages
    # keeps the check precise: a key cited for a command must be declared for
    # that command, and the runtime half proves the command really emits it.
    failures.extend(_check_skill_result_table(runtime))
    failures.extend(check_documented_cli(runtime, parser))
    from _result_keys import result_mentions
    coverage, _ = result_mentions(runtime)
    print(f"result coverage: {len(coverage)} commands, {sum(map(len, coverage.values()))} actual mentions")
    from _result_keys import declared_keys as _declared_for, \
        all_declared_keys as _all_keys
    print(f"documented result keys ({len(_all_keys())})            OK")

    # The runnable examples the docs promise must be present.
    for example in DOCUMENTED_EXAMPLES:
        if not (ROOT / example).exists():
            failures.append(f"documented example {example} is missing")
    print(f"runnable examples                         "
          f"{len(DOCUMENTED_EXAMPLES)} present")

    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nAll documented flags, symbols and links exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
