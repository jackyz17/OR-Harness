"""The documented top-level ``result`` keys, one source, checked two ways.

The Skill and the command reference tell the agent which fields to read from
a command's JSON line (``result.execution_id`` and so on). Those paths used
to drift from the code with nothing to catch it: a rename in the CLI left
the docs pointing at a key that no longer existed, and an agent that
followed them read ``None``.

This module is the bridge between the two checks:

* ``docs/validation/examples/_check_docs.py`` (static) asserts that every
  ``result.<key>`` in mapped command sections and workflow stages is DECLARED here — so an
  invented key fails immediately, at the doc edit;
* ``tests/harness/test_documented_result_keys.py`` (runtime) runs each
  command against a hermetic harness and asserts every DECLARED key really
  appears in the output — so a declaration that the code does not honour
  fails in CI.

Both halves are needed: the static half catches a typo in the docs, the
runtime half catches a change in the code. Keys are TOP-LEVEL only; a
nested path (``result.report.conclusion``) is declared as ``report`` here
and its internals are the owning command's business.
"""

from __future__ import annotations

from typing import Dict, Set

#: The command sections and workflow stages identify WHICH keys matter; this map
#: records only whether a key, when cited for a command, is REQUIRED (always
#: emitted) or CONDITIONAL (emitted only under a stated condition, and noted
#: as such in the docs). The static checker requires nonempty coverage for each mapped command; this map exists to tell the test what to insist on.
#:
#: ``command -> {"required": {...}, "conditional": {...}}``. A key cited in
#: the docs that is in NEITHER set is a docs bug the runtime test reports.
DOCUMENTED_RESULT_KEYS: Dict[str, Dict[str, Set[str]]] = {
    "profile": {
        "required": {"coupling", "profile", "derivation", "environment"},
        "conditional": {"error"},
    },
    "recall": {
        "required": {"strategic_knowledge", "execution_evidence", "conditional_statistics",
                     "retrieval", "recall_budget", "profile"},
        "conditional": {"available_solver_families", "solver_advisories", "task_digest"},
    },
    "context": {
        "required": {"context_id"},
        "conditional": set(),
    },
    "plan-next": {
        # The plan object rides under ``plan``: candidates, status, ids and
        # costs are inside it, not at the top level.
        "required": {"plan", "decision_action_id", "effective_parameters","selected_prediction_id","selected_score", "authorization"},
        "conditional": {"protocol", "candidate_rejections"},
    },
    "choose-next": {
        # ``deviation`` and ``rejected`` are ALWAYS present (None / False when
        # they do not apply), so they are required, not conditional.
        "required": {"action_id", "selected", "status", "deviation", "rejected"},
        "conditional": set(),
    },
    "execute": {
        "required": {"execution_id", "execution", "action_id", "prediction_id", "status", "evidence_refs", "next"},
        "conditional": {"prediction_binding"},
    },
    "check-task": {
        "required": {"state", "report", "staged", "execution_id",
                     "action_id", "prediction_id", "g_attribution_status", "evidence_refs"},
        "conditional": {"next", "reflection_material", "verification", "g_assessment_ref"},
    },
    "record": {
        "required": {"recorded", "cost_completeness",
                     "prediction_checks", "index_sync", "execution_id"},
        "conditional": {"cost_feedback", "unrecorded_staged_executions"},
    },
    "close-episode": {
        "required": {"task_checks", "evaluations", "calibration_summary",
                     "closeout", "evidence_window", "retention",
                     "already_closed"},
        "conditional": {"entry_usage", "effect_attributions", "index_sync",
                        "rule_validation", "induction_schedule",
                        "induction_gate"},
    },
    "induce": {
        "required": {"relations"},
        "conditional": {"induction_receipt", "committed", "action", "saved", "published", "business_result",
                        "knowledge_delta", "revisions", "skipped",
                        "index_sync"},
    },
    "induction-material": {
        "required": {"count", "material", "existing_knowledge", "budget"},
        "conditional": {"tasks", "n_distinct_tasks", "check_states",
                        "total_completed", "n_attempts", "cross_task_hint",
                        "guidance", "related_history"},
    },
    "induction-status": {
        "required": {"completed", "pending_ids", "signal_counts", "observation_counts"},
        "conditional": set(),
    },
    "inspect": {
        "required": {"bank"},
        "conditional": {"count", "recommendations", "entries", "evaluation",
                        "evaluations", "prediction", "online_gains",
                        "n_predictions", "predictions", "utility",
                        "status_view", "forward_calibration", "rule_history"},
    },
}


def required_keys(command: str) -> Set[str]:
    """The keys ``command`` must ALWAYS emit (empty when not covered)."""
    entry = DOCUMENTED_RESULT_KEYS.get(command)
    return set(entry["required"]) if entry else set()


def declared_keys(command: str) -> Set[str]:
    """Every key the docs may cite for ``command`` (required + conditional)."""
    entry = DOCUMENTED_RESULT_KEYS.get(command)
    if not entry:
        return set()
    return set(entry["required"]) | set(entry["conditional"])


def all_declared_keys() -> Set[str]:
    """Every key any command declares, for the static doc scan."""
    keys: Set[str] = set()
    for entry in DOCUMENTED_RESULT_KEYS.values():
        keys |= set(entry["required"]) | set(entry["conditional"])
    return keys

# Explicit command ownership; no dependency on an obsolete workflow table.
RESULT_DOC_SECTIONS = {
    command: ("references/commands.md", "### `orx " + command)
    for command in ("profile", "recall", "context", "execute", "check-task", "record",
                    "close-episode", "induction-material", "induce", "induction-status", "inspect", "choose-next")
}
RESULT_DOC_SECTIONS["plan-next"] = ("references/commands.md", "### `orx [--world-model")

SKILL_RESULT_STAGES = {
    "### 1.": ("profile", "recall"),
    "### 2.": ("plan-next",),
    "### 3a.": ("execute",),
    "### 3b.": ("execute", "check-task", "record"),
    "### 4.": ("close-episode",),
    "### 5.": ("induction-material", "induce", "induction-status"),
}


def result_mentions(root):
    """Return actual command-owned result mentions, failing closed on gaps."""
    import re
    covered, problems = {}, []
    for command, (doc, marker) in RESULT_DOC_SECTIONS.items():
        path = root / doc
        text = path.read_text() if path.exists() else ""
        if marker not in text:
            problems.append(f"{command}: missing documented result section {doc} {marker}")
            continue
        section = text[text.index(marker):]
        section = re.split(r"\n#{2,3} ", section, maxsplit=1)[0]
        keys = set(re.findall(r"result\.([a-z_][a-z0-9_]*)", section)) - {"json"}
        if not keys:
            problems.append(f"{command}: empty result coverage in {doc}")
        unknown = keys - declared_keys(command)
        if unknown:
            problems.append(f"{command}: undocumented result keys {sorted(unknown)} in {doc}")
        covered[command] = keys
    if not covered or not any(covered.values()):
        problems.append("result check has zero coverage")
    skill = root / "SKILL.md"
    text = skill.read_text() if skill.exists() else ""
    for marker, commands in SKILL_RESULT_STAGES.items():
        if marker not in text:
            problems.append(f"SKILL.md missing workflow stage {marker}")
            continue
        section = text[text.index(marker):]
        section = re.split(r"\n#{2,3} ", section, maxsplit=1)[0]
        allowed = set().union(*(declared_keys(c) for c in commands))
        keys = set(re.findall(r"result\.([a-z_][a-z0-9_]*)", section)) - {"json"}
        if keys - allowed:
            problems.append(f"SKILL.md {marker}: wrong command result keys {sorted(keys - allowed)}")
    return covered, problems
