# Self-check detail and examples

Use [SKILL.md §3b](../SKILL.md#3b-self-check-the-answer-then-decide-to-repair-re-solve-or-commit) for the lifecycle and [commands.md §5](commands.md#5-execute-and-check) for Check fields. This reference defines mathematical sufficiency, stopping and minimal submissions.

## The two layers

### Layer 1 — necessary base check (every task)

Confirm original-task fidelity, variable domains, units and assumptions, feasibility against the important original constraints, objective correctness and evidence for the claimed conclusion. These are mathematical questions, not separate file or command requirements.

Reuse checks in `solve.py`, recorded results, constraint recomputations, derivations, credible solver status/bounds/gap and existing certificates. When these suffice, proceed to submission.

A solver's `optimal` establishes optimality of the submitted model under its assumptions and tolerances, not model-to-statement fidelity. A second solver can agree on the same wrong model. Once the correspondence, domains, feasibility and objective have been checked and credible solver evidence supports the claimed guarantee, an independent optimality certificate is not mandatory. Equal optima may have different solution vectors; check feasibility and the claimed guarantee, not vector identity. Unresolved semantic risks, nonconvexity, domain ambiguity, anomalous results or solver-reliability concerns can require a targeted check.

### Layer 2 — enhanced verification only when needed

**Stop mathematical verification and submit when the base questions and claimed conclusion have sufficient evidence, with no unresolved concrete doubt that could materially change the answer.** Otherwise choose the lowest-cost method that resolves the specific doubt; distinct doubts may need distinct checks.

Strategic knowledge rules are scoped experience, not mandatory checklists:
- Adopt a recalled rule only when its `when` premises and structural scope actually hold; never execute all recommendations merely because a rule is `verified`.
- Do not regenerate equivalent proofs just to satisfy a rule when existing evidence is already sufficient.
- When multiple rules request the same verification operation, reuse one shared check/evidence.
- When one verification method fails to produce usable evidence, select only the minimal necessary fallback for the actual proof gap rather than expanding checks indefinitely.

Independent/dual/enumeration certificates, continuous relaxations, dual-domain solves, independent bounds, another solver or model, `verify.py`, `verification.json`/`--verification`, and Check fields such as `reference_objective`, `reference_status`, `integer`, `recompute_objective` and `semantic_probe` are options, not a cumulative checklist. A complete independent re-solve is not the default.

Extra evidence count, formal completeness, optional fields, immaterial `unchecked` states or a desired numeric attribution are not reasons for another check. Reuse a sufficient enumeration, bound or analytic proof rather than implementing it again or converting it into another format. Use dual-domain checks for actual domain ambiguity and second-solver checks for actual reliability concerns.

Actual original-instance solving, including relaxations, reductions, comparisons and searches that produce the answer, stays inside the bound formal Execute. Mathematical repairs follow the existing candidate/retry permissions; calling a solve "verification" cannot bypass them. Record available actual verification costs through the existing usage reporting.

## H+ verification conditions

For H+=1, `verification_conditions` test the frozen knowledge hypothesis, not a second task requirement. Reuse task evidence where it applies. An affordable small-scale enumeration, comparison or targeted reproduction may check a mechanism; a complete re-solve is not the default. Preserve `not_checked`/`unavailable` when a condition cannot be checked proportionately. Neither H+=1 nor a missing G label requires extra solving. See [the review handoff](induction.md#when-to-start-induction).

## Failed, insufficient and erroneous checks

- `failed`: a declared check found a violation. Identify whether the task reading, model, implementation or verifier is responsible, and resolve material conflicts before claiming success.
- `insufficient`: the declared checks could not decide. It is neither a pass nor a failure and does not by itself require another solve.

Correct Check payloads, `semantic_probe` paths, artifact/attribution references and missing available material on the SAME execution with `check-task`. Actual model, implementation or answer errors follow the existing [Attempt/Execute repair rules](commands.md#5-execute-and-check); corrections to a Check consume no Execute slot.

After interrupted verification, `check-task` can recheck an existing readable staged or recorded EX. Host-process recovery is outside this command.

Verification `script_error` and `assertion_violations` are not a pass; handle their cause. Attached verification remains `agent_reported`, separate from framework checks.

Reuse completed mathematical checks for concise sourced G attribution. Faithful, evaluable execution with inadequate verification yields G=0; lost key facts or a defective standard can preserve Unknown. Use the existing [G attribution contract](episode_closeout.md#g-attribution-evidence) to distinguish them.

## Read the evidence

Use the original task, captured method/code/result and returned `reflection_material`. Batch reads for specific missing facts; Inspect, Doctor and Contract are diagnostic tools, not routine Self-check steps. Cross-task memory stays in Harness banks.

`report.checks` and `report.diffs` show what ran. `report.scope.note` gives the fixed scope; `report.scope.unchecked` lists declared checks that could not run. Empty `unchecked` does not establish complete task coverage.

## Examples

These illustrate evidence judgments, not task-type rules. Reference answers or checker outputs are post-commit offline evidence, never a modelling premise.

### B018 — a consistent answer with the wrong unit

The task prices a chair at 50 and an order contains 15 chairs: the objective coefficient per order is 750. Recomputing with the code's incorrect coefficient 50 repeats the bug. Check the task-to-code units; solver agreement or another certificate for that model cannot repair them. A changed mathematical model requires the existing new-plan path.

### 0087 — a claimed optimum the evidence rejects

A continuous LP claimed 20, but feasible points near 17.725 and an achievable dual bound near 17.714 contradict it. The task states continuous variables: judge the domain from the statement, not an external answer that happens to be integral. Resolve the incorrect calculation; the sufficient bound/derivation then needs no duplicate re-solve.

### 0312 — two solvers agree on the same wrong model

A task minimizes total cost, but the code maximizes revenue and negates it. Two solvers agreeing only confirms that same wrong model. Check the original objective and units, then repair through the existing planning rules; more certificates for the wrong objective add no support.

### A failed verification script is not a pass

An exception or failed assertion needs a cause-specific response. Repair an erroneous verifier or declaration on the same EX; repair a genuine mathematical error through the authorized solve path. Once the conflict is resolved and the existing evidence is sufficient, stop without writing an equivalent verifier.

## CLI check contract

Normal order is execute → sufficient self-check → final `check-task` → record → commit → closeout. Each Check writes a verify action/revision on the staged or recorded EX; a changed check needs its own current attribution or leaves G Unknown.

Choose concrete Check bases as needed, not as a cumulative checklist. CLI validity, mathematical sufficiency and G=1 eligibility are distinct: a Check with no computable basis is `insufficient`, and attribution text alone is not acceptance evidence. For a sufficiently verified EX, select the smallest meaningful supported basis and reuse existing evidence for sourced attribution. Preserve the actual evaluation state when no evidence applies; do not invent checks to obtain G=1. `--check` is optional; omitting `g_attribution` leaves G Unknown.

Omit `reference_objective` without a trusted independent value. An explicitly useful `reference_source=self_derived` check tests consistency, not independence; an omitted source is treated the same way. Select other fields for actual needs using the [command shapes](commands.md#5-execute-and-check).

The framework generates the verify action ID, `report.acceptance_rule.fingerprint`, receipt `evidence_refs` and, for submitted attribution, `g_assessment_ref`. The caller supplies `g_attribution.acceptance_id` (the stable task-standard name), source and assessment. `evidence_refs` may be omitted to auto-bind the execution's captured code/result artifacts (`artifacts.submitted_script`/`solver.code_hash` and `artifacts.workspace_result`/`execution_features.solution_variables`), or supplied explicitly (including `[]` for wholly unknown fidelity and coverage); the framework resolves their hashes and binds them to this revision.

### Minimal submissions

**No independent reference answer.** For `3*x + 2*y`, after checking original-task fidelity, domains, feasibility and attainment of a credible solver bound, this is a valid `check.json`. Substitute the actual task's coefficients, standard and supported findings:

```json
{
  "recompute_objective": {"coefficients": {"x": 3, "y": 2}},
  "g_attribution": {
    "method_fidelity": "faithful",
    "failure_source": "unknown",
    "acceptance_scope": "original_task",
    "acceptance_id": "original-task/v1",
    "source": "agent review of original task and captured code/result",
    "assessment": "Code implements the original domains and constraints; the recorded feasible solution attains the credible solver bound, with the task objective recomputed.",
    "evidence_refs": ["artifacts.submitted_script", "artifacts.workspace_result"]
  }
}
```

```bash
orx check-task EX --check check.json
```

`recompute_objective` checks arithmetic using the declared coefficients and recorded variables. Use it only when needed; the [field table](commands.md#5-execute-and-check) gives optional constant/tolerance fields.

**Existing verification.** Captured solve code/result need no reattachment. Attach an existing output file when it contains additional evidence:

```bash
orx check-task EX --check check.json --verification '{"output":"ws/solve.out"}'
```

**Corrected material.** Submit the corrected declaration/evidence and supported current attribution on the same EX:

```bash
orx check-task EX --check corrected-check.json
```

**Insufficient/Unknown.** With no computable basis, this legal call records `insufficient` and leaves G Unknown. A valid generic Check can likewise omit unsupported attribution. These record evidence limitations, not successful verification:

```bash
orx check-task EX
```

### Independent verification payload

`--verification` accepts an inline object or JSON file with existing `script`/`output` paths, an inline `result`, or a `result_path` JSON file. These are alternatives. For a calculation already performed:

```json
{"result":{"ran":true,"exit_code":0,"assertions":[{"name":"original constraints recomputed","ok":true}]}}
```

File inputs are existing path strings relative to the CLI's working directory; captured artifacts use the attribution field references above. The framework stores attachments immutably under `execution_features.verification_evidence`, labelled `agent_reported`; it does not execute or mathematically certify them. Output alone is `evidence_only`, not a pass, and agent assertions stay separate from framework verdicts.

For H+=1 the same Check JSON may carry `hplus_verification` for frozen conditions; see the proportionality rule above. Offline reference comparisons use `reference_source=bench_declared|independent|self_derived`, available `reference_version` and optional `tolerance` (default `1e-6 * max(1, abs(reference))`). Hidden reference evidence stays outside the solving/retry loop; see [offline reference use](induction.md#read-material-and-choose-comparisons).
