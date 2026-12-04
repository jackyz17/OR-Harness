---
name: or-harness-wm
description: >
  Formulate, solve, and verify operations research problems with OR-Harness.
  Use for LP, MILP, scheduling, routing, allocation, and coupled optimization
  tasks that benefit from comparing strategies, checking solutions, or
  reusing execution experience.
---

# OR-Harness

Use one memory directory (`--home` or `OR_HARNESS_HOME`) throughout the task stream. Configure `--world-model URL::MODEL` and `OR_WM_API_KEY` for planning.

In formal experiments, cross-task memory comes only through the configured Harness banks. Per-task scratch files are allowed; do not persist extra solving notes for reuse across tasks.

## Workflow

Prepare/recall → select → execute and self-check/record → commit/close → complete any scheduled review. A substantive strategy change returns to selection. Local technical repairs may reuse the frozen selection within its execution allowance; a corrected check stays on the same execution.

### 1. Prepare and recall

Read the host's `task.json`, or create it with `task_id`, `family`, and the original requirements in `text`. Before the first profile, understand the original task and check for a valid `coupling` (CIR). If absent or invalid, supply a concise CIR in that same file, even when the host created it. Describe original-task decision groups and relationship patterns, not a candidate's eventual formulation; use meaningful indexes and supported decision `attrs.domain`. Preserve the original content and task identity. Reuse a valid CIR across attempts, correcting it only when necessary; leave unsupported structure unknown. Continue profile, recall, planning and execution with this same effective task. Use [modeling.md](references/modeling.md) for the CIR contract.

For file tasks, declare only public inputs in `input_resources`:
`[{"source":"data/nodes.csv","path":"network/nodes.csv"}]`; read `inputs/network/nodes.csv` in the solve. Sources are relative to the CLI task file or Python API caller's cwd. Text-only tasks omit the list. See [file input and isolation](references/modeling.md#file-input-and-isolation).

```bash
orx profile --task task.json
orx recall --task task.json --top 5
```

Read the returned profile, applicable rules and related executions once; reuse those fields and inspect only a missing detail needed for the next decision. Check rule premises before adoption.

### 2. Select a method

Before planning, inspect data/schema/scale and mathematical structure; read `doctor` or `execution_constraints` for APIs and limits. Discovered modules have unknown backend/license usability. Use tiny artificial instances for API checks and report analysis/probing/coding costs through host usage.
Original-task LP relaxations, subproblems, search/enumeration, column generation, optimization-based reductions, solver comparisons and real-instance code trials belong inside formal execute.

Put one or more concrete methods in `candidates.json` with `name`, `steps`, `solver`, and any execution `config`. Generate candidates from mathematical structure and execution requirements; solver display order carries no recommendation. When several reasonable, available paths compete, consider substantive differences in formulation, algorithm, interface, config or scope; avoid trivial variants around one interface. Missing interface history means uncertainty, and abundant history does not establish suitability. One reasonable candidate is sufficient; there is no fixed count or solver quota. Distinguish modelling interfaces (such as PuLP) from their actual engines.

`plan-next` jointly predicts each candidate's G, C, R, and H+ in one world-model call under a shared frozen background, then selects by `U = alpha*G - beta*C - gamma*R`. Single candidates go through the same decision.

```bash
orx --world-model URL::MODEL plan-next --task task.json --episode E --candidates candidates.json
```

Read `result.selected_prediction_id` (P), `result.selected_score`, and each candidate's `prediction_status`, `execution_allowed` and `execution_refusal_reason`. With no selected P, inspect `result.plan.status`, `truncation_reason` and refusal details; correct the cause before planning again. Decision completion establishes the implementation observation anchor. See [planning commands](references/commands.md#4-plan-and-inspect-predictions).

C covers planning completion through confirmed candidate completion, the next planning start or task end, including current-candidate checks and repairs. It excludes later independent candidates and planning calls. The host reports Agent usage; Harness adds independent in-window world-model output once. See [C observations](references/episode_closeout.md#c-observations) for the shared boundary.

Carry the selected `capability_gain.verification_conditions` into the solve. See [strategy_outcome.md](references/strategy_outcome.md) for scoring and settings.

### 3a. Write the solve code and execute

Write the selected model and method in `ws/solve.py`. Write the observed solver status, objective, solution variables, and available bound and gap to `result.json`. Follow the [output format](references/commands.md#5-execute-and-check) to capture the method actually run. Include `--used-entry-ids ENTRY@VERSION` when adopting a rule.

One candidate/script can read files, solve an LP, derive a safe reduction and solve the final model. Predict/execute it once, without separate algorithm-step predictions. Carry out the actual solve here; do not pre-solve the instance in the host terminal and replay its answer in execute.
Dynamic `open`, `pathlib` and installed readers share the input boundary. Inputs are read-only; write `result.json` and temporary files in `scratch/`.

```bash
orx execute --task task.json --prediction P --code ws/solve.py --workspace ws
```

### 3b. Self-check the answer, then decide to repair, re-solve or commit

After `execute`, return to the ORIGINAL task and answer two questions, in
order: does the model correctly express the task, and does the actual result
satisfy that model and the task? A solver's `optimal` proves only that the
written model was solved; it does not prove the model is the task.

Every task needs the base check on the objective, variable meaning and domain,
units, key constraints, feasibility, and the agreement of objective value,
constraint residuals and solver status. Add an enhanced check (enumeration,
independent script, bound/dual, second exact algorithm or solver) only when
there is a concrete reason: uncertain optimality, an anomalous value, an
ambiguous constraint reading, a solver/independent disagreement, or a structure
the base check cannot cover. Use the minimum sufficient verification: keep
adding targeted checks while an unresolved doubt can still change the
conclusion, and stop once the evidence is sufficient. Do not run a complete
independent re-solve as a default step for every task, and do not treat a fixed
number of checks as an automatic limit.



A second solver can agree on the same wrong model. Check model-to-statement correspondence first. H+=1 verification conditions test the knowledge hypothesis, not a second task requirement: reuse evidence, keep `not_checked`/`unavailable` honest, and use an affordable targeted mechanism check when needed. See [self-check detail and complementary examples](references/self_check.md).

`check.json` declares the deterministic checks the framework can compute; it is
not the whole self-check, and an inapplicable basis must not be declared for
form. After reviewing the captured method/code/result, include one sourced
`g_attribution` in the same JSON through the [G attribution interface](references/episode_closeout.md#g-attribution-evidence).
Use `method_fidelity` and `acceptance_scope` honestly. G=1 requires faithful
execution, original-task completion and sufficient credible verification by the
current Agent. Faithful, evaluable execution with
insufficient original-task verification is G=0, even when the failure cause is
unknown. Missing evaluation opportunity or key external evidence remains Unknown;
use `evidence_status` to distinguish Agent insufficiency from evidence loss. EX is
`result.execution_id` from `execute`.

```bash
orx check-task EX --check check.json [--verification verify.json]
orx record --from-staged EX
```

Submit the final attributed check before `record` and `close-episode`. `result.g_assessment_ref` acknowledges that revision. `check-task` is the sole G submission interface; `action --report verify` reports external actions only. Re-check for changed facts or a corrected check, never to obtain a G label. The full enums and evidence requirements are in [G attribution](references/episode_closeout.md#g-attribution-evidence).

Read `result.state`:

- `passed`: the declared checks held; not proof that the model matches the task,
  and not a block on planning a different candidate.
- `failed`: a declared check found a violation. Decide whether the task reading,
  model, implementation or check is wrong; fix a bad check on the SAME
  execution and re-plan for a substantive strategy change. A local code/API repair may reuse P with `--repair-note TEXT`.
- `insufficient`: neither a pass nor a failure, and not by itself a reason for a
  complete re-solve.

A failed or errored verification is evidence, not a pass. `--verification` attaches `agent_reported` evidence to the same EX without creating a solving attempt.

Record verification artifacts and actual cost through the existing verify action or host usage report. A new solving method or substantially revised answer returns to plan-next and execute; verification cannot bypass binding/retry limits.

`reflection_material` carries the task reference, method, artifacts, solution,
check report and prior attempts. Reuse the returned evidence; batch necessary
reads rather than issuing an inspect per field or rereading unchanged material. Record every real
Execute with `record --usage-file`. Each task permits at most three selected
candidate Attempts; each permits the first Execute plus at most two local
repair retries (or the smaller configured allowance). Retries keep P and use
`--repair-note TEXT`. Real failed executions consume this allowance. A changed
solver interface, method, material configuration or problem scope, an ended
window, or exhausted allowance requires fresh `plan-next`; reselecting a label
does not reset permission. Do not use all retries when the strategy should be
abandoned. A re-check on one execution consumes no Execute slot. See
[self-check detail and examples](references/self_check.md) and
[task-check fields](references/commands.md#5-execute-and-check).

### 4. Commit the answer and close the episode

After the final check (including supported G attribution or honest Unknown) and record, commit the result and state the self-check's coverage. Then close with the actual terminal state (`completed`, `failed`, `aborted`, or `budget_exhausted`). T is the task ID. Do not make closeout the normal point for collecting G attribution; do not run another plain `check-task` after the final attributed check unless facts or the acceptance basis changed.

```bash
orx close-episode --task T --episode E --terminal STATE
```

In a benchmark, the evaluator scores the committed answer against any reference outside the solving and retry loop.

Close-out returns `result.entry_usage`: adopted rule versions, usage totals and adoptions still needing an effect judgement. Review whether each rule changed a specific step, prevented an error or was incidental. Submit a supported `helped|neutral|unrelated|refuting` verdict with `--attribute-effect` on the same close call, including the entry, actual adopted EX and a short sourced note. This also works with H+=0. Publication/check status and adoption counts are not utility. See [existing-entry use and utility](references/induction.md#existing-entry-use-and-utility) for the JSON example and version-specific management.

Close-out publishes calibration and returns scheduled induction IDs in `result.induction_schedule.pending_ids`. When building the library, review each executed prediction with H+ = 1. Continue to the next task when no review is scheduled.

### 5. Run offline induction

H+=1 requires one review; H+=0 adds no induction job. Fetch evidence for each
scheduled induction ID J.

```bash
orx induction-material --task T --induction-id J
```

Assess the frozen hypothesis against the actual method, original requirements and checked evidence. Compare the same strategic-knowledge baseline with and without a proposed when/do/expect mechanism that changes a future decision; similar executions are material, not rule coverage. Keep stable roles, premises, reductions, boundaries or implementation repairs, rather than a replay of task steps. Textbook methods can fill a useful knowledge gap.

A positive trigger requests a real review, not necessarily a new rule. `already_covered`, `no_new_knowledge` and `insufficient_evidence` are legitimate. Record `hypothesis_outcome` separately from the learning result, especially when execution revealed a different finding. Reuse sufficient evidence and keep causes unknown when unsupported. Post-answer reference feedback supports offline review without changing the committed answer. See [review decisions](references/induction.md#review-decisions) and [durable knowledge](references/induction.md#durable-knowledge-must-be-usable-by-a-future-decision).

Submit that conclusion as ONE compact JSON object with
`orx induce --induction-id J --submission ...`. It contains `result`, the
`rule` in **when / do / expect** (no separate predicates needed), one `basis`
with `kind`, real evidence `refs` and a short `analysis`, plus an optional
`publication` choice. Choose `result` as `new_rule`, `revision`,
`evidence_added`, `already_covered`, `no_new_knowledge` or
`insufficient_evidence`; use that single field instead of restating the
conclusion under several names. If material is insufficient, a short
`insufficient_evidence` submission can settle J without a rule. See
[minimal submissions](references/induction.md#minimal-submissions) for the
field table and [detailed comparisons](references/induction.md#complete-review-submissions)
for examples.

When unsure about the input, optionally add `--dry-run` to the same submission command. Fix any reported field or evidence reference, then remove `--dry-run` to submit. A successful preview leaves J pending; run `orx induction-status` after the real submission.

### 6. Continue with the next task

After completing the required reviews, start the next task in the same memory directory. The next `plan-next` can use applicable calibration, recalled rules, and completed reviews.



## References

Read the relevant command or contract section when needed; do not read every reference before solving.

- [commands.md](references/commands.md) for routine CLI syntax and key results.
- [self_check.md](references/self_check.md) for self-check layers, failure handling, and worked examples.
- [episode_closeout.md](references/episode_closeout.md) for acceptance evidence, G feedback, and calibration.
- [induction.md](references/induction.md) for H+ review dispatch, induction, publication, and existing rule use.
- [world_model_contract.md](references/world_model_contract.md) for prediction inputs, forecast fields, and request audit.
- [modeling.md](references/modeling.md) for CIR, authorized files and optional model syntax.
- [strategy_outcome.md](references/strategy_outcome.md) for candidates, U, refusals, budgets and binding.
