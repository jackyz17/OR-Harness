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

Use the configured Harness banks for cross-task memory; per-task scratch files are temporary.

## Workflow

Prepare/recall → select → execute and self-check/record → commit/close → complete any scheduled review. A substantive strategy change returns to selection. Local technical repairs may reuse the frozen selection within its execution allowance; a corrected check stays on the same execution.

The same Agent completes solving, settlement and any scheduled induction in the same conversation. No separate reviewer, Agent or new conversation is needed. These native operations work without an external runner. Keep the configured building or frozen mode.

### 1. Prepare and recall

Read the host's `task.json`, or create it with `task_id`, `family`, and the original requirements in `text`. Before the first profile, understand the original task and check for a valid `coupling` (CIR). If absent or invalid, supply a concise CIR in that same file, even when the host created it. Describe original-task decision groups and relationship patterns, not a candidate's eventual formulation; use meaningful indexes and supported decision `attrs.domain`. Preserve the original content and task identity. Reuse a valid CIR across attempts, correcting it only when necessary; leave unsupported structure unknown. Continue profile, recall, planning and execution with this same effective task. Use [modeling.md](references/modeling.md) for the CIR contract.

For file tasks, declare only public inputs in `input_resources`:
`[{"source":"data/nodes.csv","path":"network/nodes.csv"}]`; read `inputs/network/nodes.csv` in the solve. Sources are relative to the CLI task file or Python API caller's cwd. Text-only tasks omit the list. See [file input and isolation](references/modeling.md#file-input-and-isolation).

```bash
orx profile --task task.json
orx recall --task task.json
```

Read `result.strategic_knowledge`, `result.execution_evidence` and `result.conditional_statistics`. Recall delivers complete rule bodies, task text and methods within independent count limits. Strategic knowledge is scoped experience, not a global mandatory command: assess `when` and structural scope (`true`/`false`/`unknown`) before adoption, and never execute a rule unconditionally merely because it is marked `verified` or `published`; a hit is not adoption. When material is sufficient, proceed with the mathematics. Empty or degraded recall permits independent modelling; it does not prove no relevant knowledge exists.

Profile's `result.environment` supplies solver API hints, executor conditions, and `verified_capabilities` (read-time reuse keyed by solver, package version, and environment fingerprint). Module discovery alone leaves runtime/backend/license usability unknown, while `verified_current_env` (`probe_needed: false`) confirms prior clean execution in the same environment.

### 2. Select a method

Before planning, examine data/schema/scale and mathematical structure using the prepared environment receipt. Limit API probes strictly to unconfirmed interface capabilities that the current candidate depends on: probe only on first use of an unknown critical interface, after a solver version or environment change (`stale_env_changed`), when capability evidence conflicts, or when execution exposes a concrete technical defect. Do not repeat probes for an already-confirmed interface in the same environment, do not browse unused APIs or re-read docs repeatedly, and stop probing immediately once the specific uncertainty is resolved. When probing is needed, use tiny artificial instances and retain actual analysis/probing/coding costs through the configured usage reporting.
Original-task LP relaxations, subproblems, search/enumeration, column generation, optimization-based reductions, solver comparisons and real-instance code trials belong inside formal execute.

Put one or more concrete methods in `candidates.json` with `name`, `steps`, `solver`, and any execution `config`. Generate candidates from mathematical structure and execution requirements; solver display order carries no recommendation. When several reasonable, available paths compete, consider substantive differences in formulation, algorithm, interface, config or scope; avoid trivial variants around one interface. Missing interface history means uncertainty, and abundant history does not establish suitability. One reasonable candidate is sufficient; there is no fixed count or solver quota. Distinguish modelling interfaces (such as PuLP) from their actual engines.

`plan-next` jointly predicts each candidate's G, C, R, and H+ in one world-model call under a shared frozen background, then selects by `U = alpha*G - beta*C - gamma*R`. Single candidates go through the same decision.

```bash
orx --world-model URL::MODEL plan-next --task task.json --episode E --candidates candidates.json
```

Read `result.selected_prediction_id` (P), `result.selected_score`, the selected method/solver/config in `result.plan`, and `result.authorization`. With no authorized P, read the returned status and refusal. If output was lost, use `plan-next --task task.json --episode E --resume latest` to recover the saved result without another WM request. An in-progress result means wait for the running call or use confirmed-stop recovery; it is not execution permission. Decision completion establishes the observation anchor. See [planning commands](references/commands.md#4-plan-and-select).

C covers planning completion through confirmed candidate completion, a confirmed host candidate stop, the next planning start or task end, including current-candidate checks and repairs. It excludes later independent candidates and planning calls. The host reports Agent usage; Harness adds independent in-window world-model output once. See [C observations](references/episode_closeout.md#c-observations) for the shared boundary.

Carry the selected `capability_gain.verification_conditions` into the solve. See [strategy_outcome.md](references/strategy_outcome.md) for scoring and settings.

### 3a. Write the solve code and execute

Write the selected model and method in `ws/solve.py`. Write the observed solver status, objective, solution variables, and available bound and gap to `result.json`. Follow the [output format](references/commands.md#5-execute-and-check) to capture the method actually run. Include `--used-entry-ids ENTRY@VERSION` when adopting a rule.

One candidate/script can read files, solve an LP, derive a safe reduction and solve the final model. Predict/execute it once, without separate algorithm-step predictions. Carry out the actual solve here; do not pre-solve the instance in the host terminal and replay its answer in execute.
Dynamic `open`, `pathlib` and installed readers share the input boundary. Inputs are read-only; write `result.json` and temporary files in `scratch/`.

```bash
orx execute --task task.json --prediction P --code ws/solve.py --workspace ws
```

### 3b. Self-check the answer, then decide to repair, re-solve or commit

Confirm original-task fidelity, variable domains and assumptions, feasibility,
objective correctness and support for the claimed conclusion. A solver's
`optimal` concerns the written model; a second solver can agree on the same
wrong model. Reuse existing code checks, results, derivations and credible
solver bounds. Stop when these support the conclusion and no concrete doubt
could materially change it: do not regenerate equivalent proofs merely to
follow a recalled rule, reuse one shared check when multiple rules need the
same verification, and if one check cannot close a proof gap, pick only the
minimal targeted fallback for that gap instead of expanding checks endlessly.
Otherwise choose the cheapest targeted check for that doubt. A complete
independent re-solve is not the default. Optional certificates, scripts and
Check fields are alternatives, not cumulative requirements; see
[the minimum sufficient path and submissions](references/self_check.md).

H+=1 verification conditions test the frozen knowledge hypothesis, not a second task requirement. Reuse sufficient evidence, retain `not_checked`/`unavailable` honestly, and use a proportionate mechanism check when needed.

`check.json` declares applicable framework checks and, when supported, one
concise sourced `g_attribution` reusing that evidence; it is not another
mathematical proof. Leave `reference_objective` out without a trusted independent
value unless a specific `self_derived` consistency check is useful; copying the
solver objective supplies no independent evidence.
G=1 requires faithful execution, original-task completion and sufficient
credible verification. Faithful, evaluable execution with insufficient
verification is G=0; lost key external evidence or evaluation opportunity
remains Unknown. Keep this distinction through the existing
[G evidence contract](references/episode_closeout.md#g-attribution-evidence),
without extra checks merely to obtain a numeric label. EX is
`result.execution_id` from `execute`.

```bash
orx check-task EX --check check.json
orx record --from-staged EX
```

Submit the final check before record and closeout. Read its
`result.g_attribution_status` and, when submitted, `result.g_assessment_ref`;
`check-task` is the sole G submission interface.

Read `result.state`:

- `passed`: the declared checks held; not proof that the model matches the task,
  and not a block on planning a different candidate.
- `failed`: a declared check found a violation; identify whether the task,
  model, implementation or verifier is responsible before acting.
- `insufficient`: neither a pass nor a failure, and not by itself a reason for a
  complete re-solve.

A failed or errored verification is not a pass. Correct check declarations,
references and evidence on the SAME EX. Optional `--verification` attaches
existing `agent_reported` evidence; see the [payload and late-check contract](references/self_check.md#cli-check-contract).
Reuse `reflection_material` and report available usage through
`record --usage-file`. Recheck changed facts or corrected material;
each revision needs its own attribution. Record every real
Execute with `record --from-staged EX`, even if usage remains incomplete. Each task permits at most three selected
candidate Attempts; each permits the first Execute plus at most two local
repair retries (or the smaller configured allowance). Retries keep P and use
`--repair-note TEXT`. Real failed executions consume this allowance. A changed
solver interface, method, material configuration or problem scope, an ended
window, or exhausted allowance requires fresh `plan-next` for further formal
solving; reselecting a label
does not reset permission. Do not use all retries when the strategy should be
abandoned. A host-confirmed candidate timeout permanently revokes that candidate's
execution permission. Re-plan with a materially different legal candidate only
when new formal solving is needed and budgets allow. A successful EX already
retained and readable may instead receive necessary self-check, Check/G
attribution, record and legal closeout without new planning or a candidate
Attempt; mathematical validation and delivery requirements still apply.
Host-process recovery and timeout routing are handled by the host integration.
A re-check on one execution consumes no Execute slot. See
[self-check detail and examples](references/self_check.md) and
[task-check fields](references/commands.md#5-execute-and-check).

### 4. Commit the answer and close the episode

After the final check (including supported G attribution or honest Unknown) and record, commit the result and state the self-check's coverage. Declare actual task completion with `--finish` and close with the actual terminal state (`completed`, `failed`, `aborted`, or `budget_exhausted`). T is the task ID. Do not make closeout the normal point for collecting G attribution; do not run another plain `check-task` after the final attributed check unless facts or the acceptance basis changed.

```bash
orx close-episode --task T --episode E --terminal STATE --finish
```

Close-out returns `result.entry_usage`: adopted rule versions (from frozen `used_entries`), usage totals and optional `effect_review`. Keep three layers distinct: adoption (`--used-entry-ids`), observable effect (`--attribute-effect`), and supporting/revising evidence (`rule_assessments` / `lifecycle_action` / `induce --submission`). Adoption alone never implies effectiveness. Submit a `helped|neutral|unrelated|refuting` verdict via `--attribute-effect` on `close-episode` (also valid with H+=0) only when new attributable evidence exists — `version` and unambiguous episode `execution_id` auto-bind from frozen `used_entries`. When no rule was adopted or no new attributable effect arose, legally skip `--attribute-effect` (no sidecar files or extra closeout calls). See [existing-entry use and utility](references/induction.md#existing-entry-use-and-utility) for examples and version-specific management.

Close-out publishes calibration and returns scheduled induction IDs in `result.induction_schedule.pending_ids`. When building the library, review each executed prediction with H+ = 1. Continue to the next task when no review is scheduled.

### 5. Run offline induction

Continue as the same Agent in this conversation after settlement. This is a new phase, not a new Agent or reviewer.

H+=1 requires one review; H+=0 adds no induction job. Fetch evidence for each
scheduled induction ID J.

```bash
orx induction-material --task T --induction-id J
```

Assess the frozen hypothesis against the actual method, original requirements, checks and delivered prediction-time baseline. Extract a supported when/do/expect mechanism that changes a future decision, not a replay of task steps. Existing executions are evidence, not rule coverage. Compare the baseline and proposed increment using [review decisions and durable knowledge](references/induction.md#review-decisions).

A positive trigger requires a review, not a new rule. `already_covered`, `no_new_knowledge` and `insufficient_evidence` are legitimate. Keep the original `hypothesis_outcome` separate from any incidental finding; retain unknown causes and unfinished verification honestly.

Submit one compact object with `orx induce --induction-id J --submission review.json`: `result`, a when/do/expect `rule` when needed, and `basis` with `kind`, real evidence `refs` and brief `analysis`; `publication` is optional. Revisions and added evidence name the existing rule version. An `insufficient_evidence` review can settle J without a rule or basis. See [minimal submissions](references/induction.md#minimal-submissions) for fields and [complete submissions](references/induction.md#complete-review-submissions) for examples.

Optional `--dry-run` previews without settling J. Correct named errors, then submit without it. Read `result.induction_receipt`; use `orx induction-status` when completion is unclear.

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
