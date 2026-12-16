# Command reference

Follow [SKILL.md](../SKILL.md) for the solving workflow. This reference covers CLI syntax, required inputs and the results needed for the next action. Read the relevant detailed contract only when needed.

Commands emit one JSON line containing `result` and `summary`. Exit codes: `0` success, `2` usage/precondition error, `1` crash. Select the memory directory with `--home DIR` (default `$OR_HARNESS_HOME` or `./or_harness_home`).

Keep CLI JSON stdout separate from stderr. Recover unreadable planning output with `plan-next --task task.json --episode E --resume latest`; this reads the saved decision and live permission without repeating WM. Use the original selection only while `authorization.allowed` remains true.

## 1. Common paths and command index

Routine solving: `profile` → `recall` → `plan-next` → `execute` → `check-task` → `record` → commit the answer → `close-episode`. Run required H+ reviews before the next task. Use the same [task input](modeling.md#start-from-the-shared-original-input) and episode across attempts.

| Need | Command |
|---|---|
| Prepare and retrieve | `profile`, `recall` |
| Select and execute | `plan-next`, `execute` |
| Verify and save | `check-task`, `record`, `close-episode` |
| Review a learning opportunity | `induction-material`, `induce`, `induction-status` |
| Read current task budget | `budget` |
| Confirm or reject a saved choice, when needed | `choose-next` |

Use [record and cost](#6-record-facts-and-cost) for observed usage, [execution diagnostics](#submission-and-runtime-diagnostics) for failed submissions, and [context expiry](world_model_contract.md#context-reuse-and-expiry) for released inputs. The same Agent performs native settlement and scheduled induction in the same conversation. An external runner may perform these operations, but is not required.

## 2. IDs and shared rules

| ID | Read from | Use |
|---|---|---|
| T / E | Task ID / episode | Reuse across attempts |
| D | `plan-next`: `result.decision_action_id` | Optional `choose-next` |
| P | `plan-next`: `result.selected_prediction_id` | `execute --prediction P`; implementation reports |
| EX | `execute`: `result.execution_id` | `check-task`, `record --from-staged`, evidence references |
| Execution action | `execute`: `result.action_id` | Historical binding and action cost reports |
| J | `close-episode`: `result.induction_schedule.pending_ids[]` | `induction-material`, `induce` |
| Evidence execution | `induction-material`: `result.material[].execution_id` | Cite in a review |

Compare costs only on matching scopes, units and measured dimensions. A solver status describes the written model; task checks assess the original requirements.

## 3. Understand and retrieve

### `orx profile --task t.json [--cir cir.json] [--allow-empty-cir]`

Read `result.profile`, `result.derivation`, `result.coupling.{health,modeling_guidance}` and `result.environment` (solver API hints, executor conditions, and `verified_capabilities` keyed by solver, package version and environment fingerprint). Module discovery alone does not establish backend, license or sandbox usability; reuse `verified_current_env` (`probe_needed: false`) instead of repeating routine API probes, and re-probe only on first use of an unconfirmed critical API, `stale_env_changed`, conflicting evidence, or an execution defect. CIR comes from `--cir` or `task.coupling`. For `cir_format` errors, correct the field named in `result.error.hint`. Use `--allow-empty-cir` only for an intentional empty CIR. See [CIR schema and examples](modeling.md).

### `orx recall --task t.json [--exclude S04 S06] [--candidate ID ...] [--memory-mode M]`

Read `result.strategic_knowledge`, `result.execution_evidence`, `result.conditional_statistics`, `result.retrieval` and `result.recall_budget`. Knowledge has one complete `body` (when/do/expect), entry/version, predicates, publication/verification state and retrieval sources. Execution evidence includes full retained task text, actual method, meaningful planned differences, solver/config, true Check state, failures/observed repairs and measured cost/scope. It omits solution vectors and audit graphs; the original records remain intact. Conditional statistics are observations, not WM predictions.

Default online caps are 5 structural rules, 5 semantic rules, 10 unique rules, 5 executions and 5 statistical groups. Rules deduplicate by entry/version and retain both retrieval sources. Executions cover distinct historical tasks first, with useful same-task failure/repair controls when slots remain. There is no minimum semantic similarity or total character cap. Read complete methods here and assess applicability; a hit is not adoption. With sufficient material, continue solving. With no useful memory, model independently.

Legacy `--top N` may lower the independent caps but cannot raise the configured limits. `--candidate`/`--exclude` retain their structural filters. Structural modes remain `none`, `cases`, `strategic` and `cost-aware`; semantic retrieval remains independent. Explicit `--include-unverified` preserves the existing optional unpublished-candidate discovery, within the same caps and with true publication states. Ordinary recall does not include an extra held-claims list.

`retrieval.state=degraded` distinguishes an unavailable channel from a successful empty search. Report its reason if maintenance is needed; no whole-bank reading is required. Online limits do not apply to WM or induction retrieval. Python internal/management callers retain rich `recall()` by default; use `solving=True` for this online result. See [retrieval configuration](world_model_contract.md#recall-and-embedding-configuration).

### Embedding configuration

See [retrieval diagnostics and host configuration](world_model_contract.md#embedding-configuration). No per-task configuration change is needed for ordinary recall.

## 4. Plan and select

### Candidate format

Pass a JSON list or a file to `--candidates`. A minimal method has a name, concrete steps and solver; run settings belong in `config`.

```json
[{
  "name": "Direct MILP",
  "steps": ["Formulate facility-opening and allocation decisions", "Solve the coupled capacity and demand model"],
  "solver": "highspy",
  "config": {"time_limit": 60}
}]
```

Use `strategy_id` for a recorded method. Without one, the method receives a `cand_<hash8>` ID. Different solver or configuration choices are distinct candidates. See [candidate contracts](strategy_outcome.md#2-propose-candidates-and-inspect-saved-forecasts).

### `orx [--world-model URL::MODEL] plan-next --task t.json [--episode E] --candidates specs.json [--cost-scales JSON_OR_FILE] [--wall-clock JSON_OR_FILE] [--horizon 1] [--max-calls N] [--time-budget S]`

Jointly predict G/C/R/H+ for all candidates in one call using a shared context; select highest eligible U. One candidate is valid. Read `result.decision_action_id`, `result.selected_prediction_id`, `result.selected_score`, `result.authorization` and `result.plan.candidates[]`, including the selected `capability_gain.verification_conditions`. Host wall-clock budgets can be supplied via `--wall-clock`, `OR_HOST_WALL_CLOCK`, `OR_HOST_WALL_CLOCK_FILE`, or `execution_context.wall_clock` using anchored timestamps (`candidate_deadline_at` / `task_deadline_at` or `started_at` + `budget_s`); unanchored config durations are rejected and absent host clocks stay unknown.

If `selected_prediction_id` is null, read `plan.status`, `truncation_reason`, and each candidate's `prediction_status`, `execution_allowed` and `execution_refusal_reason`; resolve that cause before planning again. Decision completion establishes the implementation observation anchor. Write the selected method's code, then execute using P. No separate selection call is required. Local technical repair can reuse P and its original selection with `--repair-note TEXT`; a substantive strategy change requires a fresh decision in the same episode.

`authorization` supplies live permission, original Selection ID, remaining formal Executes and the legal next operation. `in_progress` returns the existing decision without another WM call. To recover a result, use:

```bash
orx plan-next --task task.json --episode E --resume latest
```

A saved decision ID can replace `latest`. Resume refreshes permission without creating a Prediction or Selection. A fresh candidate list starts normal replanning and ends old candidate permission. A cancelled/failed plan never acquires permission from a late response. A still-running external process requires real supervision; a framework state is not proof that the process stopped.

`--cost-scales` declares resource scales. `--execution-context runner.json` overrides `OR_EXECUTION_CONTEXT`; a legacy phase does not enter C. See [scoring](strategy_outcome.md#3-score-one-or-more-candidates).

### `orx choose-next --decision ACTION_ID (--prediction P | --chosen spec.json | --rejected) [--note "..."]`

Optional confirmation or rejection of the saved decision. Read `result.action_id`; repeated confirmation reuses the observation window. It neither consumes P nor grants another execution. Normal solving goes directly to `execute`. See [selection compatibility](strategy_outcome.md#optional-cli-selection-confirmation-and-historical-binding).

## 5. Execute and check

### `orx execute --task t.json --prediction PREDICTION_ID --code solve.py --workspace DIR [--episode ep1] [--method JSON] [--repair-note TEXT] [--adapted-from ex_a,ex_b] [--adaptation TEXT] [--used-entry-ids ENTRY@VERSION]`

Run the frozen selected method using P for the same task and episode. A candidate permits up to three formal Executes (first plus two local repairs), bounded by `OR_HARNESS_MAX_EXECUTION_RETRIES=2` (valid 0–2). Each task permits three selected candidates; task budgets still apply. A retry keeps the selection and P, declares `--repair-note TEXT`, and cannot overlap an unfinished Execute or reopen a closed window. Labels or repeated choose-next do not reset counts. The saved candidate supplies strategy, solver and config. Use the selected candidate's configuration in the actual implementation and report the settings actually applied. Keep the script inside the workspace. A fresh isolated `/work` exposes read-only `solve.py` and declared inputs; write `result.json` and temporary `scratch/` (64 MiB total). Only this attempt's result is exported. Use in-process solver APIs; network and subprocess launches are blocked. The script wall-clock limit is separate from solver settings.

Keep real-instance solving inside formal execute. Before planning, only inspect structure and use tiny artificial API probes. See [file input and isolation](modeling.md#file-input-and-isolation).

**Result file** — write actual values from this run, including solver status, finite objective for `optimal|feasible`, available bound/gap/runtime and variables for task checks. Other statuses: `infeasible|unbounded|timeout|error`.

```python
import json, os

# Replace example values with this run's observed result and read-back settings.
result = {
    "status": "optimal", "objective_value": 10755,
    "objective_bound": 10755, "mip_gap": 0.0, "runtime_seconds": 4.1,
    "variables": {"x1": 2, "x2": 3},
    "config": {"action_id": os.environ.get("OR_ACTION_ID"),
               "time_limit": 60, "seed": 42},
    "method_performed": {"action_id": os.environ.get("OR_ACTION_ID"),
                         "name": "rolling-horizon decomposition",
                         "steps": ["solve each window", "carry state forward"]}
}
json.dump(result, open('result.json', 'w'))
```

Stamp `config` and `method_performed` with the current `OR_ACTION_ID`. The performed steps must describe what ran. Executor observations take precedence over script read-back and configured settings. Declare adopted rule versions with `--used-entry-ids 3@2,5@1`; use `--used-entry-ids ''` to declare none. Cite past cases with `--adapted-from` and `--adaptation`.

Read `result.execution_id`, `result.prediction_id`, `result.status`, `result.evidence_refs`, `result.next`, `action_id`, `execution`, `prediction_binding`, `method_planned`/`method_actual`, quality and failures. `solution_variables` retains up to 2000 variables. An exit-2 precondition refusal before starting is not a spent attempt; fix the named cause. Check and record every real attempt, including failures. Local technical repairs reuse P within its remaining allowance; substantive solver/method/config/scope changes or exhausted allowance require fresh `plan-next`.

#### File input and isolation

For file tasks declare only public files in `task.input_resources` and read them at `inputs/<path>`. Text-only tasks omit the list. Do not scan the workspace or unrelated directories for undeclared inputs. See [file declarations, input hashes and isolation](modeling.md#file-input-and-isolation).

#### Submission and runtime diagnostics

Read `execution.execution_features.technical_outcome` for failure stage, cause, `process_started`, `executed`, `result_received` and `runtime_eligible`. Distinguish precondition refusal, submission rejection, environment failure, implementation failure and formal timeout. Solver time-limit results are not automatically Harness timeouts.

| Case | `failure_stage` | `process_started` / `executed` | Risk evidence |
|---|---|---|---|
| Syntax or documented script-contract rejection | `submission` | false / false | implementation failure |
| Missing, changed or invalid input | `submission` | false / false | cause Unknown |
| Process cannot launch | `launch` | false / false | environment failure |
| Required isolation setup fails | `sandbox_setup` | true / false | environment failure |
| Python/API exception or missing dependency | `runtime` | true / true | code error → implementation; dependency/license unavailable → environment |
| Invalid delivered JSON/protocol | `result` | true / true | implementation failure |
| Harness interrupts script | `runtime`, status `timeout` | true / true | formal timeout; code cause remains Unknown without evidence |
| Harness deadline interrupts isolation setup | `sandbox_setup`, status `timeout` | true / false | formal timeout; algorithm runtime unobserved |
| Solver's own time limit returns readable result | no failure stage | true / true | no Harness timeout |

A pre-runtime rejection retains its action, reason and spent cost, but `runtime_eligible=false` supplies no evidence of algorithm runtime. A real failed bound attempt must be checked/recorded; local repair can use the remaining candidate allowance. An exit-2 precondition refusal before an action begins is not a spent attempt.

### `orx check-task <execution_id> [--check JSON] [--verification JSON_OR_FILE] [--episode ep1]`

Check a staged or recorded execution without rerunning the solver or consuming another attempt. Normal order: execute → minimum sufficient self-check → final check with supported G attribution or honest Unknown → record → commit → close. Use the [minimal submissions](self_check.md#minimal-submissions); choose checks for actual mathematical needs, not every supported field. Each call writes a revision; a later check does not inherit the prior G attribution.

| Check key | Use |
|---|---|
| `reference_objective` | Optional sourced value, with `reference_source`, available `reference_version` and optional `tolerance`. Omit without a trusted independent value; `self_derived` is only an explicitly intended consistency check |
| `reference_status` | Optional expected solver status; agreement does not establish model fidelity |
| `integer` | Optional `{variables: [names], tolerance: number}`; omitted `variables` uses recorded variables, default tolerance `1e-6`. Only for task-required integrality |
| `recompute_objective` | `{coefficients: {variable: number}, constant?: number, tolerance?: number}`; coefficients must come from the task, variables from the recorded solution |
| `semantic_probe` | `[{path: string, equals\|min\|max\|in: value}]`; paths start at the execution record, e.g. `quality.objective` or `execution_features.solution_variables.x` |
| `intent` | Mark a `relaxation` or `intermediate` result |
| `g_attribution` | Sourced assessment, separate from the acceptance/check verdict |

Check model-to-statement fidelity and mathematical sufficiency using the [self-check principles](self_check.md). Omitted `--check` yields `insufficient`; omitted `g_attribution` leaves G Unknown. Select applicable fields rather than completing the table as a checklist.

Read `result.state`, `result.g_attribution_status`, `result.evidence_refs`, `report.checks[]`, `report.diffs[]`, `report.scope.{basis,unchecked,note}`, `reflection_material` and `result.g_assessment_ref`.

- `passed`: declared checks held; not a proof of model fidelity.
- `failed`: locate the cause before acting.
- `insufficient`: the check could not decide; not a failure or a reason by itself to re-solve.

A failed or errored verification is not a pass. Correct declarations and evidence on the SAME execution; substantive mathematical repairs follow the existing planning/retry rules. See [failure and late-check handling](self_check.md#failed-insufficient-and-erroneous-checks).

Optional `--verification` attaches existing evidence as `agent_reported`; use the [minimal submissions and payloads](self_check.md#minimal-submissions).

These conditions are not an extra task requirement. For H+=1, `hplus_verification` may record the frozen knowledge hypothesis's verification conditions. Reuse sufficient evidence or report `not_checked`/`unavailable`. Do not add a full solve just to complete these conditions.

Submit G attribution here, not through `action --report verify`; invalid declarations are rejected before writing. Reuse the returned IDs; see [generated references and caller declarations](self_check.md#cli-check-contract), including the caller's stable `acceptance_id`.

## 6. Record facts and cost

### `orx record`

```bash
orx record --from-staged EX [--usage-file JSON_OR_PATH] [--used-entry-ids ENTRY@VERSION]
```

Save the original attempt with its check and receipts, including failures. `--method`, `--method-actual` and `--used-entry-ids` fill missing fields, not existing declarations. Supply missing adoption metadata through `record --from-staged EX --used-entry-ids ENTRY@VERSION`; do not repeat an otherwise valid solve merely to fill it. An explicit declaration of no adoption is not a missing field. Save attempts even if cost measurements are incomplete. Late cost correction is a separate maintenance operation; incomplete measurements do not block saving the fact.

Read `result.recorded`, `result.prediction_checks[]`, `result.cost_completeness`, `cost_feedback`, `index_sync` and `unrecorded_staged_executions[]`. Only declared adoptions support entry prediction checks; an observation without an entry prediction has `hit=null`.

`--execution JSON_OR_FILE` imports an actual record; `--discard-staged EX` discards a pending item. `--method`, `--method-actual` and `--used-entry-ids` fill missing declarations, without overwriting captured run facts.

After a host-confirmed stop, preserve its reason and any staged EX; do not fabricate a solve:

```bash
orx record --session --task T --episode E --reason "HOST_REASON" --cancelled --attempted-execution EX
```

Omit `--attempted-execution` when none exists. This is a termination receipt, not permission to restart. See [budget and stop recovery](strategy_outcome.md#4-budgets-stops-and-archiving-an-interrupted-run).

### Usage reports and overrides

Attach actual usage with `--usage-file JSON_OR_PATH` or `--usage-host HOST`; keep the supplied scope. Missing measurements stay unknown. The executor records available wall time and solver runtime; host measurements cover Agent work. Bare overrides are estimates; `--override-source agent_observed|provider_usage` states observed provenance. Use `--force` only for an authorized correction of an existing framework measurement.

```json
{"schema":"or-host-usage/1","host":"generic","model":"HOST_MODEL",
 "scope":{"task_id":"T","episode_id":"E","attempt_id":"EX"},
 "tokens":{"prompt_tokens":700,"completion_tokens":300},
 "tool_calls":9,"measured":["prompt_tokens","completion_tokens","tool_calls"],
 "provenance":{"llm_tokens":"provider_usage","tool_calls":"agent_observed"}}
```

Use this shape for actual whole-attempt usage, replacing values with measurements. Prompt plus completion is the raw token total; reasoning/cache are breakdowns, not additions. Partial token evidence remains a lower bound. An attempt total does not establish a complete candidate window. The configured host reports timed candidate coverage; Harness slices current C at planning completion and next planning start/task end, adds independent in-window WM completions once and keeps missing/partial dimensions Unknown. Do not invent host coverage or include WM usage in the Agent total. Archived reports retain their declared scopes.

`OR_HOST_USAGE_FILE` supplies a configured fallback. `--usage-host openclaw` resolves the host's per-execution or session report; `generic` resolves its generic report. Save a real attempt even with incomplete cost, and use `amend-cost` for a later actual report.

### `orx budget --task ID [--episode ep1]`

Read `status`, `exceeded_dims`, `episode_exhausted`, `attempt_limited`. Changing declared limits is a maintenance operation. Unknown usage leaves the budget unconfirmed. Exhaustion or a confirmed host stop blocks new planning/execution. Formal attempt increments (0/1/1 for three attempts) differ from C's started corrective-round observation. See [budget states and legal recovery](strategy_outcome.md#4-budgets-stops-and-archiving-an-interrupted-run).

## 7. Close the episode

### `orx close-episode --task ID [--episode ep1] [--terminal completed|failed|aborted|budget_exhausted] [--finish] [--finish-action ACTION_ID] [--attribute-effect JSON ...] [--min-samples N]`

After commitment, `--finish` explicitly records the actual task-end fact before settlement, without a separate action command. It refuses to invent an ending while known actions run and reuses an existing finish on replay. Without this flag, closeout retains its publication-only semantics and supplies no new C/R boundary. Close with the actual terminal state. Evaluate bound predictions, publish calibration and schedule H+ reviews. Link a recorded finish with `--finish-action`.

Read `result.closeout`, `result.task_checks`, `cost_completeness_warnings`, `entry_usage`, and `induction_schedule.pending_ids`. Resolve `unfinished_actions` before closing again. `entry_usage` separates adoption (`used_entries`), optional effect attribution (`--attribute-effect`, `effect_review.skip_allowed: true`), and evidence/lifecycle actions.

`--attribute-effect '{"entry_id":"N","verdict":"helped|neutral|unrelated|refuting","note":"...","lifecycle_action":"keep|demote|promote"}'` is the single formal attribution interface (repeatable; accepts a JSON object, JSON list, or JSON file; works with H+=0). `version` and unambiguous episode `execution_id` auto-bind from frozen `used_entries` (supply `execution_id` only when multiple executions in the episode adopted the same entry). Legally omit `--attribute-effect` when no rule was adopted or no new attributable evidence exists. `refuting` keeps its default pause unless explicitly managed. Publication, adoption and effect are distinct. See [existing-entry utility](induction.md#existing-entry-use-and-utility).

## 8. Offline induction

### `orx induction-material [--induction-id J] [--strategy S] [--task T] [--episode E] [--limit N] [--cursor C] [--related-top-k K] [--purpose modelling|implementation] [--query TEXT] [--executions EX1,EX2] [--view compact|detail]`

Read the scheduled review and comparable evidence. Choose modelling or implementation purpose; use `--query`/`--executions` to select comparisons. Read `result.material[]`, `related_history.executions[]`, `existing_knowledge`, `comparison_table` and `budget.next_cursor`. For a missing method detail, use the same `induction-material` with `--view detail --executions EX`; `--cursor` pages controls. Both retain the existing evidence budget. `baseline_knowledge` and `baseline_coverage` describe the delivered frozen baseline; current-library rules cannot replace it. See [choosing comparisons](induction.md#read-material-and-choose-comparisons).

### `orx induce --induction-id J --submission JSON_OR_FILE [--dry-run] [--force]`

Submit one review object: `result` (`new_rule|revision|evidence_added|already_covered|no_new_knowledge|insufficient_evidence`), `rule` (when/do/expect, when writing a rule), `basis` (kind/refs/analysis), optional `publication`. Read `result.induction_receipt`, `result.relations[].publication`, `committed`, `index_sync`.

`--dry-run` previews without settling J; remove it for actual submission. `--force` is for a justified override of the cold archive veto. The legacy advanced interface cannot be mixed with `--submission`. See [minimal submissions](induction.md#minimal-submissions) and the existing-entry operations below.

### `orx induction-status [--task T] [--episode E]`

Read `result.completed`, `result.pending_ids`, `result.signal_counts`, `result.observation_counts`. Resume pending IDs with `induction-material`. H+=1 requires one review, not publication; H+=0 adds no review. See [review outcomes](induction.md#read-publication-completion-and-learning-separately).

## 9. Independent diagnostics and inspection

The following sections are for maintenance and narrowly scoped diagnosis, not routine solving. They preserve native capabilities; this documentation is not an enforced access boundary. Runtime tool/data exposure is the integrator's responsibility.

### `orx doctor`

Read `solvers[].api_hint`, `executor`, `memory` and `retrieval_index` as needed. Module discovery (`available=true`) does not prove runtime/sandbox usability or license access. Use the API and limit hints; no real-instance probe is required.

### `orx contract [--kind strategy_outcome] [--payload JSON]`

Construct or inspect a strategy-outcome contract; not itself a prediction. Read `status` and `prediction_made`. See [contract CLI example](world_model_contract.md#contract-cli).

### `orx inspect --bank experience|strategic|archive|actions|snapshots|predictions|texts|evaluations|retention [--task ID] [--strategy S] [--status candidate] [--episode EP] [--evaluation ID] [--prediction ID]`

Read `result.bank` and the matching payload below.

Prefer specific IDs rather than whole-bank queries.

| Query | Material |
|---|---|
| `--bank experience --execution EX` | Complete execution |
| `--bank strategic --entry ENTRY [--rule-version candidate]` | Rule/version, `utility`, `status_view`, `forward_calibration` |
| `--bank predictions --prediction P` | `result.prediction.kind`, `result.prediction.prediction` |
| `--bank evaluations --evaluation ID` | One evaluation |
| `--bank texts --task T` | Task versions, match `task_text_digest` |
| `--bank values --value REF` | One saved value/body/fact/assessment |
| `--bank actions --task T --episode E` | Action history |
| `--bank snapshots`, `--bank archive`, `--bank retention` | Snapshots, retired cards, windows |

Forward calibration, publication/verification and actual use/effect are separate facts. `validated` or an adoption count is not evidence that a rule helped. Use `--status suspect|dormant` for retirement review. Read a numeric `--rule-version` when a particular published version is needed.

## 10. Corrections and store maintenance

These are explicit recovery/maintenance operations, not routine solving steps. Use only within the authorized host maintenance scope; these commands are not a way around a solving limit.

### `orx exclude-execution --execution EXECUTION_ID --reason "..." [--superseded-by EXECUTION_ID]`

Withdraw incorrect facts while retaining the correction record. Do not exclude genuine failed solves.

### `orx restore-execution --execution EXECUTION_ID --reason "..."`

Restore active evidence; rebuild the execution index and refresh derived feedback when needed.

### `orx retire --entry NUMBER --reason "..."`

Explicitly retire a rule to the cold archive after inspecting its use and evidence. `--evidence-execution-id EX` (repeatable) cites supporting facts.

### `orx rebuild-index [--layer both|execution|strategic] [--dry-run]`

Rebuild after backend setup/change, deferred indexing or restored evidence. Preview with `--dry-run`.

### `orx archive-calibration [--dry-run]`

Archive out-of-window calibration detail; close-out also performs maintenance.

### `orx enforce-window [--window-episodes N] [--open-grace-days D] [--dry-run]`

Enforce the evidence window while protecting calibration and late-check scopes. Preview first when inspecting impact.

### `orx context --task t.json [--episode ep1] [--top 3] [--cir cir.json] [--math JSON] [--include-unverified] [--no-persist]`

Build and save a frozen prediction input for inspection or explicit reuse. `plan-next` builds its own shared context. Use `--no-persist` to preview or `orx context --context-id CTX_ID` to read an existing context. Read `result.context_id`, `joint.math`, `joint.unknowns`, `missing` and `degraded[]`. See [input identity and context reuse](world_model_contract.md#1-prediction-inputs).
### Stored forecasts and their conventions

`orx inspect --bank predictions --prediction P` returns the forecast at `result.prediction.prediction` and the kind at `result.prediction.kind`. If no candidate has eligible U, read the refusal, `failure.kind` and notes; repair the input/provider settings before planning again. See [forecast diagnostics](world_model_contract.md#stored-forecasts-and-their-conventions).
### `orx bind-strategy --prediction ID --action ACTION_ID`

Recover a historical association only. Inspect `binding_mismatch` versus `binding_unknown`; close-out decides eligibility by signal. This command grants no execution permission. See [binding compatibility](strategy_outcome.md#optional-cli-selection-confirmation-and-historical-binding).
### `orx amend-cost <execution_id> [--override llm_tokens=1840,tool_calls=9] [--usage-file JSON|PATH] [--usage-host HOST] [--usage-source host] [--mode replace|increment] [--source agent_observed|agent_estimate|provider_usage] [--force]`

Update a recorded cost with matching scope and provenance. Default `replace`; `increment` adds an observed amount. Read `cost`, `cost_measured`, `still_missing` and `usage` if supplied.

### `orx snapshot --task t.json [--episode ep1]`

Inspect progress and budget; save a compact condition receipt. For reusable prediction inputs use `context`. See [context reuse and expiry](world_model_contract.md#context-reuse-and-expiry).

### `orx action --report TYPE --task t.json [--episode ep1] [--params JSON] [--outcome JSON] [--cost JSON] | --amend-cost ACTION_ID --cost JSON`

Report actual external actions (`model|select_strategy|verify|finish_task`) with task JSON, not bare task ID. `--params`, `--outcome`, `--cost` are JSON objects/files. An action report does not submit G attribution. Read the returned action ID, status and outcome; retain real evidence references and actual cost. A `verify` report cannot replace `check-task`.

### Implementation and correction reports

The host reports `implementation_facts`, `implementation_coverage` and `correction_coverage` with the selected P, actual event/action times and evidence references. Unknown or incomplete coverage must remain explicit. These are host-supplied facts. Solving Agents retain actual failure/repair/check artifacts and report uncertainties through the configured host; they must not fabricate event identities, coverage or root causes to obtain a numeric label. Read [observation meanings](episode_closeout.md#implementation-observation-and-correction-counting).
### `orx calibration [--min-samples N] [--rebuild]`

Read published `wm-calib/3` statistics by model, metric, unit and scope. Read each reported denominator; low support is `insufficient_evidence` with `reliability:null`. `--rebuild` is for repair/migration, not a routine solve step. See [calibration and retention](episode_closeout.md).

## Input lifecycle and fixed-memory maintenance

`orx context --context-id CTX --audit` reads a retained manifest. A released working input is not reconstructed from today's bank; use [context expiry recovery](world_model_contract.md#context-reuse-and-expiry).

These installed CLI operations belong to host/developer maintenance. They are listed here for command lookup, not performed during ordinary solving:

```bash
orx --home BASE fork-memory --destination NEW_HOME
orx --home COPY maintain-snapshots
orx --home COPY maintain-snapshots --apply
```

`fork-memory` creates a per-question copy and refuses an existing destination. `maintain-snapshots` previews by default; `--apply` performs the reported maintenance. Do not run maintenance or change a formal experiment home without the host's explicit instruction.
