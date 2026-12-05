# Episode close-out and experience calibration

Use this reference to close a task, read the resulting evaluations, and interpret the evidence published for later predictions. For planning and prediction inputs, see [scored strategy selection](strategy_outcome.md) and the [world-model contract](world_model_contract.md).

## 1. Units of observation

| Unit | What it covers |
|---|---|
| Execute | One real `execute_strategy` action and independent execution evidence. A script may make multiple solver calls. |
| Candidate Attempt / implementation window | One selected frozen Prediction, including modeling, bounded Executes, local repairs and checks; one candidate Evaluation. |
| Episode | The task interaction through its terminal state. |

## 2. Closing an episode

```bash
orx close-episode --task t1 --episode ep1 [--terminal completed|failed|aborted|budget_exhausted] \
    [--finish | --finish-action ACTION_ID] [--min-samples N]
```

Use the normal order: execute → necessary self-check/verification → final `check-task` with supported G attribution (or honest Unknown) → record → commit the answer → close episode. This lets the first Evaluation use the final check's facts, without post-closeout recovery. A framework `passed` verdict covers only the declared checks. Analyse a failure or broken verifier and record unresolved findings honestly; do not silently call it a pass or delay a failed/aborted closeout merely to force a numeric G label. Pass the actual terminal state. After actual task completion, `--finish` records the native `finish_task` fact before publication; use `--finish-action` instead when that real event was already recorded. Replays reuse the event and known running actions block the declaration. Plain closeout without either option remains publication-only and supplies no observed end boundary.

Close-out evaluates bound predictions, publishes calibration, and records rule use. It also returns `entry_usage`: the entries this episode actually adopted (version resolved from their frozen `used_entries`), their read-time utility totals, and `effect_review.pending` — this episode's adoptions with no current valid effect judgement. Record those judgements with `--attribute-effect` on the same close call (valid for H+ = 0 too); a `refuting` judgement keeps the existing default pause, and `keep`/`demote`/`promote` is an explicit management decision. `retire` remains explicit. Read `task_checks` for counts by verdict and for unchecked attempts. If the result is `state="pending"` with `closeout: null` (exit 2), finish the listed `unfinished_actions` and retry. Repeated close calls return the saved record.

During library building, take the review IDs from `result.induction_schedule.pending_ids` and follow the [induction handoff](induction.md#take-a-required-review).

### Final check revisions and external runners

Each `check-task` creates a new revision. Its G assessment is bound to that action and check signature and is never inherited automatically. Submit matching attribution when facts, evidence or the acceptance basis change; otherwise reuse the final check. A plain recheck after a valid attributed check can replace that revision and leave G Unknown. `execute` and `record` do not perform task checks or closeout for you.

## 3. The real outcome summary

The action log and execution records supply the observed results for each bound prediction.

- **Benefit** uses the prediction's declared metric, unit, and scope. New candidate windows attribute G to the terminal authorized Execute in submission order, with its own fidelity and task-check evidence; earlier technical failures remain separate facts and never become false G=0. The original-task check is reported under `evaluations[].benefit.task_check` alongside solver quality.
- **Cost** uses `ExpectedCost.scope`. Add cumulative resource measurements once per attempt, including failed attempts. Current remaining-scope `retries` counts started corrective rounds from the decision anchor with complete host coverage, rather than summing execution increments. Read `n_measured` and `complete` before comparing a value.
- **Risk** uses the observation unit for each [risk event](#technical-r-observations). Implementation R reads the selected candidate window; timeout/environment R read the first formal Execute; later events remain execution facts.

| Cost scope | Measurements |
|---|---|
| `attempt` | The bound execution. |
| `strategy_window` | The matching selection round. Two in-scope executions with 11 and 17 seconds of solver time contribute 28 seconds. |
| `remaining_to_candidate_end` (default) | Current `wm-c-window/3`: shared plan-next `ended_at` through confirmed candidate completion, the next real plan-next `started_at` or actual task termination; include current implementation, checks, repairs and failure analysis. Exclude planning and later candidates. |
| `remaining_to_task_end` (historical) | Archived `/2` uses planning `ended_at` through task termination; archived `/1` keeps `started_at`. |

For current C, the end must be confirmed candidate completion, a real next planning start or task termination; retries, record and closeout publication alone do not end it. An arbitrary last action is not task end. `remaining_latency_s` is one wall-clock span, not summed runtimes. `output_tokens` combines trustworthy solving-Agent completions and independent in-window WM completions once; planning and induction are excluded. Raw `llm_tokens` still means input plus output for usage/budgets. The host supplies timed usage/coverage, sliced by Harness; missing boundaries or incomplete counters keep dimensions Unknown or lower bounds, never zero. See [record/usage commands](commands.md#6-record-facts-and-cost).

## 4. The per-field evaluation

Current `retries` forecasts use `wm-retry-corrective-rounds/1`: count distinct
extra correction/retry rounds started from this decision through the candidate
end, excluding later independent candidates. Initial implementation and planned
substeps are excluded. A formal failure, local repair and resubmission in one
continuous round count once. Complete host corrective coverage is required;
otherwise report a lower bound/Unknown without scoring it as a complete actual.
Archived `wm-retry-additional-attempts/1` forecasts keep their original additional
formal-attempt target; execution budget increments remain separate. See
[implementation observation and correction counting](#implementation-observation-and-correction-counting).
Absolute/signed errors include zero values; log errors require positive values
on both sides and report their coverage.

| Field | Evidence for comparison |
|---|---|
| Solver quality (`solution_quality`) | The same measured metric, unit, and scope. A feasible solution without a measured gap or bound stays `unverified`. |
| Faithful-execution benefit (G) | In-scope faithful execution and original-task acceptance → 1. Faithful execution and confirmed failure caused by the candidate method → 0. Missing attribution or acceptance evidence → unknown. See [G attribution](#g-attribution-evidence). |
| Completion (`task_result_check_passed`) | The execution's own confirmed `passed` or `failed` verdict → 1 or 0. In attempt scope, an attempt that ran and failed without a usable result also supplies 0 (`confirmed_failed_no_result`). Otherwise an unchecked or insufficient result stays unobserved. A window is evaluated at its end. |
| Cost | A complete measured value for the predicted dimension and scope. Estimates and one-sided token counts stay out of the measured total. See [C observations](#c-observations). |
| Risk | The original probability and an attributable label for the same event and observation rule yield a Brier score. |
| Interval | An `outcome` interval uses the comparable observed value for coverage and width. `mean` intervals are marked `unobservable` in this build. Read coverage by `interval_by_kind`. |

Read `binding_mismatch` for recorded disagreements and `binding_unknown` for unreported fields. A wrong task, episode, strategy, or round, or a prediction made after the action started, blocks the comparison. A reported solver or config deviation blocks outcome comparisons and keeps measured cost. Missing config receipts and differences in method wording are reported for review. Check the action's `execution_config` for observed values and sources.

If the executor raises before returning a record, close-out has a linked failure fact for the interrupted attempt. Read that failure and its measurements separately from the retry. `bound_action_id` remains the first Execute compatibility pointer; ActionLog entries sharing the prediction and original selection define all authorized Executes. `execution_bindings` retains per-action observations and `retry_of` links consecutive submissions. In each evaluation, `eligibility` explains which fields can be compared, and `calibratable` is true when at least one field was evaluated. Read `exclusion_reasons` when none can be compared. Running scopes stay `pending`.

## 5. The experience calibration summary

Read each Evaluation by field: eligibility, observed value, scope, version, coverage and reason. A valid bound prediction can still have unobserved G/C/R dimensions. Aggregate error statistics require the reported support; low support is `insufficient_evidence`, not a measured zero. Calibration describes past forecasts and never corrects the current candidate automatically.

### Observation rules

Read each metric and observation-rule version: current G uses `wm-g-faithful/2`, current implementation R uses `wm-r-implementation-window/1`/`wm-r-max-event/2`, and timeout/environment retain formal-attempt scopes. Legacy labels remain under their original rules; missing versions stay unknown. A solver-quality observation and an original-task check are different facts.

### Technical R observations

Current executor receipts retain submission, launch, sandbox-setup, runtime and
result failure stages. Explicit script-contract violations are implementation
failures; unavailable isolation/dependencies/licences are environment failures;
an input/framework rejection with unconfirmed responsibility stays Unknown.
Legacy records keep their original evidence. A rejection has formal timeout=0
and `runtime_eligible=false`, with no claim that an algorithm actually avoided
timeout. `technical_r.runtime_coverage` exposes started/not-started/unknown
attempts separately; the formal timeout event, aggregation and historical
metrics are unchanged. See [executor diagnostics](commands.md#submission-and-runtime-diagnostics).

R is the maximum valid single-event probability common to every ranked
candidate, never a joint probability. Current scoring is `wm-r-max-event/2`.
Probabilities remain finite JSON numbers in [0,1]; missing/invalid/duplicate
events stay Unknown. The event set and U coefficients do not change.

`evaluations[].risk.implementation_observation` uses
`wm-r-implementation-window/1`: actual selection through implementation,
execution and necessary technical verification, ending at the earliest evidenced
technical completion, next real planning start or real task termination. One confirmed substantive defect supplies 1,
even when repaired locally or recovered internally. Zero needs actual
implementation and complete coverage; final execute success alone is insufficient.
Expected handling, probes and confirmed environment/framework faults do not label
implementation risk. Timeout/environment labels in `r_events_observation.events`
target the first formal Execute for new candidate permissions; later event facts remain recorded.
Report `candidate_complete=true` only after the candidate's necessary checks and
repairs are complete: it closes C/R's implementation window and Execute permission.
Closeout publication revokes the old permission but cannot supply a missing measured end time.

`execution_features.technical_outcome` is still the separate formal submission
diagnostic under `wm-r-technical/1`. It can report formal success 0 after a valid
result, independently of a new implementation-window positive or Unknown.
Existing sourced `technical_failure_evidence` and archived prediction conventions
remain readable without rewriting history.

Read the observation rule, coverage and eligibility with each risk value. Legacy formal labels and current implementation-window labels remain distinct; neither is silently converted. `implementation_evidence` retains referenced failure/repair/check facts for reflection and induction.

### Implementation observation and correction counting

The implementation window begins at automatic selection (decision completion). Its end is the earliest evidenced technical completion (`candidate_complete=true`), next real planning start, or real terminal `finish_task.ended_at` in the same task/episode. A finish needs valid chronological timestamps and terminal status and must be visible at the observation cutoff. Duplicate later finishes do not extend the window; a finish contradicted by continuing bound execution cannot establish a clean negative. The cutoff only bounds readable facts; it cannot establish completion. Reporting by prediction ID resolves the original selection action. A selected candidate needs actual implementation evidence to enter the observation population. Report candidate coverage and task-end corrective coverage using the configured host reporting interface.

A last candidate with `candidate_complete=false` can receive implementation R=0 when trustworthy complete implementation coverage reaches the real finish, with no qualifying defect, interface mismatch or attribution conflict. A repaired substantive defect remains R=1. Missing termination or incomplete coverage remains Unknown. R may end at technical completion before C: C retains its declared resource window, including necessary checks and failure analysis.

Count distinct actually started corrective rounds, excluding initial implementation and later independent candidates. Several edits in one continuous repair are one round. Failure → repair → formal resubmission is one round when associated by real evidence. Complete host coverage is needed for a numeric actual; uncertain associations/times remain lower bounds or Unknown. Formal 0/1 attempt increments and retry permissions remain separate. Retain matching observation versions; never relabel legacy evidence.

### C observations

Current C uses `remaining_to_candidate_end` (`wm-c-window/3`): planning completion → next real planning start or task termination. Include current implementation, checks and corrective work; exclude both planning calls and later independent candidates. A last action alone is not task termination. `remaining_latency_s` is one wall-clock span; `output_tokens` combines Agent completions and independent in-window WM completions once. Raw `llm_tokens` remains input plus output for usage/budgets.

The host supplies actual timed usage and coverage. Matching complete reports, counter deltas or explicitly complete call ledgers can establish a dimension; missing boundaries, conflicting totals or partial ledgers leave Unknown/lower bounds. Formal 0/1 attempt increments are not started corrective-round counts. See [record and usage](commands.md#6-record-facts-and-cost).

Read `evaluations[].cost.observed_fact` even when C was unpredicted. Its `values`, `values_not_scored`, `lower_bounds`, conditions, dimension versions and source references distinguish observed facts from error pairs. Explicit zero is an observation; unobserved is not zero. Current calibration uses only `remaining_latency_s`, `output_tokens`, `tool_calls`, `retries`, with matching versions/scopes.

Later local C references require complete matching windows. `strict` means the same known family and no known structure/solver/config difference; `broader_reference` reports differences or unknown conditions with weaker comparability. Another solver's same-scope costs can inform work estimates; they do not prove intrinsic solver advantage. One candidate window is one reference even when it covers several executions. Inspect `reference_coverage` and missing dimensions; use [selection/scales](strategy_outcome.md#3-score-one-or-more-candidates) for U.

### Published feedback

Closeout publishes versioned facts for later predictions. New inputs use only evidence available before their cutoff; missing/expired facts remain missing. Display limits do not define the calibration population. Read local cases, Unknown reasons and their `detail_ref` through [prediction inspection](world_model_contract.md#4-inspect-a-prediction-and-its-input). A technical crash supplies no observed G, never an automatic G=0.

`same_task_comparisons` pairs different methods with the same frozen task, acceptance rule, observed solving conditions, scope, and version. Read actual solver and limits from `ExecutionRecord.solver` and `execution_features.execution_config.values/sources`, including recorded executor or action-stamped script receipts. Missing or conflicting settings keep observations as individual cases. The `check-task` report's `acceptance_rule.fingerprint` covers the full declared check, versions, thresholds, and reference provenance. Use it with `acceptance_id` when comparing cases. Two passes tie on binary acceptance, with a `verified_objective` retained when available.



### G attribution evidence

Submit `g_attribution` once as a **top-level** key inside `check-task EX --check check.json` (API: `check_task_result(EX, check)`). This is the single submission interface. It is an assessment of the captured execution and check, not part of `acceptance_rule.spec`, and is not submitted through `action --report verify`. Misplaced or invalid declarations are rejected before the check/action is written; the error identifies the field or unresolved reference. A generic check may omit attribution and leaves G Unknown.

A successful submission returns `g_assessment_ref`, bound to this execution and check revision. The verify action's `outcome.g_assessment_ref` and Evaluation's `benefit.attribution_ref` identify the immutable assessment. Use `inspect --bank evaluations` to resolve it; it cannot be reused for a different attempt or check.

Compare the frozen prediction with the actual method, captured script, result, logs, and check differences. Identify the affected premise, step, or execution condition only when those sources support it. Distinguish a confirmed cause from a hypothesis still to check and from an unknown cause; do not force `failure_source`. Solver `optimal`, a self-authored check passing, or disagreement with a reference alone establishes neither semantic correctness nor a failure cause.

Use the existing `g_attribution.assessment` for one to three sentences with necessary evidence references. Do not repeat the complete method, task, solution vector, or all checks; retain multiple independent causes when the facts require them. For example: "The captured script deducts coach capacity only in the start week, while the task excludes coaches from production throughout both training weeks, overstating second-week capacity. See the original training constraint and the captured script's availability calculation." If the script or timing has not been verified, state this as a hypothesis instead. Use reference answers and external correctness feedback only after the answer is committed, for offline analysis; do not return to solving to change that answer.

```json
{
  "semantic_probe": [{"path":"execution_features.solution_variables.CFC", "equals":1}],
  "g_attribution": {
    "method_fidelity":"faithful",
    "failure_source":"candidate_method",
    "acceptance_scope":"original_task",
    "acceptance_id":"factory-coupling/v1",
    "source":"agent audit of the captured implementation and result",
    "assessment":"The task requires BE and CFC at one factory; the candidate and code select separately, and the recorded assignments violate that condition.",
    "evidence_refs":["artifacts.submitted_script", "artifacts.workspace_result"]
  }
}
```

- Use `method_fidelity=faithful|deviated|unknown`, `failure_source=candidate_method|implementation|environment|reference_conflict|unknown` (use `unknown` on an uncontested pass), and `acceptance_scope=original_task|partial|unknown`. Name the stable acceptance standard in `acceptance_id` and record the source and grounds of the assessment.
- A `faithful`/`deviated` claim needs code evidence (`artifacts.submitted_script` or `solver.code_hash`); `original_task` coverage needs result evidence (`artifacts.workspace_result` or `execution_features.solution_variables`). Every declared reference must actually exist in this execution. If evidence is unavailable, use the corresponding `unknown` assessment and cite only available evidence (an empty `evidence_refs` is allowed for wholly unknown fidelity and coverage). This does not weaken numeric-label requirements. Inspect `method_actual` and match the recorded plan to the candidate.
- Under `wm-g-faithful/2`, G=1 requires faithful execution, an evaluable result and sufficient credible original-task verification. G=0 records failure to complete or establish that verification: partial self-check coverage, Agent-supplied `insufficient` checks, self-derived/circular evidence alone, or confirmed wrong answers with an unknown cause. G=0 does not prove the mathematical method wrong and does not require `failure_source=candidate_method`. Keep the actual cause and evidence, including unknown causes. The task-check verdict stays unchanged.
- Optional `evidence_status=sufficient|agent_insufficient|unavailable|invalid_standard|unknown` describes the assessment's evidence state. `agent_insufficient` records an observed verification limitation. `unavailable` means key framework/host/external facts are lost or inaccessible; `invalid_standard` means a defective task/reference prevents trustworthy evaluation. These and genuinely unknown evidence responsibility preserve Unknown. The status cannot bypass code/result references or create a positive label. When omitted, a valid bound check and attribution establish available evidence; inadequate coverage or support is Agent insufficiency. Without valid attribution, execution/result evidence or revision binding, G remains Unknown.

An unresolved conflict with a trusted independent reference yields G=0 when execution is faithful and evaluable. Record `failure_source=reference_conflict` and the actual conflicting facts; an unresolved cause is not missing opportunity. If the reference/standard itself has an evidenced defect that prevents evaluation, use `evidence_status=invalid_standard` and preserve Unknown. A sufficiently supported independent original-task check can establish G=1 after resolving the bad reference; merely claiming the reference wrong cannot. Hidden reference answers remain outside the solving/retry loop: use them only after answer commitment for observation and induction, without revising the submitted answer.

Use minimum sufficient verification; neither Unknown nor G=0 requires an extra solve or repeated `check-task`. Unknown remains legitimate for unexecuted/deviating methods, pure technical failures without evaluable results, external disruption, missing attribution/bindings or key facts, and defective standards. It does not replace an observed failure to verify. Unknown keeps its reason and coverage and contributes no numeric G error. Read historical observations with their original rule version.

## 6. Retention and late evidence

Read saved evaluations through `inspect --bank evaluations --evaluation EV`. Use the published scope/version and coverage; do not recover missing evidence from a current task or guess past facts. Released working inputs require a fresh decision, as described in [context reuse and expiry](world_model_contract.md#context-reuse-and-expiry). Late checks are for actual new facts or corrected evidence, never for forcing a positive G label.

Candidate-window permissions use the existing decision contract `wm-u-decision/2`, frozen with the retry policy in each prediction. Archived `/1` permissions remain one-execute records. Calibration groups and global bases separate these policies; older facts can remain explicitly broader references. No historical window is migrated or relabelled.
