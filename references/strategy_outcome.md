# Strategy-outcome prediction service

Use this page for scored candidate selection, utility, and execution binding. Follow [SKILL.md](../SKILL.md) for the full solving flow.

- Default plan protocol: `wm-so-joint/1`; independent protocol: `wm-so/1`
- APIs: `ORHarness.predict_strategy_outcome` and `bind_strategy_outcome`
- [Prediction inputs and output fields](world_model_contract.md)

## 1. Plan and select

`plan-next` freezes one shared input, jointly forecasts G/C/R/H+ for the proposed methods and selects by U. Each candidate keeps its own prediction ID, score and H+. Stable score ties preserve proposal order. Planning spend is separate from the subsequent candidate window. The host owns prediction-mode and experimental configuration.

Read `result.selected_prediction_id`, `result.selected_score`, `result.authorization`, and the candidates' `prediction_status`, `execution_allowed`, `execution_refusal_reason`, and `score`. If no candidate is authorized, use the returned status and refusal details. Same-Episode overlapping planning returns the existing in-progress decision without another WM call. A running Execute must settle before conflicting replanning. Different tasks/Episodes remain independent.

Use the selected P in `execute --prediction P`. It claims the scored prediction and records adoption before starting the solver. A local technical repair keeps P and the original selection, with `--repair-note TEXT`. Each task permits three selected candidate Attempts; each permits at most three real Executes (first plus two retries, or fewer under `OR_HARNESS_MAX_EXECUTION_RETRIES`). Real failures consume slots; pre-execution authorization/path refusals do not. Substantive solver, method, material config or problem-scope changes, ended windows and exhausted allowances require a new real decision. Reconfirming a selection never resets it. See [the H+ review handoff](induction.md#when-to-start-induction) for the separate induction decision.

## 2. Propose candidates and inspect saved forecasts

```bash
orx --world-model URL::MODEL plan-next --task t.json --episode ep1 \
  --candidates '[{"name":"joint assignment","steps":["Build the coupled model","Solve and check original constraints"],"solver":"highs","config":{"time_limit":60}}]'
# P = result.selected_prediction_id
# Recover lost output only when needed, without another WM call:
orx plan-next --task t.json --episode ep1 --resume latest
```

The same candidate list format handles one or more proposals. Resume reads
the saved decision and live permission without a new model call. The Python service
`ORHarness.predict_strategy_outcome()` remains the planner's prediction entry;
advanced Python callers can reuse an explicit frozen context. Independent API
forecasts remain readable and need a scored plan before formal execution.

**Candidates.** A candidate is a `CandidateRef` (or a legacy `ActionSpec`, whose execution params and budget hint are preserved verbatim and whose unmappable scopes are refused). A candidate may cover modelling / decomposition / solving / repair — it is not just one solver call. The service does NOT generate candidates — they come from YOU (there is no built-in strategy directory to enumerate, and `recall` is a report on real memory rather than a menu) — and it never generates solve.py.

**Candidate identity.** The same `strategy_id` under a different solver, `time_limit`, `mip_gap`, `seed` or step scope is a DIFFERENT candidate: the config travels with the candidate into the prediction, the score and selection (a contradictory execution config is refused) and the execution association, so a result is never attributed to a configuration that was not the one predicted.

The provider receives the frozen context, the candidate, and the decision's benefit convention. In `benefit.notes`, connect a decisive task requirement to the proposed step and its expected consequence. For example, choosing factories separately for two products can violate an original requirement to produce them at the same factory. When numeric G is unavailable, retain the explanation.

G (`wm-g-faithful/2`) predicts effective completion and sufficient verification
of the original task by the current Agent and Harness, given faithful execution.
Understanding, modelling, solving and verification limitations affect G. An
evaluable faithful run that fails or lacks sufficient credible verification is
G=0, including when the cause is unknown; G=1 needs verified original-task
completion. Unknown denotes missing opportunity, fidelity or key evidence,
external disruption or a defective evaluation standard. Pure technical failure
without an evaluable result belongs to R. `/1` forecasts retain their original
labels and calibration groups. See [G attribution](episode_closeout.md#g-attribution-evidence).

Use `trace.unsupported_fields` and the saved call diagnostics to inspect unusable predictions. [Forecast recovery](commands.md#stored-forecasts-and-their-conventions) describes the CLI outputs.

## 3. Score one or more candidates

```bash
orx plan-next --task task.json --episode E --candidates candidates.json \
  --cost-scales '{"tool_calls":30}'
# Read result.selected_prediction_id P and result.selected_score.
orx execute --task task.json --prediction P --code ws/solve.py --workspace ws
```

One JSON candidate list works for single and multiple strategies. Horizon is 1;
default bounds are 3 candidates, 6 calls and 120 seconds. Known budget limits,
provider errors and truncation retain their existing rules. There is no universal
`U > 0` threshold. With comparable G the score is `alpha*G - beta*C - gamma*R`;
H+ never changes this score. When no candidate has comparable G there is no
executable selection. Eligible partial U is allowed and records its omissions.

R is `max(p(event))` over the events `implementation_failure`, `timeout` and
`environment_failure` that EVERY participating candidate supplies as a finite
number in [0,1]. It is a maximum single-item risk score, NOT a joint failure
probability. An unknown event is dropped for the whole comparison: when the common
event set is empty (or participants were archived under different R conventions),
R is omitted for everyone. An explicit zero is a supplied value; a duplicate event
or an illegal probability makes that event unknown. Other event probabilities
remain diagnostics. `scoring_basis` reports the participating events, the per-
candidate probabilities, the omitted events with reasons, and the maximum's source.

Use a sufficiently supported historical event base rate under matching observation
rules as an empirical reference, then adjust using concrete implementation
requirements, comparable failures/successes, interface experience and verified
reusable scripts. It is not the candidate's conditional probability or a fixed
default. Weak candidate evidence does not justify a large unsupported departure
or invented differences; when neither source supports an estimate, omit it with
the existing reason fields. Probability estimation remains the LLM's judgment.

Local R cases include bounded `work.name` and up to three `work.steps`, using
recorded performed work first, otherwise planned work with `work.source="planned"`.
The selector prioritizes technically comparable known implementation labels, then
interface, other observed events and similarity; timeout/environment cases remain
eligible. `selection.n_same_interface_cases`, `n_known_implementation_labels` and
`n_same_interface_known_implementation_labels` count only final delivered cases
and refresh after budget trimming, including summary-only delivery. Unknown is
never counted as a known label. Global/interface rates stay separate from these
local counts. See [R observation boundaries](episode_closeout.md#implementation-observation-and-correction-counting).

C first intersects finite nonnegative predictions of the FOUR active
candidate-window dimensions with identical measurement scopes, then removes
dimensions without a reliable independent scale. The active C targets are
`remaining_latency_s`, `output_tokens`, `tool_calls` and `retries`; every one
covers the candidate implementation window (planning completion to the next
real planning start or task termination). Execution-only `latency_s` (one
attempt's sandbox wall-clock), `solver_runtime_s` (the solver's inner runtime)
and raw `llm_tokens` (input plus output) remain recorded observations for
diagnostics/audit, but they are NOT prediction targets, not U terms and not
C-calibration dimensions. Explicit zero is a value; unknown is never imputed as
zero or a maximum cost.

The token term in U is `output_tokens`: tokens generated by the solving Agent and independent WM calls within the current candidate implementation, excluding current/next plan-next. The known task text and
its length inform that forecast but are not generated-token cost. Later
modelling, code, self-checks and expected repairs/retries are included. Raw
`llm_tokens` remains input plus output for usage and budgets; old predictions
keep that meaning and cannot supply the new token term. `output_tokens` has
its own weight; an old `llm_tokens` weight does not supply it. Its scale must
come from output-token history, its cold-start default or an explicit
`cost_scales.output_tokens`, never a total-token scale.

Each retained dimension uses `predicted_d / (predicted_d + scale_d)`.
At the scale it is 0.5; at twice the scale it is 2/3, without a hard cap.
`plan_next` uses the complete frozen `history_retrieval.global.c` P50 when
that dimension has at least five valid observations. Otherwise it uses the
cold-start scale below. Supported medians receive the positive floor;
missing observations never become zeros. Retries history must use the current
corrective-round observation rule. The existing configured closed-episode
calibration window supplies the statistics, independently of provider trimming.

| Dimension | Cold-start scale | Minimum historical scale |
|---|---:|---:|
| `output_tokens` | 15000 | 1000 |
| `remaining_latency_s` | 350 | 30 |
| `tool_calls` | 25 | 1 |
| `retries` | 1 | 1 |

Explicit `limits.cost_scales` / CLI `--cost-scales` override each dimension;
other dimensions still use history/defaults. Scalars and structured values
are supported, for example
`{"tool_calls":{"scale":30,"scope":"remaining_to_candidate_end","reference":"training-v1"}}`.
The existing `peak` key remains an alias for the soft reference, not a cap;
`scale` takes precedence when both are supplied. Non-object scale maps are
rejected. An explicitly invalid, nonpositive or mismatched dimension is omitted
without falling back silently. History provenance records version, support and
source IDs. Every candidate shares these independent scales: current forecasts
and current planning spend never determine them. Positive dimension weights
are renormalized over the retained set; raw values and omissions stay auditable.

### C resource weights and explicit overrides

Defaults are resource preferences, not fitted probabilities: `remaining_latency_s=1`, `output_tokens=1`, `tool_calls=0.5`, `retries=0.5`. Positive weights are normalized over common valid dimensions. No common C dimensions means C is omitted, not zero. Read `scoring_basis` for scales, participating dimensions and omissions.

An explicit `plan_next(limits={"cost_weights": ...})` overrides Harness/global CLI `--cost-weights`, which overrides defaults. An explicit map replaces defaults: omitted or zero-weight dimensions are disabled; `{}` disables C. A legacy `llm_tokens` weight does not supply `output_tokens`; ignored keys appear in `cost_weight_diagnostic` without changing the supplied map. Use only declared task preferences or host-authorized overrides.

```bash
orx --cost-weights remaining_latency_s=1,output_tokens=1,tool_calls=0.5,retries=0.5 \
  plan-next --task task.json --episode E --candidates candidates.json
```

## 4. Budgets, stops, and archiving an interrupted run

**A declared budget caps SOLVING, and the stop is the HOST's.** `orx budget --task T [--episode E] --declare 'dim=value,...'` declares (and replaces) a task/episode budget. It is a cap over real consumption, not a promise: the framework REFUSES to START new solving work once a budget is spent, but it does not itself kill a running process.

**Dimensions and scope.** OBSERVATION dimensions are `llm_tokens`, `output_tokens`, `tool_calls`, `solver_runtime_s`, `retries`, `latency_s`, `remaining_latency_s`. A wm-so/1 C PREDICTION may name only the four active candidate-window targets: `remaining_latency_s`, `output_tokens`, `tool_calls`, `retries` (contract marker `wm-c-predict/6`, observation window `wm-c-window/3`). Raw attempt usage accumulates over the EPISODE (recorded + staged executions, own-cost actions, unparented prediction calls, deduplicated by execution id). `llm_tokens` retains the input-plus-output budget total. The two WALL-CLOCK dimensions are NEVER summed — attempts may overlap, and overlapping prediction ranges would double-count the same span — so they are reported per item. Full decision-window reports are observations, not extra attempt charges.

**Generated-token observations.** C predicts `cost.output_tokens`; saved
forecasts expose it under `cost.expected.output_tokens` and declare it in
`expected_measured`. Omit an unknown value (or use JSON `null` with a reason in
`unsupported_fields`); an explicit zero remains valid. For example, a trusted
complete same-window host report with 10,000 `prompt_tokens` and 400
`completion_tokens` supplies 400 Agent output tokens; C adds measured independent in-window WM completions once. With no later WM generation, `output_tokens=400`, while raw usage and
the `llm_tokens` budget still count 10,400. Reasoning tokens already included
in completion are counted once. Repairs inside the current candidate window are included. A new planning start ends that window; a later independent candidate and its retries are excluded. Complete timestamped
call ledgers are sliced at those anchors and deduplicated by call ID; same-window
counter deltas can also establish output. Missing completion counts, partial
attempt totals or unclear boundaries leave output unknown. A raw total alone
does not establish output. Older trustworthy same-window reports can reuse
their recorded completion sub-fact without rewriting historical data.

**The PRIMARY latency is `remaining_latency_s`.** It measures wall-clock time from the shared planning action's completion through confirmed candidate completion, the next real plan-next start or task termination, including current modelling, solving, checking, repairs and failure analysis; exclude planning calls. The current decision's retrieval, context, prediction and scoring are sunk; post-task induction/publication are outside the window. `cost_scope` declares this boundary for every candidate. `solver_runtime_s` and attempt `latency_s` remain execution observations. Missing boundaries leave the remaining span Unknown.

**C evidence (`wm-c-history/1`).** `prediction_context.cost_evidence` carries LOCAL similar historical executions recalled through the shared embedding retrieval (up to 10, fewer when fewer pass the similarity floor) with the four actual candidate-window dimensions, a `missing_dimensions` list, the observed scope/window and source references, plus a `global_cost` block with the pre-decision n/p50/p90 per dimension, prediction-vs-actual error direction and rank correlation. The ONE hard applicability constraint is the measurement window: every case covers the same candidate implementation scope, never one sandbox attempt or an inner solver runtime. There is NO phase classification: `current_conditions.phase_used` is false, and a current model artifact is ordinary context in `reusable_artifacts`. The ONLY hard exclusion is an incomparable measurement window (different scope or incomplete coverage). Strict means the same known family and NO known structure/solver/config difference; a same-scope case with any known difference (a different solver such as HiGHS vs CBC, a different config, a different structural field) or an unknown condition is `broader_reference` with explicit `differences`/`unknown_conditions` and a lower `relevance_weight` — it is NOT discarded. Missing dimensions stay missing, never zero. `history_retrieval` records the embedding backend, the per-view similarity floors, admission counts and any degradation. The complete audit population and its condition groups stay in the published summary under `conditional_cost`.

First compare the candidate steps against the reference workflow: what model can be reused, what must be rebuilt, and what additional subproblem solves, merges, acceptance checks or evidenced repairs occur. Estimate effects in raw resource units, using generated-token evidence for `output_tokens`; do not add steps already included in a historical total. Close estimates are valid when supported. Cite range/case references in `evidence_basis`; use `unsupported_fields` for unavailable dimensions. `cost` contains resource fields only, and `cost.expected`/`expected_measured` retain their declaration semantics. Host rounds explain costs but are not a new cost dimension. Neither global nor single-case C residuals generate directional instructions; old cached C reminders are filtered at both provider boundaries.

**Retry counts.** Each real execution records only its own retry increment
in `cost.retries`: the first attempt of a task/episode adds 0, each later
attempt adds 1. Switching strategy, solver or candidate does not reset that
chain. Failed and interrupted attempts count; replanning and rechecking an
existing execution do not. Recording the same execution again does not add
another attempt.

In a current `remaining_to_candidate_end` forecast, `cost.retries` predicts the
expected number of additional corrective/retry rounds started from that
prediction's decision through the current candidate's end, excluding subsequent independent candidates.
Initial implementation is excluded, and a candidate proposed after a failure
is still that NEW candidate's first implementation (not a retry); a failure,
local repair and resubmission in one continuous round count once. Use nonnegative fractions, explicit zero or
Unknown, without a 0.1 default/floor. The request freezes
`wm-retry-corrective-rounds/1` under `cost_scope.retries_convention`; the trace
keeps `cost_observation_rule_versions.retries`. Complete host coverage is needed
for a comparable actual; partial observations retain a lower bound.

Formal execution increments/quotas still use their original 0/1 accounting and
do not count local repair events. Archived `wm-retry-additional-attempts/1`
forecasts keep their original formal-attempt definition without mixing with new
corrective counts. Other C dimensions/normalization/weights stay unchanged.
The host supplies corrective-round coverage; a formal attempt count cannot replace it. See [C observations](episode_closeout.md#c-observations).

**Four honest states** (`orx budget` prints `result.status`):

| State | Meaning |
|---|---|
| `no_budget_declared` | consumption is aggregated but not judged |
| `ok` | every declared dimension measured and within the limit |
| `unconfirmed` | known spend within the limit, but a declared dimension is UNKNOWN — actual remaining budget is NOT confirmed |
| `exceeded` | a measured dimension is over the limit |

`unconfirmed` is **not** "within budget": a declared dimension that no record measured leaves the true remaining budget unknown. Never read it as headroom.

**Two kinds of overrun, two different responses.** The view reports `exceeded_dims` (each with its `scope`) plus two booleans:

- **`episode_exhausted`** — an EPISODE-scoped cumulative dimension is over the limit. This STOPS the task: `execute` and `plan-next` refuse to start new work (they raise `BudgetExhausted` before any action, prediction or sandbox touch).
- **`attempt_limited`** — only `latency_s` on one attempt is over. This is a FAILURE to keep (the attempt stays recorded with its cost) and a RETRY is allowed: one slow attempt must never permanently block the rest of the task.

The gate reads the SCOPE, never the bare `exceeded` status.

**Reaching a cap is a stop even when the number is AT the limit.** A 100-tool-call cap refuses the 101st call, so the recorded count can be exactly 100 — never `> 100`. The stop is therefore carried by the HOST's own reason, recorded as an episode-termination mark; the ledger is not asked to infer it from a numeric comparison.

**The host cancels; the framework archives.** When the host has confirmed the process is gone (it cancelled it, or it exited), it records the stop:

```bash
orx record --session --task T --episode E \
    --reason "tool_calls reached 100" --cancelled \
    [--attempted-execution EX_ID] [--override llm_tokens=...,tool_calls=...]
```

Keep any staged EX, actual measured spend and the host's reason. The command ends interrupted actions or records task termination when no attempt exists; it never fabricates a solve. Repeating the same stop is idempotent.

**Finishing is never gated.** `record`, `check-task`, `record --session`, archiving and `close-episode` do NOT go through the solve gate — the host's finish path must complete even after a stop. After the stop is recorded the interrupted action is no longer `running`, so `close-episode --terminal budget_exhausted` evaluates instead of returning `pending`. The stop does not rewrite observed quality/cost and does not turn a benefit into 0: what could be observed is kept, what could not is marked interrupted/unknown.

**A budget does not replace the solver's/executor's own limits.** The executor's per-attempt wall clock (`timeout_seconds`) and a script's own solver time limit still apply and are separate: one bounds a single attempt's EXECUTION, the other caps the whole solution's SPEND. They are not the same default and must not be copied from one to the other. `latency_s` (what is MEASURED) is likewise not the same as `timeout_seconds` (what is ALLOWED).

The actual host owns its session caps and process supervision. After a confirmed intermediate candidate stop, use `record --session --scope candidate --interrupt-id ID --interrupt REPORT` with actual cause, phase, round, timestamps, applicable wall budget and provenance. It ends the open candidate without closing the episode; an unchanged candidate cannot regain permission by relabelling. Next planning receives saved feedback and, when supplied, real `--wall-clock` conditions. Unknown causes remain unknown. Final task termination retains the default episode scope. See [session stop reporting](commands.md#6-record-facts-and-cost).

## 5. Associating the real execution (before it runs)

```bash
# the ordinary flow: the association is established BEFORE the run
orx execute --task t.json --prediction PREDICTION_ID --code ws/solve.py --workspace ws
```

**The association is established before the execution, and the observation is added after it.** `execute --prediction` reads the FROZEN candidate, checks it, and takes the strategy/solver/episode FROM it — the caller does not re-type what the prediction already fixed: the**problem identity** must match (a changed task/data/CIR is a different problem; writing the `model` after predicting is NOT a change), the prediction's status must be usable, and a prediction already claimed by another attempt is refused (one attempt per selected prediction). A path error, a contradictory explicit argument or a claimed prediction is reported BEFORE anything runs, so no execution evidence or solver spend is produced; the action and its link are persisted before the sandbox starts, so an interrupted execution still shows which attempt the prediction was testing. What the run then adds is the RESULT and the OBSERVED configuration — never a re-interpretation of the candidate.

The action's `execution_config` contains what the executor observed and any script receipt stamped for this attempt. Unreported values appear in `binding_unknown`; reported deviations appear in `binding_mismatch`. The `bound_action_id` identifies the action. `trace.comparable` also requires a complete scope and matching identity. Read [per-field evaluation](episode_closeout.md#4-the-per-field-evaluation) for which comparisons the observations support.

`bind-strategy` supports historical pairings and idempotent binding of an authorized adoption. The scored selection is the execution permission.

## 6. Compatibility

Read historical forecasts with their own metric, rule and scope; they do not authorize a current execution. Normal solving uses the selected prediction and current `execute --prediction` binding.

## Optional CLI selection confirmation and historical binding

### `orx choose-next --decision ACTION_ID (--prediction P | --chosen spec.json | --rejected) [--note "..."]`

Optionally confirm a saved decision's scored winner or record its rejection.
Use `--rejected --note TEXT` to record why the plan was rejected. Normal solving
continues directly from `plan-next` to writing the solve code and `execute`.

`result.action_id` identifies the framework's selection action. Repeated
confirmation reuses that action and observation window. Existing
`selection_action_id` reports remain supported. Confirmation does not consume
the prediction or change execution authorization.

### `orx bind-strategy --prediction ID --action ACTION_ID`

Recover the association between a saved prediction and an action already run. Compare their identities and observed configuration. Read `binding_mismatch` for a known mismatch and `binding_unknown` for missing evidence. [Close-out](episode_closeout.md) determines eligibility by signal. Execution permission comes from `plan-next`.
