# World-model prediction inputs and outputs

Use this reference to read a `plan-next` forecast and inspect the evidence behind it. See [strategy selection and execution binding](strategy_outcome.md) for how the planner scores and acts on the forecast.

New plans default to `wm-so-joint/1`; independent predictions retain `wm-so/1`. `inspect --bank predictions` reads archived M2 and retired knowledge-evolution records directly, without running their former prediction or feedback services.

## 1. Prediction inputs

`plan-next` builds one frozen `wm-context/4` context for a decision. The default joint request sends shared background once and each candidate's method, solver, configuration, scope, signal selections and applicable calibration. Identical same-signal facts use request-local references. All candidates retain the existing benefit and cost-window definitions. See [joint protocol and independent ablation](strategy_outcome.md).

| Material | Where to read it | What it contributes |
|---|---|---|
| Problem | `joint` in storage, `joint_problem` in the request | Original task text, mathematical attributes, structural profile and their sources |
| Solving conditions | `solving_context` and `execution_constraints` | Current progress, declared limits and usage, available tools and solver interface. A legacy stored `phase` is readable for audit but no longer a prediction condition |
| Retrieved evidence | `retrieval` in storage, `retrieval_evidence` in the request | Relevant executions, structural recommendations and rule versions offered for the agent's applicability assessment |
| Capability evidence | `capability` in storage, `harness_capability` in the request | Evidence about memory, prediction, planning, retrieval and tools. Each source reports `no_evidence`, `indirect_evidence` or `direct_evidence`. `capability_version` identifies the configuration and memory content |
| Published feedback | `strategy_outcome_calibration`, `prediction_execution_pairs`, `prediction_reminders` and `hplus_feedback` in the request | Prior observations, selected cases and completed induction reviews |

Start with the [shared task input](modeling.md#start-from-the-shared-original-input). Mathematical attributes use `--math`, the declared model, structured `spec` and CIR in that order. `joint.math` records attribute origins and `joint.unknowns` lists unresolved attributes. The effective CIR drives profiling and retrieval. The saved context retains its relations, while the provider gets the task text, derived attributes and profile with the CIR marked as omitted.

Structural recommendations report deterministic machine compatibility with measured profile conditions. Semantic retrieval reports textual similarity, including cross-cell cases. Neither channel establishes adoption or full applicability. Read the rule's `when`/`do`/`expect`, `machine_applicability`, `semantic_applicability` and `adoption_state`, then judge its premises against the original task. An empty predicate set is no machine-checkable condition, never universal applicability; a different family label alone is not a structural contradiction. Adoption uses `used_entries`, separately from retrieval. Read `degraded.reason` for an unavailable channel and an empty hit list for a successful search with no match. See [recall](commands.md#3-understand-and-retrieve).

Use `orx context --task task.json --episode E` to inspect a separately assembled input. `--no-persist` previews it. `orx context --context-id CTX` reads a saved working input during its reuse lifetime. In Python, pass it as `context=ctx` to `ORHarness.predict_strategy_outcome` with the same task, episode and effective CIR. `task_digest` identifies the original input. `effective_input_digest` covers the task with the resolved CIR and is checked for reuse. See [context reuse and expiry](#context-reuse-and-expiry).

## 2. Published prediction feedback

A new decision uses only published observations and settled reviews available at its cutoff. Its saved input freezes that evidence; a missing legacy fact is not filled from today's bank. Selected histories keep observation-rule versions, scope, coverage and Unknown reasons. Local cases are references for judgement; global errors or event rates are background, not candidate-specific corrections or guarantees.

| Request block | What the model can use |
|---|---|
| `strategy_outcome_calibration.conditional_g` | Attributable passes, failures and unknowns on comparable tasks. Match the observation rule, metric, scope and known structure and execution settings |
| `cost_evidence` | LOCAL similar executions with comparable candidate-window cost (four dimensions, missing dimensions named) plus the GLOBAL four-dimensional pre-decision distribution and prediction-vs-actual error |
| `implementation_r_evidence` | LOCAL technical cases selected by embedding similarity and reranked to prioritize technically comparable known implementation labels, with solver interface, bounded performed/planned `work` steps, versioned selected-window implementation facts and first-formal-Execute timeout/environment facts. Final-delivery selection counts refresh after trimming; GLOBAL event rates and this model's per-event Brier performance stay separate |
| `prediction_execution_pairs` | Prior predictions paired with performed methods, checks, measured results, failures and comparability notes |
| `history_retrieval` | The frozen retrieval record: embedding backend, per-view similarity floors, the query views, admission/pool counts and degradation (when local history is unavailable) |
| `prediction_reminders` | Applicable risk and interval observations. Global G and C residuals remain available in calibration diagnostics |
| `hplus_feedback` | Relevant settled receipts with the original learning hypothesis, actual facts, supported conclusion and exact rule versions |


Read `trace.model_info.input_selection.history_selection` for delivered retrieval status, backend/thresholds, counts, G/R selection and C coverage. Read `trace.model_info.request_size` and `request_omissions` when evidence is missing or a request is refused. A `failure.kind=request_over_budget` means no provider call was sent; the protected task and candidate were not silently shortened. Report an unresolved configuration/budget refusal to the host. Do not rebuild history or change experiment settings to obtain a forecast.

## 3. Prediction fields and observation scopes

| Field | Meaning |
|---|---|
| `candidate` | The proposed strategy, method, solver, config and scope |
| `benefit` (G) | Expected benefit under the decision's metric, unit and baseline |
| `cost` (C) | Raw resource estimates in `expected`. `expected_measured` marks supplied dimensions |
| `risk` (R) | Predicted event probabilities. U uses the MAXIMUM of the events all ranked candidates supplied validly: `implementation_failure`, `timeout`, `environment_failure` |
| `capability_gain` (H+) | `decision` (`0` or `1`), a concrete learning hypothesis, basis, applicability and checkable conditions. It is not a difficulty or success rating |
| `uncertainty` | Reported uncertainty about the forecast, with any interval kind and coverage supplied by the contract |
| `trace` | Input and protocol identity, evidence basis, unsupported fields and measured forecast-call cost |

### G and acceptance

Default G is `effective_completion/task_check_passed_given_faithful_execution`, unit `probability`, under `wm-g-faithful/2`: the current Agent/Harness faithfully executes the candidate, completes the original task and sufficiently verifies it. It is a finite number in [0,1], with a required `baseline` object (`kind` required, including `unknown`; `baseline.value` optional) and evidence-grounded notes. In `json_schema` mode, the formal schema enforces non-null `benefit`, finite `[0,1]` `benefit.value`, and `benefit.baseline` with valid `kind`. Pure code/API errors and Harness interruptions belong to technical R; wrong models, unsafe reductions or missing quality guarantees affect G.

G=1 needs faithful execution, an evaluable result and sufficient credible original-task verification. Observed Agent verification insufficiency, circular evidence, confirmed wrong answers or unresolved trusted-reference conflicts can yield G=0 even with unknown failure cause. Missing opportunity, fidelity/binding, key external facts or a defective standard can leave Unknown. The checker's verdict remains separate. See the complete [G attribution contract](episode_closeout.md#g-attribution-evidence), including evidence responsibility and valid fields.

Other benefit kinds include `solution_quality`, `valid_progress` and `correct_infeasibility_diagnosis`. Compare only matching metrics, units and scopes. `interval_kind` distinguishes an individual outcome from a mean; historical observations retain their own rules.

### C and R

C's four targets are `remaining_latency_s`, `output_tokens`, `tool_calls` and `retries`. All cover planning completion → confirmed candidate completion, next planning start or task termination (`wm-c-predict/6`, `wm-c-window/3`). Include current-candidate work, checks and repairs, and independent in-window WM usage; exclude planning and subsequent independent candidates. Forecast-call spend is separately measured in `trace.call_cost`. Missing output/window evidence remains Unknown. Raw `llm_tokens` still means input plus output for usage/budgets; sandbox `latency_s` and inner `solver_runtime_s` are diagnostic observations, not active C targets.

C's `retries` counts started additional corrective rounds, excluding initial implementation. A newly proposed candidate after a failure begins its own first implementation. Continuous failure → repair → resubmission is one round with a real association. It needs complete host coverage (`wm-retry-corrective-rounds/1`); partial facts stay lower bounds/Unknown. Formal 0/1 execution increments and retry permission are separate. See [C observations](episode_closeout.md#c-observations) and [budgets](strategy_outcome.md#4-budgets-stops-and-archiving-an-interrupted-run).

Current implementation R observes a substantive evidenced defect during selected-candidate implementation/execution/necessary technical verification, even if repaired. Zero requires real implementation and complete coverage; final execute success alone cannot establish it. Its window starts at decision completion and ends at evidenced technical completion, next planning start or task termination. Timeout and `environment_failure` target the first real formal Execute; subsequent events remain independent execution facts. R in U is the maximum valid common event probability, never a sum or joint failure probability (`wm-r-max-event/2`). Missing/invalid/duplicate probabilities remain Unknown. Original formal labels retain their versions; see [R observations](episode_closeout.md#technical-r-observations).

Core R probability policy: `implementation_failure` and `environment_failure` require finite `[0,1]` probabilities whenever their prediction preconditions hold (sparse history alone does not justify omitting them). `timeout` requires a real host-supplied `execution_constraints.host_wall_clock` (from `--wall-clock`, `OR_HOST_WALL_CLOCK`, `OR_HOST_WALL_CLOCK_FILE`, or `execution_context.wall_clock` with anchored timestamps/deadlines — never an unanchored static config duration or `executor.timeout_seconds`); when `host_wall_clock` is absent, omit `timeout` probability and record the material gap in `unsupported_fields["risk.timeout"]` without filling `0`.

A candidate describes its whole formal method, including relaxation, reduction and final optimization when combined. `execution_constraints` reports installed interface hints, unknown runtime/license usability and isolation/limits. `joint_problem.task_payload.input_resources` freezes the authorized manifest and hashes, not file contents. Changed task/input/CIR requires a fresh prediction. Use the [technical receipt](commands.md#submission-and-runtime-diagnostics) to distinguish rejection, environment failure, implementation error and timeout; a pre-runtime rejection is not evidence that an algorithm ran without timeout.

### H+ and induction

H+ is the frozen review switch, separate from G/C/R and U. Read `capability_gain` and `trace.model_info.hplus`; carry the selected verification conditions into the solve. A bound executed positive schedules a review at closeout, not a promise to write a rule. Assess the original hypothesis and actual evidence against the same published-knowledge baseline, then submit the supported result. See [required review](induction.md#take-a-required-review) for the full handoff.

## 4. Inspect a prediction and its input

```bash
orx inspect --bank predictions --prediction P
orx context --context-id CTX --audit
```

Read `result.prediction.prediction` for the saved forecast. Its `trace.model_info.prediction_context_id` gives CTX. The context audit gives the stored input manifest and version references. Read `trace.model_info.request_omissions` on the same forecast to see omissions from the request. For example, a settled H+ receipt can appear in the frozen context and be trimmed before the provider call. The audit remains readable after the working input is released, subject to the [saved-input lifetime](#context-reuse-and-expiry).

| Prediction status | Meaning |
|---|---|
| `draft` | Contract in preparation |
| `contract_only` | Assembled contract |
| `valid` | Produced and validated forecast |
| `unsupported` | Input outside the supported prediction path |
| `invalid` | Attempted forecast with failure or invalid fields |

Use `prediction_made` to confirm that a forecast exists. Read `trace.unsupported_fields` for unavailable values. `provider_configured` and `service_available` describe the setup. `orx contract` constructs or reads the contract. Use the [command reference](commands.md#stored-forecasts-and-their-conventions) for provider failures, and retain the kind, scope and rule version of old payloads.


## Recall and embedding configuration

Use [recall command fields](commands.md#3-understand-and-retrieve) for online `strategic_knowledge`, `execution_evidence` and `conditional_statistics`. Rules deduplicate across retrieval channels. Online count limits and serialization are separate from this reference's WM/internal history materials and budgets. `--memory-mode` controls the structural channel; vector retrieval remains independent. Explicit `--include-unverified` preserves optional candidate discovery with true publication states. Machine support is not semantic applicability; read when/do/expect before adoption. Empty or unmeasured predicates cannot establish a structural match.

Use performed `method.actual` before planned intent, read the task check and failure, and cite `--adapted-from` when adapting a real case. Online recall delivers retained task text and complete effective method steps directly. Sparse history permits independent modelling. `retrieval.state=degraded`, its reason and `recall_budget.omitted_without_machine_support` explain an unavailable channel. Internal legacy recall retains `degraded.reason`; do not confuse its contract with the online CLI output.

### Embedding configuration

The installation supplies the backend and index. Ordinary solving reuses that setup. If online retrieval degrades, read `retrieval.reason` and check that this task has its original text. An unavailable semantic channel is uncertainty, not proof of absent knowledge; it does not require whole-bank browsing. Give maintenance the actual diagnostic. Online recall adds neither a minimum similarity threshold nor a character cap; WM thresholds and material budgets retain their existing configuration.

### Context inspection options

Build and save a frozen prediction input for inspection or explicit reuse. `plan-next` builds its own shared context. Use `--no-persist` for a preview and `orx context --context-id CTX_ID` to read a saved context.

`--cir` sets the effective CIR and `--math` supplies known attributes, such as `'{"linearity":"linear","objective_kind":"min"}'`. Read `context_id`, `joint.math`, `joint.unknowns`, `missing` and `degraded[]`. For Python reuse pass the context and the same effective task, episode and CIR to `ORHarness.predict_strategy_outcome`. See [prediction inputs and identity](world_model_contract.md#1-prediction-inputs).

## Stored forecasts and their conventions

```bash
orx inspect --bank predictions --prediction P
```

Read the stored forecast in `result.prediction.prediction` and its kind in `result.prediction.kind`. Use [contract fields](#3-prediction-fields-and-observation-scopes) when declaring a benefit metric or inspecting a forecast.

If the plan has no eligible U, read its reason and the saved prediction's `failure.kind` and notes. Fix the input or provider settings and run `plan-next` again.

| `failure.kind` | Action |
|---|---|
| `truncated` | Raise `--wm-max-tokens` or `OR_WM_MAX_TOKENS`. Check the shared output budget when `OR_WM_ENABLE_THINKING` is enabled |
| `wrong_top_level` | Check the provider response for a JSON object |
| `empty_response`, `unparsable` | Inspect the response and output format |
| `timeout`, `network_error` | Check the endpoint, `--wm-timeout` / `OR_WM_TIMEOUT` and the planning time budget |
| `unusable_payload` | Fix or review the fields named in the validation notes |

## Contract CLI

Build a strategy-outcome contract with `--task`, `--spec` and optional estimates. Use `--payload` to read a saved contract.

```bash
orx contract --kind strategy_outcome --task t.json \
  --spec '{"action_type":"execute_strategy","strategy_id":"S01","scope":"attempt"}' \
  --benefit '{"kind":"solution_quality","metric":"normalized_objective_gap","unit":"1-gap","value":0.8,"baseline":{"kind":"conditional_stats","value":0.7}}' \
  --cost '{"expected":{"output_tokens":1200},"expected_measured":["output_tokens"]}' \
  --risk '{"events":[{"event":"implementation_failure","probability":0.2}]}'
orx contract --payload prediction.json
```

Read `status` and `prediction_made` to see whether the payload contains a prediction. A constructed contract reports `contract_only`. See [field definitions and stored payloads](world_model_contract.md).


## Context reuse and expiry

A working input can be reused only for the same original task version, episode and effective CIR during its retained lifetime. `orx context --context-id CTX --audit` reads the saved manifest and references; an audit is not a reconstructed executable input. Historical forecasts and their rule versions remain readable with `inspect --bank predictions`.

If a working input is released or raises `ContextExpired` / `history_released`, retain the saved forecast and reported gap. Never rebuild that old input from the latest bank, rules, checks or publication. For a new decision, use the current original task to run `plan-next` and obtain a fresh P. Do not present the new evidence as what an earlier forecast knew.

`execution_constraints.candidate_execution_policy` freezes the selected-candidate and formal-Execute limits for both prediction and authorization. `solving_context.candidate_progress` reports consumed/remaining slots alongside current task facts. Local technical repairs retain the selected method; substantive solver/interface, method, material config or problem-scope changes require a new decision. C anticipates direct completion, bounded repair or abandonment. Attempt Changes remain published adjacent-candidate contrasts, not live repair logs: the best relevant complete group has soft budget protection, while the hard input cap wins. `request_size.attempt_changes` records selected/delivered groups, characters, removals and any final-group removal reason.
