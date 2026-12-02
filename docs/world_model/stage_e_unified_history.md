# Stage E/1 — unified historical retrieval, local cases and global statistics

## What changed

G/C/R previously selected their evidence from three different
condition-grouping systems: G scanned paired feedback for keyword overlap, C
grouped cost windows by `phase`/family/solver/structure, R grouped technical
attempts by solver interface + structure. Sparse histories fragmented into
singleton groups, so decisions with real comparable executions often got no
numerical reference.

Stage E/1 adds ONE retrieval base (`src/or_harness/world_model/history_retrieval.py`):

```
problem text ─┐
candidate method ─┤→ embedding query per view → existing execution index
conditions ───────┘        ↓
                     merge by execution (per-view scores)
                        ↓  per-view cosine floor
                     task-diversified pool (≤30, one row per task, then a
                     valuable repair attempt)
                        ↓
        attach record facts + closed-evaluation facts
                        ↓
        G / C / R light rerank (≤10 local cases each)
                        ↓
        GLOBAL G/C/R statistics (pre-decision closed window)
                        ↓
   frozen into PredictionContext.history_retrieval → provider blocks
```

No second vector store, no re-embedding of history, no new persistence.

## Configuration (actual values)

| Key | Default | Env override |
|---|---|---|
| max local cases per signal | 10 | `OR_HARNESS_HISTORY_MAX_CASES` |
| pool size | 30 | `OR_HARNESS_HISTORY_POOL` |
| same-task attempts | 2 | `OR_HARNESS_HISTORY_TASK_ATTEMPTS` |
| problem-view floor | 0.62 (local-hashing) | `OR_HARNESS_HISTORY_THRESHOLD` |
| candidate-method-view floor | 0.60 (local-hashing) | `OR_HARNESS_HISTORY_METHOD_THRESHOLD` |
| conditions-view floor | 0.30 (local-hashing) | `OR_HARNESS_HISTORY_CONDITIONS_THRESHOLD` |
| method-relevance floor (`similar_method`) | 0.62 | `OR_HARNESS_HISTORY_METHOD_RELEVANCE_THRESHOLD` |
| G/C/R evidence ceiling | 24000 chars | `OR_HARNESS_GCR_EVIDENCE_CHARS` |

A row is admitted when **any** query view reaches **its own** floor.
`similarity.overall` is the largest `score/floor` ratio: a relative ranking
value, not a cross-view comparable cosine.

### Why per-view floors

A task-text query is a subset of the execution document (which also contains
the family/outcome and the method), so its cosine is systematically lower than
a document-to-document comparison. One global threshold would either miss
same-task executions or admit unrelated ones through the loosest view.

The local-hashing values were measured on the repository review-bank history
(12 executions / 8 tasks; see `docs/world_model/history_threshold_calibration.md`
for the full tables):

| view | related range | unrelated range | chosen floor |
|---|---|---|---|
| problem (task-text query vs doc) | same task 0.843–0.944 (long text); short task texts fall to ~0.5–0.7 | different family 0.403–0.804 | 0.62 |
| candidate method | self 0.58–0.71, same-task other 0.65–0.68 | other task 0.24–0.70 (no clean separation) | 0.60 (weak) |
| conditions | same task 0.15–0.33 | different family 0.06–0.22 | 0.30 |

The sample is small and the backend is LEXICAL. The values are cautious
starting points, not universal constants; any other embedding backend must
re-derive them. A remote/OpenAI-compatible backend has NO verified calibration
in this repository: its provisional floors are reported with
`threshold_verified: false`.

## Signal rerank

- **G**: requires an embedding similarity (pool admission) and labels the case
  `same_task` / `similar_method` / `similar_conditions` / `task_similar`.
  `similar_method` needs the CANDIDATE-METHOD view to reach its own floor; a
  generic word overlap is never reported as a method match. Cases without a
  recorded label are kept with `g.observed: null` and a reason (an execution
  error is not a G modelling failure). `recorded_cause` only from recorded
  attribution.
- **C**: the ONLY hard constraint is the measurement scope
  (`remaining_to_task_end`, complete window). No phase. `strict` = same known
  family and no known structure/solver/config difference. A KNOWN difference
  (e.g. a HiGHS candidate looking at a CBC history) or an unknown condition
  keeps the case as `broader_reference` with `differences`/
  `unknown_conditions` and a lower `relevance_weight` — it is NOT discarded.
  Four dimensions only; missing dimensions are named, never zero-filled.
  Reusable artifacts are optional context, not a phase. A remaining-task cost
  window is one reference (`covers_execution_ids`), never one case per
  execution in the window.
- **R**: reranked by same solver interface, then candidate-method similarity,
  then general similarity. Each case carries the three events' labels on one
  bound attempt; `evidence_status` distinguishes `closed_pair` (calibration
  material) from `execution_only` (visible execution fact, never a calibration
  sample). A closed pair's G and R labels are attributed ONLY to the bound
  execution (`bound_execution_id`), never to every execution in the same
  remaining-task window; the C window is carried by ONE
  `cost_carrier_execution_id` and lists `covers_execution_ids`.

## Global statistics

Computed from the pre-decision closed calibration window only (same model
identity, no future observation):

- **G** (`wm-g-global/1`): observed/predicted/scored counts, distinct
  tasks/episodes, observed/predicted mean, MAE, signed bias direction, Brier,
  AUC when both classes exist, reliability bins when n ≥ 8, unknown counts with
  reasons. ALL prediction-calibration values (means, MAE, bias, Brier, AUC,
  bins) use the SAME scored `(prediction, observation)` pairs; an observed
  label without a prediction is counted separately and never paired by array
  position. `signed_error = predicted - observed`, so a POSITIVE signed mean
  means `over_predicted` (the model predicted higher).
- **C** (`wm-c-global/1`): per active dimension n, p50, p90, predicted-vs-actual
  sample count, median absolute/relative error, mean log ratio and error
  direction, Spearman rank correlation, incomplete observation count and
  reasons. Retry observations under the legacy rule are not re-read as the new
  target.
- **R** (`wm-r-global/1`): per event occurred/not_occurred/unknown,
  known-label rate, reported/scorable probabilities, mean Brier and
  discrimination (mean probability on positives minus negatives when both
  classes exist). `technical_r_statistics` now also publishes
  `mean_probability_observed` / `mean_probability_not_observed` /
  `discrimination` per event.

The globals are BACKGROUND: they are never a candidate-specific prior, never a
correction multiplier, and never a joint/max probability for R.

## Budget and delivery

- Each signal keeps at most 10 local cases in the stored selection; the
  provider blocks are compact.
- Per-block trimming caps the case tail, refreshes the coverage counts
  (`reference_coverage` for C, `selection` for G/R) and records every omission
  under `budget_trim`; global scalars survive the trim.
- `history_retrieval` in the provider view records the backend, the actual
  per-view floors, the query names, admission/pool counts and degradation.
  The long threshold rationale and the full pool stay in the stored context.
- When the embedding backend is missing/unusable, `status: degraded` and the
  reason are explicit. The global statistics are still provided; the retired
  keyword/condition matching is NOT substituted.

## Known limits

- Threshold calibration is small-sample and lexical only; a real embedding
  backend needs the same labeled-pair experiment. No production value is
  claimed here.
- Cross-family analogy detection is as good as the embedding backend. With
  local-hashing, reworded analogies fall below the floor and are honestly not
  retrieved.
- The pool is stored in the frozen context (bounded, but larger than the old
  summary). It is not a new database.
- A dimension that is never completely observed stays incomplete forever; no
  estimate is substituted.

## Attribution and validity notes

- The task-vector fast path re-applies the full-document recall validity rules:
  the record must still exist, still have `source=executed`, must not postdate
  the frozen moment, and its CURRENT retrieval document digest must match the
  indexed one. Dropped rows are counted by reason in `accounting`
  (`excluded_invalid_source`, `excluded_stale_index`, `excluded_missing_record`,
  `excluded_unreadable_task_text`, `excluded_after_cutoff`).
- A closed pair's G/R labels belong to its bound execution only; a
  remaining-task cost window is ONE reference carried by one execution.

## Index requirement

The problem view prefers the execution item's `task_vector` (an auxiliary
task-text-only embedding written by `IndexSynchronizer`). An index built before
that field existed still works through the full-document fallback, and the fact
is recorded as `accounting.problem_view_channel: legacy_full_document`; the
same-task score is then diluted by the method/outcome suffix. Run
`orx rebuild-index --layer execution` after upgrading to enable the task-text
channel. The auxiliary vector is part of the EXISTING index file — no second
vector database is created.


## Published feedback projections and delivery diagnostics

## 2. Published prediction feedback

A new decision can draw on published calibration and completed reviews available before its cutoff. It freezes the selected evidence with the context. Per-candidate request selection further matches that evidence to the candidate's metric, scope and execution conditions.

Historical G/C/R facts join recalled executions through the publication's
internal, window-wide `observation_facts` projection, independently of the
detailed paired-feedback display budget. Only the selected cases and scalar
global diagnostics enter the request. This calibration source updates separately
from the two memory banks, including when those banks remain frozen; legacy
publications and frozen inputs are read as saved, without filling missing facts.

Detailed paired-feedback bodies are deterministically compacted and published
for the full eligible calibration window, then selected by the existing relevance
rules. Publication has no character ceiling; only the selected subset is frozen
in a new prediction context and shared by its candidates. The existing selection
ceiling (default 12), provider history budget (default 30k characters) and final request budget bound
delivery. The full publication and selection directory never enter the request.
`OR_HARNESS_PAIRED_FEEDBACK_CHARS` is retired with a visible warning; new
publications report `budget_chars=null`. Old publications and contexts retain
their saved content without read-time rebuilding or migration.
Versioned bodies keep all recorded method steps, differences, failure
assessments and comparison conditions; exact duplicates may use local links and
audit details use the pair's Evaluation reference. Provider projection recognises
this representation to avoid repeated compaction loss. Original predictions,
evaluations and the independent `observation_facts` source remain unchanged;
this step makes no semantic or learning judgement and calls no model.

In each strategic-knowledge hit, `rule_body` is the readable when/do/expect
carrier. Equal paragraphs in `knowledge.rule.body` use `body_content_ref`, and
an equal `semantic_applicability.when` uses `when_ref`, both pointing inside the
same hit's `content.rule_body`. Equality uses the existing paragraph whitespace
normalisation, without semantic matching. Different content, original `body_ref`,
predicates, verification, evidence and applicability remain. Whole-hit trimming
keeps these local references and their targets together; stored rules are unchanged.

| Request block | What the model can use |
|---|---|
| `strategy_outcome_calibration.conditional_g` | Attributable passes, failures and unknowns on comparable tasks. Match the observation rule, metric, scope and known structure and execution settings |
| `cost_evidence` | LOCAL similar executions with comparable candidate-window cost (four dimensions, missing dimensions named) plus the GLOBAL four-dimensional pre-decision distribution and prediction-vs-actual error |
| `implementation_r_evidence` | LOCAL technical cases selected by embedding similarity and reranked to prioritize technically comparable known implementation labels, with solver interface, bounded performed/planned `work` steps, versioned selected-window implementation facts and bound-formal-attempt timeout/environment facts. Final-delivery selection counts refresh after trimming; GLOBAL event rates and this model's per-event Brier performance stay separate |
| `prediction_execution_pairs` | Prior predictions paired with performed methods, checks, measured results, failures and comparability notes |
| `history_retrieval` | The frozen retrieval record: embedding backend, per-view similarity floors, the query views, admission/pool counts and degradation (when local history is unavailable) |
| `prediction_reminders` | Applicable risk and interval observations. Global G and C residuals remain available in calibration diagnostics |
| `hplus_feedback` | Relevant settled receipts with the original learning hypothesis, actual facts, supported conclusion and exact rule versions |

`--execution-context` or `OR_EXECUTION_CONTEXT` can declare the solver interface on the first decision, for example `{"solver_interface":"highs"}`. A stored legacy `phase` field is still readable for audit but C no longer classifies, groups or predicts with a modelling phase; a missing phase is no longer a gap. Execution-agent consistency is managed by the caller. The prediction provider's identity continues to track forecast calibration.

Request selection preserves missing support as unknown and marks background or partial evidence.

The authoritative history-retrieval configuration is frozen at
`PredictionContext.history_retrieval.config` and retained with the original
active runtime input. Its actual provider projection is flat under the
request's `prediction_context.history_retrieval`. The saved prediction's
`trace.model_info.input_selection.history_selection.retrieval.config` copies
the fields **actually sent**: backend model id, local-case/pool limits, the
three admission thresholds, the separate method-relevance threshold,
verification flag and all four threshold sources. It is a compact projection,
not a second configuration computed from live environment variables;
`config_source` identifies its source. The full `threshold_basis`, backend
source and fallback diagnostics remain in the frozen configuration. After
runtime-input expiry the saved prediction still retains the sent projection.

The same audit retains retrieval status and admission/pool accounting. Its
G/R selection counts and C reference coverage copy the final request after
budget trimming. Use these together to distinguish unverified thresholds,
an unavailable index, admissions, and delivered/omitted cases. No case bodies
are duplicated in the configuration audit, and request budgets are unchanged.

The history block (`prediction_execution_pairs`) is delivered through a provider-only compact view derived on every read; the stored block and calibration database are unchanged. Each pair keeps its task conditions, the recorded plan/actual method difference, the original prediction, the real observation, the error, the recorded attribution, the G/C/R metric and observation-rule versions, eligibility/unknown/comparability facts, and a `detail_ref` that restores every reduced field. A crash keeps no observed G (never zero) and an unknown risk label stays unknown. Free-text and audit scaffolding are replaced by references before any case is dropped; cases are dropped only from the tail of the relevance order, and every dropped case is reported with its inspect reference.

Three independent provider-only character ceilings apply: history feedback (`OR_HARNESS_HISTORY_FEEDBACK_CHARS`, default 30000), shared G/C/R evidence (`OR_HARNESS_GCR_EVIDENCE_CHARS`, default 60000) and other non-core material (`OR_HARNESS_NONCORE_CHARS`, default 20000). Each G/C/R selector still returns at most 10 local cases. A fitting shared GCR pool stays unchanged. On overflow, remove one whole tail case from the largest block that still has cases, refresh coverage and remeasure before another removal. Retained records and protected global/interface statistics stay intact. Other pools retain their existing trimming. If protected summaries alone exceed the shared ceiling, report `over_budget` and retain them; the existing whole-request check determines sendability.

The complete authoritative R event definitions travel in the protected
`risk_convention.event_definitions` request field. The system prompt references
that field instead of repeating the definitions. Event meanings, labels and
probability/scoring contracts are unchanged.

The WHOLE request (system prompt + JSON body) is then measured against `OR_HARNESS_INPUT_BUDGET_TOKENS`; the provider's own `count_tokens` is used when exposed, otherwise a labelled conservative estimate counts CJK/JSON-dense text more heavily than `chars/4`. On overflow the history feedback is reduced first, then other non-core blocks, then G/C/R evidence; the current task, candidate, execution constraints and prediction contract are never truncated. If that protected core alone exceeds the bound the request is NOT sent: the prediction is recorded as invalid with `failure.kind=request_over_budget` and its size diagnostics. Inspect `request_size` (`tokens`, `token_basis`, `trimming`, `sendable`, `over_budget`) and `request_omissions` on the saved prediction. See [published feedback and calibration](../../references/episode_closeout.md#published-feedback) and [H+ learning labels](../../references/induction.md#read-publication-completion-and-learning-separately) for the observation rules.


## Closeout publication and calibration internals

### Published feedback

New prediction contexts carry the selected publication under `strategy_outcome_calibration`. Read `reminders` for risk and interval diagnostics and `groups` for global benefit and cost errors. See [provider feedback](../../references/world_model_contract.md#2-published-prediction-feedback) for request filtering.

The paired-feedback publication also stores an internal `observation_facts`
projection (`wm-observation-facts/1`) for all eligible evaluations in the same
closed-episode calibration window. Its facts retain their predicting model and
availability time. The shared history pool joins these facts by execution ID;
the detailed `pairs` list keeps its existing character budget and display
limits. The full projection is not sent to the predictor: G/C/R still rerank
only the existing shared pool and show at most ten cases each, under the normal
request and material budgets.

G/R labels stay with their established attribution. A candidate-window C observation has
one canonical carrier; recalling another execution from that window does not
move the cost onto it. Global G/C diagnostics use the eligible, model-filtered,
pre-cutoff facts across the calibration window, rather than the detailed pairs
selected for display. P2 leaves this P0 population and its eligibility unchanged.
Unknowns and cost lower bounds remain distinct from complete observations.

Detailed pairs use `material_version=wm-pair-material/1`. Deterministic field
extraction removes declared audit scaffolding and shares exactly repeated values within each pair. Method
steps, recorded differences/causes and cost-comparison conditions stay readable;
the Harness does not summarise them or decide their importance. One `detail_ref`
opens the original Evaluation; `#cost.observed_fact...` and similar references
name its fields, while paths such as `method_actual.steps` refer within the pair.
Unknown fields are retained. Selection metadata and same-task comparisons come
from the pre-compaction material, and mixed-model windows retain row identities;
only verified common model/rule values are shared at block level.

Publication retains every eligible pair in the existing calibration window,
in the original label/recency order. The published `selection_meta` directory
and same-task comparisons describe those bodies using their original facts.
For a new decision, model filtering and the existing relevance selection run
before the display ceiling (default 12), provider history budget (default 30k
characters), and whole-request budget. Only the selection is frozen in the
prediction context and shared by its candidates; the full publication, its
directory and `observation_facts` do not enter the LLM request.

`OR_HARNESS_PAIRED_FEEDBACK_CHARS` is retired. The former builder argument
`budget_chars` remains accepted with a visible `FutureWarning`, as does the old
environment setting; neither limits publication. Remove these settings rather
than moving their values to the unchanged provider budget. In new publications,
`budget_chars=null`, `used_chars` measures the pair bodies, `n_pairs_total` and
`n_pairs_included` count all eligible pairs, and `n_pairs_omitted=0`. Selections
retain original `n_pairs_publish_*` counts, report model `n_pairs_withheld` and
post-filter `n_pairs_available`, then selected `n_pairs_included`/`n_pairs_omitted`.
Provider views add `n_pairs_selected` and `n_pairs_provider_dropped`; their own
`n_pairs_included` counts delivered cases. Old budget-trimmed publications remain
readable as saved until a normal calibration publication replaces them.

`observation_facts` is generated before this representation step and is
unchanged. New pairs are recognised during provider projection, preserving
complete methods and recorded causes through repeated reads. Final display budgets
can omit whole cases; they do not mechanically clip these core fields. Legacy
pair/context reads retain their prior compatibility path without migration or
read-time database rebuilding. No extra model call is involved.

This is independent world-model calibration state, not Execution Evidence or
Strategic Knowledge. Closeout can update it while recorded memory and retrieval
indices remain frozen, using the actual execution/host facts retained for the
task. Older publications without the projection can supply only their saved
pairs until a later publication; reads do not rebuild history. Saved prediction
inputs keep their frozen facts, and historical reconstruction never fills them
from today's publication.

The paired history a request actually sends is a provider-only compact view (`provider_view_version: wm-pairs-provider/1`) derived from the stored block on read. It keeps each pair's conditions, recorded plan/actual difference, original prediction, real observation, error, recorded attribution and every G/C/R metric/rule/eligibility/unknown fact, and names a `detail_ref` for reduced or dropped detail. The stored block, `same_task_comparisons` selection and the calibration population are unchanged. History feedback has its own ceiling (`OR_HARNESS_HISTORY_FEEDBACK_CHARS`); it is reduced per row before any case is dropped, and dropped cases are listed under `dropped_pair_refs`. See [the stage-1 plan](r16_feedback_budget_plan.md) for the measured before/after sizes and the whole-request budget rules.

`conditional_g` groups sourced observations by metric, rule, scope, structure, model, observed solving conditions, and declared budget. Real execution facts can contribute pass/fail/unknown counts when G was omitted. Each execution unit uses the earliest attributable prediction. Its Brier score and probability bin require both a numeric G and a known label. The global calibration remains a diagnostic of past error, never a candidate correction coefficient.

`prediction_context.g_candidate_evidence` (`wm-g-history/1`) lists the LOCAL historical cases recalled through the shared embedding retrieval and reranked for G (up to 10). The `relevance` code states WHY a case was kept: `same_task`, `similar_method` (the candidate-method similarity reached its own floor), `similar_conditions` (same structural cell) or `task_similar` (general text similarity only). A generic word overlap is never reported as a method match: there are no shared-keyword fields. Each case carries the recorded method, the observed G label and error (`g.observed` null means UNKNOWN, never failure), and `recorded_cause` only when the close-out recorded an attribution; no failure reason is inferred from a failed check or execution status. `global_history` reports the pre-decision observed/sample/task/episode counts, MAE, Brier, AUC, bias direction and reliability bins for the faithful metric; it is a DIAGNOSTIC of this model's past global error and never a candidate-specific prior or G correction.

`same_task_comparisons` pairs different methods with the same frozen task, acceptance rule, observed solving conditions, scope, and version. Read actual solver and limits from `ExecutionRecord.solver` and `execution_features.execution_config.values/sources`, including recorded executor or action-stamped script receipts. Missing or conflicting settings keep observations as individual cases. The `check-task` report's `acceptance_rule.fingerprint` covers the full declared check, versions, thresholds, and reference provenance. Use it with `acceptance_id` when comparing cases. Two passes tie on binary acceptance, with a `verified_objective` retained when available.
