# OR-Harness

A composable strategy-learning layer for operations-research agents. The outer agent proposes methods, writes solver code, judges evidence and forms reusable rules. OR-Harness supplies structural profiling, memory retrieval, G/C/R/H+ prediction, U-scored decisions, sandboxed execution, task checking, versioned knowledge and factual feedback.

The research question is whether repeated, attributable executions can teach an OR agent which methods fit a problem structure while preserving task quality and reducing resource use. Scripted examples verify the workflow; they do not establish predictive discrimination or a measured cost advantage.

## Start here

Install from this checkout:

```bash
python3 -m pip install -e .
```

Python 3.9+ and the standard library support the core; solver packages are optional and availability is checked at runtime. Configure an OpenAI-compatible world-model endpoint/model (`--world-model URL::MODEL`, credential `OR_WM_API_KEY` when required). Formal execution needs a permitted U-scored selection, including for one candidate. Without a usable predictor, planning reports why it cannot select an executable prediction.

Formal execution requires Linux user/mount/network namespaces, `unshare` and
`libseccomp.so.2`; `orx doctor` checks isolation and fails closed when unavailable.
File-driven tasks declare `input_resources` in their task JSON and read them at
`inputs/<path>` inside the isolated workspace. See [file inputs and safety](references/commands.md#file-input-and-isolation).

Read [SKILL.md](SKILL.md) to complete one task in six steps:

| Step | Action | Main result |
|---|---|---|
| 1 | Prepare/reuse `task.json`; `profile` and `recall` | Structure, CIR health, applicable rules and real cases |
| 2 | `plan-next --task task.json --episode EP --candidates candidates.json` | `selected_prediction_id`, `selected_score`, per-candidate reasons |
| 3 | Execute, check the original task, and record each attempt | Execution result, check coverage, and measured resources |
| 4 | Commit the answer and run `close-episode --task T --episode EP --terminal ...` | Published calibration and `induction_schedule.pending_ids` |
| 5 | `induction-material --induction-id J`, then one review submission | Rule/publication choice and an actual review receipt |
| 6 | Adopt `ENTRY@VERSION`, check/record/close, then plan the next task | Versioned use, optional utility management and relevant feedback |

Use the same task file and memory home for a problem; put a shared CIR in `task.json.coupling`. A repair stays in the same episode and obtains a fresh scored prediction. A forecast's valid status is separate from its execution permission. Inspect saved forecasts with `orx inspect --bank predictions --prediction P`; execution uses the selected original prediction without another model call.

## What the signals and memory mean

G estimates original-task acceptance given faithful execution of the proposed method. C predicts raw remaining resource use; common comparable dimensions use independent cost scales. R estimates one attempt's technical implementation/execution failure. U uses G/C/R and records missing terms. Binary H+ is frozen in that same prediction, stays outside U and schedules one post-task review only for an actually executed positive candidate. Failed positive attempts still need review; unexecuted candidates stay unobserved.

The Execution Evidence Bank retains real methods, attempts, checks, artifacts and costs in a bounded episode window. The Strategic Knowledge Bank retains reusable `when / do / expect` rules with immutable versions and evidence references. A published rule is the author's supported use decision; task acceptance, review completion and learning observations are separate facts. Existing cases with reliable derivation or small executable checks can support scoped cold-start publication and a substantive learning positive. A third transfer task, boundary test and regression suite are not a uniform prerequisite. Later checks report their own coverage.

Retrieval discovers material; it does not choose the solving method. Read `recommendations_basis`, vector hits and `degraded` separately. In the current implementation `--memory-mode none` clears structural recommendations but still runs vector retrieval; it is not a no-memory isolation switch. Missing measurements and unknown applicability remain explicit.

Actual adoption uses `execute --used-entry-ids ENTRY@VERSION`. Optional utility actions are separate: `keep` preserves status, `demote` suspends the selected version, and `retire` moves the entry to the cold archive. A `refuting` effect without `lifecycle_action` can also demote the adopted version in this checkout. See the reference before submitting an effect attribution.

## Runnable workflows

These use isolated memory homes, scripted predictions and real Python integer solves:

```bash
PYTHONPATH=src python3 docs/validation/examples/unified_solving.py --mode single
PYTHONPATH=src python3 docs/validation/examples/unified_solving.py --mode multi
PYTHONPATH=src python3 docs/validation/run_review_eight_demo.py
```

The first two exercise normal CLI planning, execution, checking, recording, close-out and H+ settlement. The A/B example illustrates an endpoint mechanism, explicit scoped publication, a later adopted version and a counterexample. The complete new/revised, covered and insufficient review commands have one canonical home: [references/induction.md](references/induction.md#complete-review-submissions).

## Reference map

| Need | Reference |
|---|---|
| Commands, result fields, configuration and compatibility/recovery paths | [commands.md](references/commands.md) |
| Self-check layers, failure handling and worked examples | [self_check.md](references/self_check.md) |
| Minimal input, modeling representation and CIR | [modeling.md](references/modeling.md) |
| U permission, G/C/R, resource scales, missing terms and budgets | [strategy_outcome.md](references/strategy_outcome.md) |
| Acceptance scope, terminal states, calibration and H+ dispatch | [episode_closeout.md](references/episode_closeout.md) |
| H+ review dispatch, submissions, learning receipts, and rule management | [induction.md](references/induction.md) |
| Prediction inputs, output fields and request audit | [world_model_contract.md](references/world_model_contract.md) |
| Input lifetime, historical records and memory maintenance | [snapshot_lifecycle.md](docs/world_model/snapshot_lifecycle.md) |
| Design concepts | [concepts.md](docs/concepts.md) |

## Development and experiments

```bash
PYTHONPATH=src python3 docs/validation/examples/_check_docs.py
PYTHONPATH=src:tests/harness python3 -m unittest discover -s tests/harness -q
```

See [H+ experiment modes](docs/validation/hplus_binary.md) and [fixed-memory testing](docs/world_model/snapshot_lifecycle.md#fixed-memory-testing-with-per-question-copies) for the available experiment paths.

### WM budget deployment

`OR_HARNESS_INPUT_BUDGET_TOKENS` defaults to **105000 effective input tokens**,
including system/user messages, template accounting and the JSON Schema allowance.
Generation space is independent. A 12288-token output limit therefore requires
at least **117288 tokens** of effective server context capacity; thinking is
already inside that output limit. Joint candidates share one request/output
reservation, rather than multiplying it by the candidate count.

For vLLM, verify the resolved `max_model_len` from the running service's startup
configuration/logs (or `/v1/models` if that version exposes it), together with the
actual model revision, `max_position_embeddings` and `rope_scaling`.
[`--max-model-len` covers prompt plus output](https://docs.vllm.ai/en/latest/configuration/engine_args/).
A model alias does not establish the deployed capacity. Harness does not discover
that capacity automatically; `request_size.budget.total_context_tokens` reports
the required allowance, not the server's observed limit.

Example WM-side settings for that output allowance:

```bash
export OR_HARNESS_INPUT_BUDGET_TOKENS=105000
export OR_WM_MAX_TOKENS=12288
export OR_WM_TOKENIZER_PATH=/absolute/path/to/deployed-model-tokenizer
```

An explicit `--wm-max-tokens` overrides `OR_WM_MAX_TOKENS`; with neither set, the
Provider's output default remains 8192. Check the final CLI arguments from any
deployment wrapper. These settings do not configure the host solving Agent.

The optional tokenizer requires `transformers` in Harness's Python environment
and matching local tokenizer/revision/chat-template files, including any server
template customization. Loading is local-only. Without `OR_WM_TOKENIZER_PATH`
(or an explicitly supplied tokenizer), measurement remains a **labelled
conservative estimate**, not verified model tokens. Inspect `request_size`'s
`token_basis`, `is_estimate` and `server_usage_verified`; even local tokenization
reserves Schema space separately. Compare with `observed_prompt_tokens` only
after an actual call. Estimated counts alone cannot certify capacity compatibility.

The full request has one trimming authority. Exact template counting runs on
bounded batches of removals and again on the final body. Shared facts count once;
their bodies are released only when the last reference is removed. Legacy local
character settings remain diagnostic references, not local ceilings or fixed
G/C/R allocations. Paired Feedback still allows 12 selected rows. Calibration
defaults to 250 closed episodes (`OR_CALIBRATION_WINDOW` overrides it); durable
WM distributions keep eligible numeric facts beyond that recent window.
Use `orx conditional-history --backfill --dry-run` to preview history recovery,
then `--backfill` once on an isolated bank copy. See the
[Phase 1.1 initialization and validation report](docs/wm_observation_points_phase11_20261211.md).

`request_size.material_delivery` distinguishes selection, budget removal and
unsendable requests, including complete strategic-rule delivery. Set
`OR_HARNESS_WM_MATERIAL_DEBUG=1` for per-removal criteria and reference diagnostics;
these diagnostics are local and never enter WM input. The offline verifier
`scripts/verify_wm_material_delivery.py` accepts frozen contexts or pre-projection
requests and does not call model services. Supply `--server-context-tokens` with
the verified deployment capacity to check input plus output compatibility.

## License

MIT
