# 统一 U 补充：入口精简、旧计算退役与 H+ 去重

工作起点为上轮 `6d184b726ae9a6b37d31a5f19086d5dc93648247`。目录没有 `.git` 元数据，已尝试 `git status --short`、`git rev-parse --short HEAD` 和 `git diff`；改用初始文件快照、远程 ref 及文件 SHA 比对。本轮涉及文件在开始时与上轮提交一致，原有 12 份本地文档保持不动。用于定位旧实现的 `4e98fdf` 缓存已逐文件核验 SHA；没有回退上轮统一 U、固定 C 尺度或执行绑定的有效改动。

## 决策入口

- `cli.cmd_plan_next` 只读取候选 JSON 列表，交给公共 `plan_next`。移除了 CLI 参数对象和 harness 实例上的临时拒绝列表。
- `_candidate_specs` 一次规整原始输入，返回有效候选与逐条拒绝原因，按有效候选数应用原有限制。身份冲突、非法候选不占有效名额。候选数量、调用数、时间和真实预算仍沿用现有规则。
- 规划给预测函数传入标准 `CandidateRef`，复用已有类型入口，避免预测时再次规整；原规整说明仍保存在预测诊断中。实测 6 条原始输入（4 好、2 坏）：CLI/API 均规整 6 次、预测 3 个有效候选，并返回相同拒绝原因。
- 一组候选评分行同时用于 CLI/Python 返回、`plan_next_evaluation` 持久化和执行许可检查。预算超限与正常返回共用结果组装，获准 P 与选中分数来自该组评分，不新增审批表或第二套状态。
- 无用量预测的 `decision_action_id` 在上轮已提前保存，本轮复用并去掉重复赋值。回归确认 token 和延迟均未报告时，G/C/R 有效预测仍归属原决策、拥有有限 U、可执行且只调用一次模型；费用保持未知，不补零。实际采用继续由原事务记录，复用原 P。
- `cmd_profile` 从已经得到的 `profile` 生成派生报告。Python `derivation_report(task, cir=...)` 保持兼容；CLI 字段不变，规整与派生回归确认只计算一次画像。

正常流程继续是 `plan-next → execute --prediction P → check-task → record → close-episode`。既有无 U/落选/重复消费/任务或配置冲突的执行前拒绝及未执行事实边界保留。

## 已退役的计算与保留部分

源码、包导出和仓库内 Python 脚本审查没有找到下列旧规划辅助函数的真实调用；只有本次同步退役的专用测试。已移除：

- `predicted_cost_vector`
- `terminal_quality`
- `terminal_risk`
- `evaluate_path`
- `comparison_norms`
- `real_incumbent_available`
- `build_hypothetical_successor`
- `second_step_dependency_ok`
- `_is_unusable_incumbent`
- `_looks_like_solved_answer`

同时移除其专用常量和不再使用的导入，并更新 planner 总览及直接相关注释。

继续保留：

- `PlanLimits`、`PathStep`、`CandidatePath`、`PlanResult` 的历史序列化字段及读取；新增往返回归保留 horizon=2、两个步骤、假想快照 ID、旧 Q/C/R 分解与知识项明细。
- `prediction.py`、`service.py`、`context.py`、`knowledge.py`、`knowledge_track.py` 及 API 研究预测/真实结算仍使用的知识契约、需要、预条件和证据追踪。研究模式的这些能力没有改口径。
- `knowledge_value` / `precondition_realizability` 等研究回归继续保留；没有把本轮规划死代码清理扩展成研究能力清理。

本轮删除的 10 个辅助函数没有需要保留的真实源码/脚本调用。旧计划读取不执行已退役的路径评分，也不会据此授权正式执行。

## H+ 读取和存储

`feedback` 先按 job 中的 `signal.family` 执行原有类别过滤，再读取回执、判定支持证据。cutoff、匹配排序、预算和标签口径不变。现有相近案例回归验证：异类回执观测调用数为 0，同类案例仍得到原来的回执及学习标签。

`complete` 仍把事实保存到原 `hplus_receipt`。新 `hplus_result` 只保留必要结果和 `receipt_ref`；首次返回保留完整 `induction_receipt`。`completed_result` 在读取时展开引用，同时接受旧的内嵌正文格式。API `induce` 的普通完成重试及事务内完成分支均使用该读取入口。检查过所有 `result_ref` 读取点，没有遗留直接假设新结果内嵌回执的生产读取。

回归覆盖首次完成、重开后相同提交重试、旧内嵌格式读取、延迟索引修复、下一轮预测反馈，继续关联同一 job、求解动作、真实归纳动作、回执和规则版本。H+=1 必须完成审阅、H+=0 跳过新归纳及学习标签 1/0/未知均沿用原义。

还用服务器上轮真实 `6d184b7` 验收库重放了原 CLI 提交，而非重建旧库：

- job：`ij_687aaca0be5371420445828f`。
- `already_completed=true`，仍返回原回执 `hplus_receipt:dafc1d15a125c1e73ff2b38d86b484094a165e2664ee700da0e6890f6c631038`。
- 原 `result_ref`、旧内嵌结果正文均未变化；归纳动作数仍为 1。

没有为这次去重迁移或重写历史库。

## 测试精简

- `test_world_model_m6.py` 退役 5 条旧计算/后继专用测试；`test_world_model_m6_closeout.py` 退役 1 条旧评分测试。
- `test_r17_hplus_followup.py` 的 6 条测试全部为文案断言，文件退役；`test_r16_assertion_symmetry.py` 移除 5 条帮助/文案断言，保留断言语义、claim 与 assertion 分离和真实归纳形状检查。
- 两个 `test_suggestion_is_not_a_selection` 合并到既有正常规划—实际采用回归中，覆盖计划记录、一次预测、无用量时决策 ID、实际采用，以及持久评分与返回评分一致。
- 已有候选拒绝测试扩展为 CLI/API 混合候选限流一致性；已有 H+ 重试、反馈、画像回归分别补充新旧格式读取、先筛选后读取及单次画像计算。
- `test_r_technical.py` 的独立尺度、同口径、缺项和显式零回归在上轮已经处理，本轮核对并复用；不再改回候选相对归一化。
- 复用 `_check_docs.py`：链接检查改用统一文档列表，覆盖 `references/hplus.md`，并检查归纳状态命令及 `--induction-id`。命令、参数、链接和可运行示例的机械检查继续使用原机制。

总体从 1,908 项到 1,890 项，净减 18：删除/合并 19 条旧或重复测试，替换一条候选测试（数量不变），补一条历史计划读取测试。

## 实际验证

| 命令/范围 | 结果 |
|---|---|
| `PYTHONPATH=src:tests/harness python3 -m unittest discover -s tests/harness -q` | 1,890 项通过，209.331 秒 |
| 实际触及模块及既有 C/R、H+、索引修复定向回归 | 385 项通过，52.756 秒 |
| 最后一次候选规整补充回归 | 38 项通过，2.609 秒 |
| `PYTHONPATH=src python3 docs/validation/examples/_check_docs.py` | 通过，含 H+ 文档链接及归纳参数 |
| `python3 -m compileall -q src tests/harness references/examples` | 通过 |
| 上轮真实旧库的原 CLI 提交重放 | 同一完整回执，无新动作，无历史结果改写 |

定向命令：

```bash
PYTHONPATH=src:tests/harness python3 -m unittest -q \
  test_candidate_normalization test_world_model_m3 test_strategy_outcome \
  test_command_surface test_harness_feedback test_hplus_binary test_review_eight \
  test_world_model_m6 test_world_model_m6_closeout test_r16_assertion_symmetry test_r_technical
```

没有改动 `SKILL.md` 与 `references/{induction,hplus}.md` 的 `--relation` / `--review` 示例正文。上轮单列的 [归纳文档审核稿](unified_induction_copy.md) 保持原样，本轮没有新增待审核正文。大规模冻结评测协议未调整。

## 改动文件

- [docs/validation/examples/_check_docs.py](examples/_check_docs.py)
- [src/or_harness/api.py](../../src/or_harness/api.py)
- [src/or_harness/cli.py](../../src/or_harness/cli.py)
- [src/or_harness/world_model/hplus.py](../../src/or_harness/world_model/hplus.py)
- [src/or_harness/world_model/knowledge.py](../../src/or_harness/world_model/knowledge.py)
- [src/or_harness/world_model/planner.py](../../src/or_harness/world_model/planner.py)
- [tests/harness/test_candidate_normalization.py](../../tests/harness/test_candidate_normalization.py)
- [tests/harness/test_harness_feedback.py](../../tests/harness/test_harness_feedback.py)
- [tests/harness/test_hplus_binary.py](../../tests/harness/test_hplus_binary.py)
- [tests/harness/test_r16_assertion_symmetry.py](../../tests/harness/test_r16_assertion_symmetry.py)
- `tests/harness/test_r17_hplus_followup.py`（删除：仅文案断言）。
- [tests/harness/test_strategy_outcome.py](../../tests/harness/test_strategy_outcome.py)
- [tests/harness/test_world_model_m3.py](../../tests/harness/test_world_model_m3.py)
- [tests/harness/test_world_model_m6.py](../../tests/harness/test_world_model_m6.py)
- [tests/harness/test_world_model_m6_closeout.py](../../tests/harness/test_world_model_m6_closeout.py)
- `docs/validation/unified_u_simplification.md`（删除：仅文案断言）。


## Scoring arithmetic and normalization audits

### Scoring audit and synthetic arithmetic checks

Each `candidates[].score` and `selected_score` carries the following audit.
The CLI nests candidates under `result.plan`; the Python plan returns them
directly. `selected_prediction_id` and `execution_allowed` identify the chosen
candidate, while `execution_refusal_reason` explains the others.

| Field in a score | Meaning |
|---|---|
| `cost_reported.values` | Raw declared active C predictions; absent/invalid dimensions remain unknown |
| `scoring_basis.cost_dimensions` | Common valid dimensions actually charged |
| `scoring_basis.cost_normalized_values` | Per-dimension soft-saturation values, at full calculation precision; omitted dimensions have no value |
| `scoring_basis.cost_scales`, `cost_scale_sources` | Soft reference scales and their explicit, historical or cold-start provenance |
| `scoring_basis.cost_weights` | Positive weights renormalized over the charged dimensions |
| `scoring_basis.omitted_cost_dimensions`, `incomparable` | Reasons that reported dimensions or whole terms could not be used |
| `scoring_basis.cost_weight_diagnostic`, `notes` | Nonblocking migration warning when legacy weight keys are present; configured dimensions are distinct from charged dimensions |
| `cost_normalized` | Aggregated C, rounded to six decimals; null when unavailable |
| `benefit_value`, `risk_effective`, `scoring_basis.utility_weights`, `utility` | G, R, alpha/beta/gamma and final U |

Recompute C from the full-precision normalized values and weights. Recompute U
from that **unrounded** C and the reported G/R and external coefficients,
omitting unavailable terms; round C and U separately to six decimals at the
end. No new persistent log or database schema is needed.

For each decision in the experiment report, retain `selected_prediction_id`,
the actual `plan.limits.cost_weights` and each candidate's existing score
audit. Record the effective `cost_dimensions`, `omitted_cost_dimensions`,
`cost_weights`, `cost_scale_sources` and whether `terms` contains C. A retained
scale with `source=pre_decision_measured_history` uses the supported frozen P50
and floor; `source=explicit_plan_limits` uses an explicit scale;
`source=cold_start_default` uses the defaults above. Inspect sources per
dimension, since one decision can mix them.

Empty or insufficient history now permits C through cold-start scales, provided
the candidates supplied common valid predictions and positive weights. This
does not impute missing predictions or observations. With no common usable
dimensions, `cost_dimensions=[]`, `cost_normalized=null` and C remains absent
from `terms`. Direct scorer calls without a context require supplied scales;
`plan_next` obtains them through `decision_cost_scales` before final scoring.

The following are **synthetic fixtures only**, from
`tests/harness/test_c_aggregation_weights.py`. Fixed scales in the dimension
order above are `(99, 9999, 15, 3)`; G=0.8, R=0.2 and alpha=beta=gamma=1.
These deliberately constructed resource combinations test arithmetic, not
whether any real solving workflow has these costs.

| Synthetic candidate | Raw four-dimensional costs | Normalized costs | Previous C | Current C | Previous U | Current U |
|---|---|---|---:|---:|---:|---:|
| A | `(99, 9999, 15, 0)` | `(0.5, 0.5, 0.5, 0)` | 0.196970 | 0.416667 | 0.403030 | 0.183333 |
| B | `(0, 0, 0, 3)` | `(0, 0, 0, 0.5)` | 0.303030 | 0.083333 | 0.296970 | 0.516667 |

The previous preference selects A; the current preference selects B. Neither
dominates the other in all dimensions. With beta=0 both have U=0.6 under
either preference, and the existing stable tie rule applies. Missing retries
on one candidate removes retries for both and gives the current remaining
weights `(0.4, 0.4, 0.2)`; no scale is derived from these predictions.
Tests also cover per-dimension monotonicity, dominance,
explicit empty/partial/zero overrides, single/multiple candidate agreement,
audit recomputation and unchanged legacy reads.

Real data must still validate resource preferences, sensitivity of selection
to weights/scales and overlap among retries, time, tokens and tool calls. The
synthetic checks establish no success-rate or measured resource advantage;
the separate experiment environment performs the real-data and eight-task
acceptance work.

`result.selected_prediction_id` and `result.selected_score` are nullable.
`result.plan.candidates[]` includes each original P, score, frozen candidate
reference, `execution_allowed` and refusal reason. The completed selection action
stores the same audit. `execute` checks ownership, task content, candidate,
method, solver, config, finite U, selection and unused consumption. Bare strategy
arguments, independent predictions, manual `choose-next --chosen`, or later
`bind-strategy` cannot grant permission. `choose-next --rejected` remains useful
for recording a declined plan; compatibility acceptance may reference only the
winner and is reused at actual adoption.

Runnable CLI checks with an explicit local substitute provider:

```bash
PYTHONPATH=src python3 docs/validation/examples/unified_solving.py --mode single
PYTHONPATH=src python3 docs/validation/examples/unified_solving.py --mode multi
```

These verify one-call-per-candidate wiring, U, actual adoption and H+ receipts.
Predictor discrimination still requires comparable attributable real executions.


## Cost resource preference configuration details

### C resource weights and explicit overrides

The active default is `DEFAULT_PREDICTED_COST_WEIGHTS` in `core/schema.py`.
These are **provisional engineering resource preferences**, not weights fitted
to execution data and not an experimentally optimal configuration. Remaining
time and generated tokens receive the largest shares; tool calls retain an
independent charge, and retries retain a smaller share because their resource
use can also appear in the other dimensions.

| Dimension | Previous raw weight | Current raw weight | Current share with all four valid |
|---|---:|---:|---:|
| `remaining_latency_s` | 0.1 | 1.0 | 1/3 |
| `output_tokens` | 1.0 | 1.0 | 1/3 |
| `tool_calls` | 0.2 | 0.5 | 1/6 |
| `retries` | 2.0 | 0.5 | 1/6 |

For the common valid dimension set D, `w_d = raw_weight_d / sum(raw_weight_j
for j in D)` and `C = sum(w_d * normalized_d for d in D)`. C stays in [0,1].
Removing an unknown, invalid, differently scoped, unscaled or nonpositively
weighted dimension removes it for every ranked candidate and renormalizes the
remaining positive weights. No common valid dimensions means `C = null` and
the C term is omitted from U. Six-decimal output rounding can
produce ties; componentwise lower costs cannot produce a higher C on the same
valid dimensions, scales and nonnegative weights.

Precedence is an explicit `PlanLimits.cost_weights` / `plan_next(limits=...)`
map, then `ORHarness(cost_weights=...)` / global CLI `--cost-weights`, then the
four-dimensional default. Direct `score_strategy_outcome_predictions` calls
use the same default when `PlanLimits.cost_weights is None`. An explicit map
**replaces** the default: unspecified dimensions get no positive weight, a
zero disables that dimension, and an explicit `{}` disables C. No output-token
weight is silently added to a supplied map. These settings change only C's
contribution to U; alpha/beta/gamma and H+ keep their existing meanings.

Before an experiment, check the actual launch script and Python configuration
for old explicit overrides. Remove the override (or use `cost_weights=None`)
to use the current default; `{}` disables C and is not a request for defaults.
For example, `--cost-weights llm_tokens=1,retries=2` still gives retries all of
the positive active weight when retries has valid predictions and a scale.
It does not activate the new four-dimensional preference. A map containing
only `llm_tokens`, `solver_runtime_s` or `latency_s` gives no active C weight.

Such legacy keys now produce a **nonblocking**
`scoring_basis.cost_weight_diagnostic` and a note, also shown once in the CLI
summary. It names ignored legacy keys, positive active **configured**
dimensions and active dimensions without a positive configured weight. It
does not migrate, merge, reject or replace the supplied map. Intentional
active-only partial maps and explicit empty maps keep their existing behavior.

For example, switch between the default and the previous preference using the
existing CLI option (put global options before `plan-next`):

```bash
orx --cost-weights remaining_latency_s=1,output_tokens=1,tool_calls=0.5,retries=0.5 \
  plan-next --task task.json --episode E --candidates candidates.json
orx --cost-weights remaining_latency_s=0.1,output_tokens=1,tool_calls=0.2,retries=2 \
  plan-next --task task.json --episode E --candidates candidates.json
```

Legacy `DEFAULT_COST_WEIGHTS`, `CostVector.scalarize()` and the selector's
legacy cost-reporting defaults are unchanged. The active planner inherits
`ORHarness.cost_weights` independently of `Selector.cost_weights`. Historical
prediction/observation formats and measurements are unchanged; no old records
are rewritten by changing a preference.
