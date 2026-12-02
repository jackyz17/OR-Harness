# Build7.3 交付报告（2026-12-02）

代码分支：`build7.3`；推荐代码提交：`6852db8`。开始时远程 main 与本地均为 `bb58749`。六个工作包各自提交，随后增加一次兼容性及计费复核提交。未推送远程，未启动正式建库，未修改 Build7.2 的外部工作区、库、索引或配置。原有两个未跟踪文件保留原样。

**1. 工作包状态**

| 工作包 | 状态与边界 | 提交 |
|---|---|---|
| P0-A | 首次 profile 前检查/补充 CIR；domain 与线性依据分类修复；text-only 合法且报告退化 | `e945046` |
| P0-B | 结构导向的实质候选差异、展示顺序无优先级、单候选许可；不设置配额 | `e945046` |
| P0-C | 默认联合调用、严格身份校验、独立记录、一次计费、显式整批独立回退 | `ee22962` |
| P0-D | 请求内共享背景/事实，候选匹配保留，总预算及送达审计 | `db9080d` |
| P0-E | 冻结背景、实际变化传播、条件与抵消机制；允许平局 | `0ba59a7` |
| P1-A | 局部可比 C 均值、历史 R Wilson 区间，默认关闭，待真实消融 | `09f0003` |
| P1-B | 按需相邻 attempt 视图，默认关闭；证据不足直接跳过 | `f706d7f` |
| 最终复核 | usage 部分缺失保留下界；联合 CLI/C 窗口/H+；示例及脚本化 provider 兼容 | `6852db8` |

**2. 实际调用链**

改造前：`plan_next → build_prediction_context(全部候选，一次) → 每候选 predict_strategy_outcome → 每次 provider 调用计费 → U → choose_next → execute → closeout`。

改造后：`plan_next → 原规范化/预算门禁 → 一次冻结 context/检索池 → 每候选原 G/C/R selector → 共同背景 + 候选 overlay + 请求内 shared_history → 总预算 → 一次 provider → 按 ID/digest 校验并拆分 → 候选记录 → 原 U/选择/执行/校准`。

`wm-so-joint/1` 的每行必须回显框架分配的 `candidate_id` 与完整 `candidate_digest`，包含 method、solver、config、scope 等身份。响应顺序无关；缺失、重复、未知 ID、摘要错配或原契约解析判为 invalid 会拒绝整批，不补默认 GCR。原契约允许的可选 G 不可用处理继续保留。每个候选保留独立 prediction_id；未执行候选保持未观测。

所有联合记录共享 `wm_call_id`；只有 receipt owner 保存真实 call_cost/usage，其余引用 owner 的 prediction_id。决策 action 只计费一次。失败调用同样计费；多次调用中 usage 不完整时，已知成本保留为下界，预算仍标记不完整，下界超限仍停止。C 的窗口保持“当前规划结束 → 下一次规划开始或任务终止”，不吸收当前/下一次规划成本。G、R、H+ 和正式 U 不变。

独立模式不刷新共享背景。默认不回退；显式开启后最多回退一次完整候选集合，先检查剩余调用额度，再逐次检查真实开销与时间。被预算/超时打断的不完整回退不授权执行。路径、失败预测 ID、真实调用数均可审计。

**3. 核心修改位置**

| 文件/函数 | 职责 |
|---|---|
| `SKILL.md`、`modeling.md`、`cli._cir_health/cmd_profile` | 宿主预建文件也须补 CIR、domain/indexes 语义、结构退化说明 |
| `profiling.profiler._derive_problem_class`、`schema.problem_class` | 不忽略缺失 domain；拒绝凭变量数量猜 LP；要求原任务线性依据；保留 network/scheduling/mixed 优先级 |
| `api._plan_next_strategy_outcome` | 联合/独立/回退编排、一次计费、原选择绑定 |
| `strategy_prediction` | 联合外层协议、身份校验、候选持久化、调用 receipt、提示词 |
| `context.provider_view` | 原候选 selector 先选材料，联合模式延后裁剪；完整 CIR 仍排除 |
| `request_budget` | 同信号完整事实去重、临时引用回收、总预算、每候选/信号送达量 |
| `history_retrieval` | 原检索不变；可选数值辅助与按需变化视图 |
| `provider`、`budget`、`cost_signal` | 双协议传输、失败 receipt、部分成本下界、避免重复计算 |
| `references/examples/*`、`experiments/*`、相关测试 | 脚本化 provider 显式支持联合格式；正常 CLI 示例验证 |

LP/MILP 边界：原任务应提供有依据的 `spec.linearity="linear"`（也接受既有 `annotations.linearity`）；明确非线性或线性性质未知时不凭 domain 强判。纯 LP 要求连续信息完整；已知整数/二元决策可在此线性口径内判 MILP。不是完整的数学表达式分类器，不分析候选 solver 来补事实。

**4. 存储与证据纪律**

无新增数据库表、迁移、记忆层、ExecutionRecord 持久化字段、prev/next execution 关系或证据生命周期。CIR 的存储及内容共享保持原样，不补造旧 CIR、不改结构桶。已有存储类不扩充字段；既有 `trace.model_info`、`action.outcome` JSON 中增加调用/模式/裁剪/成本完整性诊断键，profile.annotations 保留分类依据，历史成本投影补充窗口/语义版本元数据。没有新增重复执行正文。

`history_ref`/`shared_history` 仅存在于本次 provider 请求；以信号及完整事实内容（含观测窗口）判断相同，不能只看 execution_id。匹配条件留在候选材料上；裁剪后回收未使用引用。正式库不保存联合请求全文或重复执行正文。

变化材料只在启用功能、构建请求时动态生成，不写回 context 或另建证据库。来源必须是冻结的已发布 observation_facts；当前库只确认存活证据和同 episode 相邻 action。两端须同任务/原输入版本、真实完成且仍在有效窗口。`ExecutionRecord.action_id` 是瞬态字段，关联实际使用已有 action.linked_execution_id 与 pair.action_id。已明确表达的 correction/resubmission 继续复用现有实现证据，不再生成重复摘要。原因与继承状态未知时明确保留 unknown，不修改严格 `same_task_comparisons`、GCR 标签或过期策略。

**5. 提示词及数值辅助变化**

联合提示词复用原信号契约，仅补充共享初始条件、候选差异、变化传播、条件生效/抵消机制和请求内引用说明；使用既有 basis/notes，不要求因果图、轨迹或两两矩阵，不强制 spread。独立模式保留原单候选提示词。

现有 C 材料已有 n、P50/P90、误差及局部工作事实。P1-A 从不同完整已展示窗口计算描述性均值，按 strict/broader 分开，裁剪后更新；引导比较增减工作及低/典型/高成本情景，最终仍输出原四维期望 C。P50、区间中点、分位数机械平均不作为期望；不重复加返工、不把高 R 机械变成高 C。

现有 R 基率按已发布真实窗口、接口及事件计数，unknown 不进入负例。原实现未提供基率区间，因此可选地增加名义 95% Wilson 区间，沿用原支持度。这是同一批历史样本的概率不确定性，不是额外独立证据、单次结果范围或当前候选保证；相关窗口可能高估精度。没有拟合新模型、概率修正系数或探索奖励。

**6. 实际验证结果**

完整命令、失败用例名称和基线复现记录见 [build73_validation.json](build73_validation.json)。测试均使用临时库、scripted/mock provider；本机 HTTP 测试已获取回环端口权限并实际运行。

| 测试组 | 结果 |
|---|---|
| Build7.3 新专项 | **31/31 通过**：身份、失败、一次计费、缺失 usage 下界、预算/回退、C 窗口、H+、CIR、引用、数值辅助、变化视图 |
| CIR/profiler/schema | **86/86 通过** |
| 核心独立模式兼容 | **188/188 通过**：C 候选窗口、G/R、H+、预算、观测、规范化及 usage |
| 默认联合 CLI 端到端 | **13/13 通过**；单/多候选两任务示例均共两次调用 |
| 原策略预测模块 | 61 项，2 个既有失败；两项均在 `bb58749` 原样复现 |
| 历史材料/预算较宽回归 | 113 项，4 个既有失败；原样复现，包含旧 `wm-c-predict/4` 断言及旧窗口夹具 |
| 较宽语义回归 | 184 项，6 个失败、11 个错误；逐项在原 main 复现，集中于旧 host meter/task-end 窗口断言 |
| 原 R 提示词断言 | 3 个测试方法中 4 个子用例失败；同样在原 main 复现，断言已不存在的旧字串 |
| 文档命令/链接、compileall、diff 检查 | 通过 |

没有运行完整实验套件、真实模型性能评测或正式建库。通过这些测试只说明契约与连接成立；C/R 的 MAE/Brier 等是否改善尚无证据。旧失败保留在清单中，未计为通过。

**7. 启动配置与固定材料消融**

下面仅是研发确认后的配置示例，本次未执行正式建库命令。使用独立空目录，不指向 Build7.2 的正式库或其索引；模型、超时、输出上限和 embedding 配置继续由实验方设置。

```bash
export OR_HARNESS_HOME=/path/to/new-empty-build73-home
export OR_HARNESS_INPUT_BUDGET_TOKENS=80000
export OR_HARNESS_HISTORY_POOL=60
export OR_HARNESS_HISTORY_MAX_CASES=10
export OR_HARNESS_WM_PREDICTION_MODE=joint
export OR_HARNESS_WM_INDEPENDENT_FALLBACK=0
export OR_HARNESS_WM_NUMERICAL_ANCHORS=0
export OR_HARNESS_WM_ATTEMPT_CHANGES=0
export OR_HARNESS_WM_MAX_ATTEMPT_CHANGES=3
orx --home "$OR_HARNESS_HOME" --world-model "${WM_URL}::${WM_MODEL}" \
  plan-next --task task.json --episode E --candidates candidates.json
```

框架没有把 60/10/80k 写成新默认值。80k 沿用现有总上下文预算口径，需扣输出预留；三个候选通常预留 8192。更大候选集/已有更大 provider 输出上限会提高预留，不擅自扩大总预算或改 provider 上限。

| 组 | prediction mode | numerical anchors | attempt changes |
|---|---|---|---|
| A | independent | 0 | 0 |
| B | joint | 0 | 0 |
| C | joint | 1 | 0 |
| D | joint | 1 | 1，仅有合法真实变化材料的样本 |

固定材料应使用预测时保存、仍可合法读取的 context 与原候选，不通过新 `plan_next` 重建历史。可在独立实验副本中，先构造全部实验组请求，再进行模型调用：

```python
import os
from or_harness.world_model.contracts import CandidateRef
from or_harness.world_model.strategy_prediction import (
    build_strategy_outcome_request, build_joint_strategy_outcome_request,
)

# h 是隔离实验副本；provider 是各组完全相同的配置。
# context_id、frozen_candidates 来自原预测时点捕获，不从最新库推造。
ctx = h.get_prediction_context(context_id)  # 已过期则停止，不重建成历史输入
refs = [CandidateRef.from_dict(row) for row in frozen_candidates]
requests = {}
keys = ("OR_HARNESS_WM_NUMERICAL_ANCHORS", "OR_HARNESS_WM_ATTEMPT_CHANGES")
old = {key: os.environ.get(key) for key in keys}
try:
    for arm, anchors, changes in (("A", "0", "0"), ("B", "0", "0"),
                                  ("C", "1", "0"), ("D", "1", "1")):
        os.environ.update(dict(zip(keys, (anchors, changes))))
        requests[arm] = (
            [build_strategy_outcome_request(ctx, ref, provider=provider, harness=h) for ref in refs]
            if arm == "A" else
            [build_joint_strategy_outcome_request(ctx, refs, provider=provider, harness=h)])
finally:
    for key, value in old.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
```

实验 Agent 可用同一 `provider.predict(request)` 调用已冻结的请求，保存原始返回、实际 usage/latency 与 request_size；遵守 sendable、候选 ID/digest 和原信号校验，不以数组位置配对。该离线请求实验不调用 execute、不产生未执行候选标签，也不把实验支出的 receipt 写入正式任务库。过期 context 若没有真实时点的完整捕获，只能标记不可重放；D 无实际材料时标记不适用。请求裁剪不同应报告送达率，不能把最新库内容当作历史输入。

评价仅使用具有合法真实观测的候选：G/R 报 Brier、Brier Skill、AUC 及条件分组；C 四个原始维度报 MAE、RMSE、signed error、Spearman，并在共同样本上比较 P50 等历史基线。基线只能使用预测前已发布同语义观测；不对未执行候选评价排序准确性，不以 spread、均匀 solver 分布或单次 0/1 是否落入概率区间宣称改进。另报实际调用数、tokens、latency、送达率、响应有效率和回退率。

外部正式实验宿主的求解器展示组件未在本仓库发现，本次不新增替代组件。实验方需按任务稳定种子打乱展示顺序，同题后续 attempt 保持一致；可用集合保持真实，不阶段性禁用接口或追求均匀分布。仓库内 synthetic provider 只做协议兼容，未修改正式求解器展示/分布配置。

旧库/旧预测仍可读，直接单候选预测 API 仍使用 `wm-so/1`；旧 CIR 与语义版本边界保留。旧 unknown 历史案例不会因新技能文档自动变为已知结构严格匹配。自定义 scripted provider 需要显式支持新外层格式，或配置 independent；不接受把旧单候选响应默认为联合响应。

**8. 剩余风险**

- 联合模型可能对候选顺序敏感；稳定 U 平局规则不消除此问题，需置换候选顺序消融。
- 总预算可能不足；会裁剪并报告送达量，保护核心仍超预算时拒绝发送。
- 多候选输出可能遗漏；本轮严格整批拒绝，生产有效率及回退率仍待真实模型验证。
- C/R 辅助未证明提升，默认关闭；Wilson 的相关样本限制仍在。
- 顺序 attempt 有继承、剩余工作等混杂因素，视图不建立因果归因；缺前序、身份、已发布事实或存活证据时会缺席。
- 原 main 中的既有测试失败尚未修复，明细随报告交付；正式实验应由研发侧评估后决定启动。


## Planning protocol and optional material configuration reference

`plan-next` freezes one shared context, selects G/C/R history for each candidate,
and makes one joint provider call, including when only one is proposed. The
response echoes framework candidate IDs and full identity digests; order is
irrelevant. Missing, duplicate, unknown or mismatched identities invalidate the
whole response. Each candidate retains its own prediction ID, score and H+.
Stable utility ties preserve proposal order; proposal order can still influence
the model's forecasts and must be tested experimentally.

Shared background is sent once. Candidate `prediction_context` blocks overlay
candidate-specific evidence and calibration. Request-local `history_ref` values
resolve into `shared_history`; equality requires the same signal and full fact
content, including observation windows. References are pruned with their last
use and never enter the evidence bank. `trace.model_info.request_size` reports
selection/delivery counts, deduplication, trimming and output reservation.

`OR_HARNESS_WM_PREDICTION_MODE=independent` retains separate calls for controlled
ablation. Default `joint` has no automatic retry. Setting
`OR_HARNESS_WM_INDEPENDENT_FALLBACK=1` permits one explicitly audited independent
decision after joint failure, only when the remaining call budget covers the
complete candidate set. Time/declared-budget gates still apply; incomplete
fallbacks authorize no execution. Failed calls remain charged. Normal runs
execute one prediction mode only.

One `wm_call_id` links joint candidate records. Only
`call_cost_owner_prediction_id` carries the full real usage/cost receipt; other
records do not allocate tokens. The decision ledger charges that receipt once.
Missing usage remains unknown. Current planning spend stays outside candidate C.

`OR_HARNESS_WM_NUMERICAL_ANCHORS=1` independently enables experimental C/R
auxiliary material (default off, in either prediction mode). C reports
descriptive means of distinct, complete displayed candidate windows, separated
by comparability. These means are work anchors rather than automatic forecasts;
budget trimming recomputes them. R adds nominal 95% Wilson intervals to existing
published known-label counts. Unknown labels stay excluded, existing support
warnings remain, and correlated windows can make nominal precision optimistic.
Intervals concern the historical event probability, not one execution or a
guaranteed candidate range. Final point predictions and U are unchanged.

`OR_HARNESS_WM_ATTEMPT_CHANGES=1` separately enables request-only sequential
attempt views (default off). `OR_HARNESS_WM_MAX_ATTEMPT_CHANGES` defaults to 3.
Sources must be frozen published observation rows, in the same live closed
episode and task version, with adjacent completed real actions and retained
execution evidence. Current-task facts continue through solving state.
Existing explicit correction links retain their original implementation view.
The extra view reports supported changes and subsequent observations, leaving
cause and inherited work unknown. It establishes no controlled solver effect
or intrinsic cost advantage. Its compact groups share the existing history
budget and are sent once in joint mode; no view body or adjacency link is
stored, and evidence expiry is never delayed.
