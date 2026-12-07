# 批量 Embedding 与规划预算贯通：改造及验收

基线：`main e4ecf72ef9906c4be29e5c3f6f38a4dcacd1052f`。
交付分支：`codex/batch-embedding-planning-deadline`。未切换运行中的主库，未部署。

## 实际范围

| 位置 | 改动 |
| --- | --- |
| `api.py` | 在一次当前 context 收集中，收集常规 recall 原文、problem、各 candidate method、conditions，统一批量编码；向后传预计算向量及同一个单调时钟截止时间；明确结算前置超时/批量失败。 |
| `strategy/embedding_index.py` | 复用原有 `embed_documents` 输入编码，严格校验响应数量、完整且唯一的 index、向量维度及有限数值；拒绝整批失败，禁止单条重试/后端替换。 |
| `strategy/vector_recall.py` | 新增可选 `query_vector`、`deadline`；复用原来的余弦、排序、去重、资格检查和筛选；扫描与记录解析之间检查截止时间。 |
| `world_model/history_retrieval.py` | 问题辅助向量通道及其余视图复用同一批向量；仍合并到一个共享池，继续原来的阈值、排序、多样性及事实挂接。 |
| `world_model/planner.py`、`cli.py` | 支持 `wm_reserve_s` / `--wm-reserve`，记录配置并拒绝非有限/非法组合。 |
| `world_model/strategy_prediction.py`、`provider.py` | 将截止时间覆盖到联合请求构造及内置 HTTP provider；前置过期不调用 WM；保留失败回执、费用和上下文 lease 的原有结算。 |
| 新增 `deadline.py`、`deadline_http.py` | 调用内的截止时间检查；独立且可终止的 HTTP 传输进程，不持有数据库或索引；无需新增依赖。 |
| 测试、验收脚本、本文 | 新增 18 个相关测试；调整 3 个旧测试文件的网络/编码替身，以匹配新的传输边界；提供远端20题验收脚本。 |

框架源代码涉及 10 个文件。没有修改 G/C/R/U、记忆规则、候选求解流程、100k 上下文预算或材料选择规则；没有新增候选材料隔离、全局串行锁、并发调度器或自动重试。

文本处理保持原样：常规 recall 的 `task_text` 不做新增归一化，历史 problem 继续原来的空白归一化。两者文本不同就各占一个向量；只有完全相同的文本会复用编码结果。不同 candidate 的查询仍有原来的视图标签和分数，材料仍由一个共享池产生。既支持现有 task-only 辅助向量，也支持旧索引的 full-document 路径，不需要重建索引或记忆库。

## 预算及失败行为

默认总预算为 **480s**，WM 预留为 **360s**，前置截止时间为 `plan_next 入口单调时钟 + 480 - 360`。请求构造也属于前置阶段。WM 可使用总截止时间前剩余的全部时间，预留值不会增加总预算。

```bash
orx ... plan-next ... --time-budget 480 --wm-reserve 360
```

兼容已有总预算配置：字典/CLI 只显式提供旧的 `time_budget_s` / `--time-budget` 而不提供预留值时，预留取 0；`PlanLimits(...)` 直接构造非默认预算时应同时指定 `wm_reserve_s`。要求 `time_budget_s > wm_reserve_s >= 0` 且均为有限数。

| 情况 | 行为 |
| --- | --- |
| 前置 Embedding 或后续前置阶段用尽预算 | 返回顶层 `failure.kind=preprocessing_overrun`；不发送 WM；结束本次 action；已创建的未使用 context 会释放。 |
| 批量 HTTP 失败、data 缺失、缺失/重复/越界 index、数量不匹配、维度错误、NaN/布尔值等非法坐标 | 返回 `failure.kind=embedding_batch_failed`；不消费部分向量、不重试、不发 WM。 |
| 未配置后端/索引原本不可用 | 保持原有明确标记的降级路径，不额外发送编码请求。 |
| WM HTTP 超时 | 保留本次真实调用和已知费用；结果不授权执行；传输进程被回收，上下文 lease 降回 0；审计输入继续原有保留/TTL 策略。 |

`urlopen(timeout=...)` 仍是单次 socket 操作的空闲超时。真实 HTTP 墙钟约束由父进程的 `communicate(timeout=remaining_deadline)` 单独实施，包含子进程启动、DNS、连接和完整响应体读取。慢速持续回包不能拖过该时限。正常返回、超时和 Python 取消路径都会清理子进程、管道和本地连接，无后台线程遗留。

边界须明确：本地 Python 计算、数据库或文件操作在检查点协作中止，不强行抢占一个正在执行的本地函数；回执写入/进程回收存在少量结算开销。因此这不是整个 Python 调用无误差返回的实时系统保证。任意注入的自定义 backend/provider 仍需遵守其调用预算；内置远端适配器才使用上述可终止 HTTP 传输。关闭本地连接也不能保证远端推理服务器已取消 GPU 工作。宿主强行 SIGKILL 的恢复规则保持原有设计。

## 本地验收结果

累计覆盖 **250 个不同的相关测试**：**238 通过，12 个在相同 main 基线上已经失败**；没有新增失败。新功能 18 个测试通过。未运行全仓测试或无关实验。

验证内容包括：

- 20题、每题3个候选，在 task-only 辅助向量及旧 full-document 两种索引路径下，单条/批量编码的向量、完整共享池及顺序一致；比较的池非空。
- 完整 `plan_next` 将常规 recall 和所有历史视图合为一次编码，随后不再调用 `embed_query`；联合 WM 仍只收一次完整候选集合。
- 乱序响应按 index 正确归位；缺失、重复、越界、空向量、非法坐标及数量/维度异常均原子拒绝，无自动重试或 WM 调用。
- 实际本地 HTTP 慢速回包分别覆盖前置阶段和 WM 阶段；检查超时分类、HTTP 断开、传输进程 reap/管道关闭、action 终态及 lease=0。
- 请求构造超时覆盖 joint 和原有 independent 模式；pending 回执保存期间过期也会结算成终态，不遗留伪 in-flight 记录。
- 4线程及4个独立 CLI 进程共享同一测试 home，并发完成批量编码。HTTP 服务用 barrier 等待4个请求同时到达，验证未将网络调用放入串行事务。
- 完整远端验收脚本在模拟 HTTP 接口上先探测兼容性，再跑20题，对比最终送入联合请求的 G/C/R 材料。
- 阈值边界构造：两项分数位于0.45阈值上方 `1e-7` / `2e-7`；完全相同向量不改变排序，`1e-6` 方向扰动会被报告为2项排序变化、1项越阈值变化和2项原始 top-k 变化。此测试验证报告能力，没有调整阈值或排序算法。

相关命令（最后一个新增边界测试及默认值检查另行运行通过）：

```bash
PYTHONPATH=src:tests/harness python -m unittest \
  test_batch_embedding_deadline test_vector_recall test_stage_e_history_retrieval \
  test_history_backend_identity test_planning_lifecycle test_build73_joint \
  test_joint_json_schema test_joint_output_contract test_history_feedback_budget \
  test_command_surface.TestWorldModelConfigurationIsReachable.test_plan_next_exposes_the_time_budget -q
```

另外通过 `git diff --check` 和相关 Python 编译检查。

### 与基线一致的12项失败

`test_stage_e_history_retrieval` 的10项：

- `TestEndToEndHistory.test_local_and_global_history_reach_the_next_request`
- `TestEndToEndHistory.test_prediction_time_cutoff_excludes_later_executions`
- `TestIndependentFrozenCalibration.test_closeout_updates_feedback_without_recording_execution_evidence`
- `TestPublishedObservationJoin.test_omitted_pairs_join_all_signals_and_keep_case_and_request_caps`
- `TestCFourDimensionContract.test_new_prediction_accepts_only_the_four_active_dimensions`
- `TestCHistoryEvidence.test_scope_mismatch_is_unavailable_and_not_relabelled`
- `TestCostComparabilityDeductions.test_scope_mismatch_stays_the_only_hard_exclusion`
- `TestEvidenceAttribution.test_cost_window_is_one_reference_with_covers_ids`
- `TestProviderBudget.test_selectors_keep_ten_and_shared_budget_keeps_every_fitting_case`
- `TestPublishedObservationJoin.test_retired_publication_budget_changes_neither_pairs_nor_global_population`

`test_history_feedback_budget.TestEndToEndPriority` 的2项：

- `test_history_reduced_first_and_current_task_kept`
- `test_over_budget_core_is_refused_not_sent`

在独立 `e4ecf72` worktree 复跑对应231个旧测试，失败名称、断言/异常与改造后相同。它们涉及过期的 C 合约/成本样例、不可用 G 和旧预算反馈假设；本轮没有修改这些断言或改动信号行为。

## 性能收益与尚待实测项

**以下是本地模拟服务测量，不是真实 Embedding 服务或主库测量。** 服务固定每请求延迟50ms，使用384维确定性向量；20题，每题3候选，包含与历史 problem 不同的原始 recall 文本，索引含5条测试事实。

| 指标 | 单条编码 | 批量编码 | 变化 |
| --- | ---: | ---: | ---: |
| 20题的编码请求数 | 120 | 20 | 减少83.3% |
| 编码中位耗时 | 0.6346s | 0.1052s | 减少83.4% |
| 前置收集及请求构造中位耗时 | 0.6804s | 0.1588s | 减少76.7% |
| 向量最大绝对差 | — | 0 | 完全一致 |
| 共享池、常规 recall、最终 G/C/R 材料差异 | — | 0/20 | 完全一致 |
| 原始 top-k / 阈值准入变化 | — | 0 | 没有观察到变化 |

这批普通样例在 `±1e-4` 阈值带内没有命中项，因此不能以它们声称真实服务的阈值边界已经验证；边界报告功能另用上述构造例验证。

潜在副作用：预算内每次远端 HTTP 调用新增一个短生命周期 Python 传输进程，有启动和管道序列化开销；实测已计入上述耗时。真实服务可能有不同的批量限制、缓存行为、吞吐和数值精度，收益须用实际接口确认。新的严格校验会拒绝以前可能被默认为 index=0、截短或混维而继续使用的非法响应。默认预算从120s变为480s/360s；显式旧总预算仍保持零预留。

## 审核后由部署端进行的真实验收

按用户后续确认，真实端点兼容性和20题实测留给部署端执行。本轮尚未连接真实端点；当前运行主库不切换。

准备一致且冻结的 home 快照，以及至少20项的 JSON 文件：

```json
[
  {
    "task": {"task_id": "真实题号", "text": "完整题面", "family": "实际family"},
    "candidates": [
      {"solver": "实际solver", "method": {"name": "方法名", "steps": ["实际步骤"]}}
    ]
  }
]
```

应使用真实、代表性的候选及部署时相同的环境变量、WM身份/模型配置，以保持历史筛选口径。Embedding 凭据从原来的 `OR_EMBEDDING_*` 环境变量读取，不写入报告。`--world-model` 只用于模型身份和请求构造，不调用 WM。

```bash
python scripts/verify_batch_embedding.py \
  --snapshot-home /path/to/frozen_home \
  --cases /path/to/cases.json \
  --world-model "$ACCEPTANCE_WORLD_MODEL" \
  --output /path/to/batch_embedding_acceptance.json
```

将 `ACCEPTANCE_WORLD_MODEL` 设为部署时同一 `URL::MODEL`。脚本先探测两条独立 Query 的单条/批量接口兼容性，失败就停止；然后按固定 seed=5 抽取20题，先将快照复制到临时目录再打开，不修改源快照、不求解、不归纳、不调用 WM。

报告包含每条查询向量的最大绝对差/余弦相似度、共享池顺序、常规 recall、最终预算筛选后的联合 G/C/R 材料、阈值附近行及排序、越阈值和原始 top-k 变化。默认边界带 `1e-4`、向量差容忍值 `1e-6`；**这些是验收报告参数，不修改检索阈值或算法**。存在材料或阈值变化时状态为 `review_differences` 并返回非零退出码，供审核；不自动改阈值或上线。
