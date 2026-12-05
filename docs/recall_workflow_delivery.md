# Recall、命令职责与原生工作流精简交付

基线：远程 main `1f7eb574c9638dc040481b99bc0bea1763e335b0`。本地分支：`codex/simplify-recall-workflow`。本轮只提交本地 Review 版本，不推送、不部署、不启动建库、不读取或修改实验库。

## 1. 实现与依赖核查

- `ExecutionRecord.from_dict(..., store)` 经 `expand_payload` 展开共享方法和 Check，ExperienceBank 的公开读取路径已执行 hydration；本轮没有发现需要补写历史 Check 的证据。合成测试验证了失败 Check、晚到修改、staged/recorded 读取。实验中的“113/113 为 None”统计无法在本工作区独立复核，不能用本地测试替它定位责任。
- StrategicBank 已按版本 hydrate `or-rule/2`，`rule_versions.body_ref` 是权威正文来源，现代规则不需要重新生成 claim。版本、历史正文和支撑关系继续保留。Legacy 的 claim/conditions/method 使用兼容读取，不迁移、不补造 predicates。
- 内部 `build_prediction_context()` 调用 `ORHarness.recall()`；WM history retrieval、归纳和维护也直接调用 `recall_vectors()`；实验 runner 直接调用 Selector。在线序列化不能全局替换这些结果。
- 因此仅 CLI `recall` 选择 `recall(..., solving=True)`。Python 默认 rich recall、Selector 默认合并预算、vector 默认原始内容均保持兼容；在线路径使用可选的独立数量参数和原生字段读取函数，没有新增 View 类、数据库 Schema 或依赖。
- 现有 execute → check-task → record → closeout → induction 接口可复用。真正缺口是没有 finish_task 事实时，单纯 Closeout 发布不能结束候选窗口，H+ 仍会列为未观测；不能把发布时刻伪装为观测边界。

## 2. 文件及原因

| 文件 | 修改原因 |
|---|---|
| `src/or_harness/api.py` | 在线 Recall 配置/组织；规划短事务占用、恢复、当前授权；显式原生 finish；Check 回执和阅读引用 |
| `src/or_harness/cli.py` | 在线 Recall 契约；Profile 环境提示；Execute 身份/证据/后续操作；plan-next resume；close-episode finish |
| `src/or_harness/strategy/evidence_views.py` | 直接读取完整原生规则和执行方法，删除在线重复正文和管理展开 |
| `src/or_harness/strategy/selector.py` | 可选的知识/统计独立数量预算；默认内部行为不变 |
| `src/or_harness/strategy/vector_recall.py` | 在线双层独立数量、完整内容及任务代表性；默认内部行为不变 |
| `src/or_harness/world_model/maintenance.py` | 正式归纳路径实际接收已有 `--view detail` |
| `src/or_harness/world_model/induction_material.py` | 同预算内交付 detail 和冻结基线正文；去除正常归纳的管理补读指令 |
| `src/or_harness/world_model/hplus.py` | 材料携带已有冻结基线；交接文字明确同一 Agent，不改变触发/学习算法 |
| `SKILL.md`、`references/commands.md` | 正常工作流自包含，管理详细参数移至独立管理章节，使用新回执和原生结束声明 |
| `references/induction.md`、`references/world_model_contract.md`、`references/strategy_outcome.md`、`references/episode_closeout.md` | 同步材料、恢复、预算责任和 finish 的实际契约 |
| `docs/validation/examples/_check_docs.py`、`_result_keys.py` | 新参数与返回字段的静态/动态一致性检查 |
| `docs/validation/examples/unified_solving.py` | 原生跨进程示例显式声明真实 finish |
| `docs/validation/examples/recall_simplification_audit.py` | 同一合成数据库的真实前后返回和 WM 材料比较 |
| `tests/harness/test_solving_recall.py`、`test_planning_lifecycle.py`、`test_native_workflow.py` | 新增 29 项专项测试 |
| `tests/harness/test_selector.py`、`test_vector_recall.py`、`test_task_check.py` | 更新 CLI/引用契约；修正原有跨 family 测试缺少来源 family 的 fixture |

没有修改模型 Provider、预测提示词、JSON Schema、U 评分、C 归一化、G/R 观测器或知识验证/发布算法。没有修改实验组件。

Skill 字符数从 15,617 降至 15,336；commands 的常规阶段部分（管理章节之前）从 26,505 降至 24,535。完整 commands 保留管理接口并补充新契约，因此全文从 30,439 增至 32,121；没有新建 Reference 或恢复 host_operations.md。

## 3. Recall 前后实际对照

安全数据：8 条合成 legacy 知识、10 条合成执行（7 个任务），包含实际保存的 Check、方法和示例解向量。两版本读取同一数据库的独立副本；embedding 为本地 hashing，无模型服务。调用双方均为 `top=99`，新版本使用在线路径。

| 项目 | 基线程序实际返回 | 新程序实际返回 |
|---|---:|---:|
| 结构知识 | 8 | 最多 5 |
| 语义知识 | 8（与结构知识重复） | 最多 5 |
| 合并知识 | 两处列表各带正文 | 6 个唯一条目，保留来源；总上限 10 |
| 执行 | 10 | 5，先覆盖不同任务 |
| 结构统计 | 2，与知识竞争 Top-K | 5，独立预算 |
| 紧凑 JSON 字符 | 85,165 | 21,015 |
| 知识/方法 | 重复正文、200 字题面摘录、管理补读指令 | 完整正文一次、完整保留题面和有效步骤 |
| Check | rich 内部读取本已 hydration | 同一真实 Check，未补写标签 |
| 解向量、支撑 ID 链 | 在线展开 | 正常在线不展开，原事实/管理读取保留 |

这不是线上性能或预测质量实验，数量减少也不意味着应当填满 10 条知识。实际摘录与原返回 SHA256 见 [recall_simplification_example.json](validation/recall_simplification_example.json)。摘录直接取自程序返回的首条记录，并明确标为部分输出，不是人工手写返回。

配置位于 `SOLVING_RECALL_LIMITS`，可由 `ORHarness(recall_limits=...)` 设置在线数量。未增加环境变量。CLI 默认采用各自配置上限；旧 `--top N` 仅可进一步降低各上限，不能提高。内部默认 `recall(top=..., vector_top_k=...)` 和独立 `recall_vectors(top_k=...)` 不受在线限制。

`memory_mode` 仍控制结构通道，语义通道仍独立；exclude/candidate 保留原有结构过滤范围。显式 include_unverified 仍可发现原先允许的未发布候选，但受相同数量限制并显示真实状态；默认无额外 held_claims 列表。没有最低相似度、在线字符/Token 硬帽、LLM 摘要或额外请求。

新在线顶层为 `strategic_knowledge`、`execution_evidence`、`conditional_statistics`、`retrieval`、`recall_budget`。未索引/降级不引导全库浏览或自行重建。统计明确为 observed，不冒充预测。完整支撑关系、solution_variables、历史版本与生命周期在原库内保留。

## 4. 命令职责与原生接口

| 阶段 | 接口 |
|---|---|
| 正常求解 | profile、recall、plan-next、execute、check-task |
| 当前任务辅助 | budget 只读；choose-next 合法确认/拒绝 |
| 原生保存与结算 | record --from-staged、close-episode；失败记录同样保存 |
| 同 Agent 的后续归纳 | induction-material、induce；必要时 induction-status |
| 独立管理 | inspect、doctor、context、contract、snapshot、action、bind-strategy、predict-cost、amend-cost、calibration、archive-calibration、enforce-window、retire、exclude-execution、restore-execution、rebuild-index、maintain-snapshots、fork-memory |
| 特殊恢复 | plan-next --resume；宿主确认停止后 record --session；确有晚到成本时 amend-cost |

正常路径不再需要 Inspect 找 P/EX、正文、实际方法、Check 或 G 提交状态；Profile 自带模块级 solver API 提示和 executor 条件，不要求 Doctor。模块发现不代表许可证或实际运行已通过。

```bash
orx profile --task task.json
orx recall --task task.json
orx plan-next --task task.json --episode E --candidates candidates.json
# P 来自 selected_prediction_id，且 authorization.allowed 为 true。
orx execute --task task.json --prediction P --code ws/solve.py --workspace ws
# EX、P、真实工件引用直接来自 Execute 回执。
orx check-task EX --check check.json
orx record --from-staged EX
# 完成真实答复提交后，显式声明工作已结束，再结算：
orx close-episode --task T --episode E --terminal completed --finish
# 存在 J 时，由同一 Agent、同一对话继续：
orx induction-material --induction-id J
orx induce --induction-id J --submission review.json
```

`--finish` 先记录调用者明确声明的真实 finish_task 事实，再运行原 Closeout。已有真实 finish 可改用 `--finish-action ID`；两者不能并用。有已知 running Action 时不创建结束事实；重复调用不重复创建。**没有该声明的原 Closeout 保持发布行为，不产生 C/R 观测边界。** 未自动填写覆盖、纠正轮次、数学判断或 G 标签。

该显式结束事实同时撤销本 Episode 的新求解权限，规划占用事务会再次检查，避免结束声明与新规划交错后恢复执行；这不是新的预算维度。最终补充运行相关结束/预算/候选超时及并发保护测试 65 项，全部通过。

执行返回 `prediction_id/status/evidence_refs/next`；Check 返回 `g_attribution_status`、已有 assessment_ref 和当前真实身份/工件引用。不存在的 Evaluation/Assessment 不会预生成。归因不足保留 Unknown，未修改数学验收或标签要求。记录不因成本未测齐而被阻止。

正常归纳优先读已有材料；正式路径现在支持原有 `--view detail --executions EX`，使用同一授权、相同总材料预算。`baseline_knowledge/baseline_coverage` 直接交付已有预测时基线，缺失/省略有明确标记（旧任务未保存基线时为 induction_gate.baseline_unavailable）；相同正文通过本次材料内 `body_from` 复用，当前新知识不替换旧基线。未提高证据预算或触发次数。

## 5. Plan-next 生命周期

- 在已有 ActionLog 中，以短事务检查并建立该 task/episode 的 running select_strategy；不是新增状态机或全局模型锁。
- 同 Episode 重叠调用返回现有 `in_progress` 决策，不创建第二个 WM 请求、Prediction 或 Selection；已有 Execute 运行时返回 execution_in_progress，不用新规划截断它。
- 不同任务或 Episode 可同时到达阻塞的模拟 WM；等待期间另一连接可正常写入，证明没有跨 WM 请求持有全库写锁。
- `plan-next --task task.json --episode E --resume latest` 或指定 D，恢复原结果并重新计算实时 authorization，不调用 WM、不重选、不增加次数。任务输入不同则拒绝复用。
- 正常新规划使用原有 next_plan_start 边界处理旧授权。旧 D 不得通过 choose-next 恢复；合法局部修复仍使用原 P。
- Python 调用的真实失败/取消结束其自身规划 Action；异常原因与已有成本保留。取消或终态停止后的迟到返回可保存真实预测与计费，但不会生成当前 Selection。
- SIGKILL 或外部孤儿进程仍需宿主真实回收并确认，框架不通过 TTL/sleep 猜测进程已停止。已有候选超时上报、重选阻断及预算门控保持有效。

## 6. 研究机制兼容性

- 实际前后程序比较了 context history_retrieval、rich retrieval、Calibration、paired feedback、H+ feedback，以及构造出的联合请求内 G/C/R 材料和 request budget。
- **只有 `request_material.sources.snapshot` 为新生成的 snapshot ID，明确排除此身份差异后，其余比较对象完全相同。** 没有以“配置文件未变”代替实际路径检查。
- 比较时两版本显式使用 `OR_HARNESS_GCR_EVIDENCE_CHARS=100000`，实际 request_size 的 gcr_ceiling_chars 均为 100000。本轮未修改任何全局默认预算；代码原有默认 60000 也没有借本轮改为实验值。
- G/C/R 定义、观测版本、候选窗口、四维 C、归一化、U、联合预测、候选/Retry 上限、超时授权失效均保持；新 finish 是显式工作结束事实，不把发布变成观测。
- H+ 触发与学习标签、知识归纳/验证/发布/生命周期、实际采纳与效果评价算法不变；材料展示补齐不替 Agent 作数学或增量判断。
- 建库/冻结模式仍按既有配置；原生独立流程、失败保存、修复、归因不足、触发/不触发、冻结不学习均有相关测试。

前后对照可复现：先从 Git 导出基线至 `/tmp/or-harness-simplification-baseline`，再执行：

```bash
PYTHONPATH=src /usr/bin/python3 docs/validation/examples/recall_simplification_audit.py \
  --baseline-root /tmp/or-harness-simplification-baseline \
  --output /tmp/recall-simplification-audit.json
```

## 7. 实验组件下一轮适配

1. 改读 Recall 新顶层字段及检索来源，不再依赖 recommendations/vector_recall/held_claims/suggestions，也不增大 top。Python 内部 rich 接口仍可供维护用途。
2. 读取 plan-next 的 authorization；in_progress/执行中不能当成失败重新调用 WM。输出丢失走 resume；真正改变策略才提交新候选。JSON stdout 与 stderr 分离，不拼接日志后再解析。
3. 使用 Execute/Check 直接返回的 P/EX/动作/工件和 G 提交回执，不扫描目录、全库或预构造未来 ID。错误区分预条件拒绝、实际失败、基础设施异常和真实中断。
4. 保存所有实际 staged 记录，包括失败。保留 Record/Closeout 原生能力；组件可以代办，但必须避免与 Agent 对同一 append-only Execution 双重提交。成本未知不能导致失败记录丢失。
5. 真实答复提交后声明 finish；已有真实 finish_action 的集成直接传其 ID，不再额外重复声明。Closeout 只是发布时不要添加 finish。实际知识使用效果仍由 Agent 基于采用事实提交。
6. 中间宿主超时按既有 candidate-scope 中断接口提交真实时间、原因、预算及幂等 ID；先确认进程停止，不以 rc=137、MONITOR_REJECT 或文件状态代替。最终任务结束使用原 episode-scope 行为。
7. 同一 Agent、同一对话继续 scheduled J 的材料与提交，不引入 Knowledge Reviewer 或额外 LLM。保留建库/冻结等模式；不要把结束回答等同于结束后续必要归纳。
8. 正常求解只暴露常规命令，归纳阶段暴露归纳命令，维护另行配置。**Skill 和普通配置不是强制安全边界**；实际工具/文件/记忆库访问隔离仍由运行环境落实。
9. 框架直接输出完整合法 JSON，无新全局字符硬帽或 OpenClaw 依赖。平台 diagnostic 脱敏占位不证明真实模型接收受损；需分别采集实际工具交付和展示/日志行为。
10. wrapper 输出文件拼接、后台进程回收和监控提示属于组件侧；以框架真实 Action/authorization/回执为准，不能把监控提示实现成框架自动取消。整提交同步，避免单文件混装。

## 8. 测试与剩余问题

主要相关回归命令：

```bash
PYTHONPATH=.:src:tests/harness OR_HARNESS_WM_PREDICTION_MODE=independent /usr/bin/python3 -m unittest \
  tests.harness.test_solving_recall tests.harness.test_planning_lifecycle \
  tests.harness.test_native_workflow tests.harness.test_selector tests.harness.test_vector_recall \
  tests.harness.test_task_check tests.harness.test_induction_material tests.harness.test_hplus_binary \
  tests.harness.test_candidate_execution tests.harness.test_candidate_host_interrupt \
  tests.harness.test_candidate_retry_history tests.harness.test_c_candidate_window \
  tests.harness.test_budget_stop tests.harness.test_joint_json_schema \
  tests.harness.test_documented_result_keys tests.harness.test_runtime_skill -q
```

结果：305 项，304 通过、1 跳过。跳过的是需要额外指定独立安装解释器 `OR_RUNTIME_TEST_PYTHON` 的可选安装包生命周期测试；原生隔离数据库与真实 CLI 流程已执行。旧 BinaryProvider fixture 只生成独立协议，故该命令使用 independent；专项联合模式测试自行设置 joint，未更改产品默认值。

另外运行 `test_stage_e_history_retrieval` 的 TestUnifiedRetrieval、TestGHistoryEvidence、TestCHistoryEvidence、TestRHistoryEvidence、TestProviderBudget 共 35 项：33 通过，2 项既有失败保留原断言：

- `TestCHistoryEvidence.test_scope_mismatch_is_unavailable_and_not_relabelled`：unavailable 计数断言 1，实际 0。
- `TestProviderBudget.test_selectors_keep_ten_and_shared_budget_keeps_every_fitting_case`：原材料完整保留断言失败。

这两项在导出的原始 `1f7eb57` 上同样失败，未修改相关 WM 实现或放宽断言来处理。本轮如实列为基线已有问题，后续独立决定是否修复。

跨进程模拟流程运行：

```bash
PYTHONPATH=.:src:tests/harness OR_HARNESS_WM_PREDICTION_MODE=independent /usr/bin/python3 -m unittest \
  tests.harness.test_end_to_end_cli.TestEndToEndCLI.test_normal_scored_cli_single_and_multiple_candidates -q
PYTHONPATH=src /usr/bin/python3 docs/validation/examples/_check_docs.py
```

跨进程 1 项（单/多候选两种子场景）通过，使用 127.0.0.1 固定响应模拟 WM；初次因沙箱禁止创建 socket 失败，解除该限制后通过，未使用真实 WM。文档命令、参数、13 个命令结果覆盖和链接检查通过。语法与 git diff 检查通过。

按最终唯一测试项计：341 项，338 通过、2 项上述基线失败、1 可选项跳过。不运行无关全量测试、benchmark 或正式建库。外部宿主、模型服务、平台传输和实验监控未联调，不能宣称已经生产验收。

## 9. 最终自审

没有新 View 类、并行记忆 Schema、数据库迁移、外部依赖、额外 Agent/LLM、新 Token 硬预算或全局配置重构；没有删除底层事实/版本/支撑链。线上 Recall 的完整正文和题面保留，内部 WM 材料有实际对照。管理能力保留并与常规流程分离，没有宣称文档是安全边界。唯一新增常规结束声明直接复用已有 finish_task 事实，不新增生命周期状态机。

已有两个用户未跟踪文件保持原样，不纳入提交。Review 使用统一本地 Git 提交，不推送远程 main。
