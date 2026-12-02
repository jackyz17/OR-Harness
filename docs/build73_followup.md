# Build7.3 后续改造交付

基线：`cf56bf1`。本地分支：`build7.3-followup`。P0 为 `7f10850`，P1 为 `402f70a`，P2 随本报告提交。**未推送远程 main**，未修改外部实验机器或原有两个未跟踪文件。

## P0：确认并修复两个生产断点

原缺陷成立：`_observation_fact_row()` 不保存 digest、action、方法正文、执行状态及 implementation facts，而原 `local_attempt_changes()` 直接要求这些字段；旧夹具手填字段掩盖了问题。真实链路测试还发现第二处断点：展示用 pair selection 没有把内部 observation projection 带入 PredictionContext。

修复后的数据路径：

1. 真实 `plan-next → execute/action → check-task → record → close-episode` 发布既有精简 observation facts。
2. 开关启用时，`build_prediction_context()` 在现有 `paired_feedback` 内冻结**检索命中 episode** 的精简投影及发布时间；展示上限不会丢掉相邻项的合法观测。不从后来发布的材料补历史输入。
3. `local_attempt_changes()` 以已选 G/C/R case 的 execution ID 为种子，通过 episode action 顺序寻找直接相邻项。
4. 对种子/邻项做缓存的定点读取：由 `prediction_id` 获取原预测的 problem digest、bound action 和计划；由 `evaluation_id` 获取原始 Evaluation 的实际方法、状态和已有 correction facts。G/C/R 数值仍取冻结发布行，**不调用 live rederivation**。
5. 验证同 task/episode、同 problem digest、同 task-text digest、Evaluation 属于原 closeout、action 与 execution 的持久关联、真实非重叠顺序、发布时间和原记录时间。再验证执行仍存在，原预测/评价仍可解析，closeout 未归档；不满足就跳过。缺失中间执行不会跨越连接。
6. 只向本次 joint request 附加变化组；原因和继承状态保持 Unknown，不推断受控 solver 效应或成本优势。

代码：[上下文冻结](../src/or_harness/api.py)、[按需读取及变化视图](../src/or_harness/world_model/history_retrieval.py)。`same_task_comparisons()`、G/C/R 标签/校准、U、WM system prompt、CLI、表结构及默认开关均未修改。

没有新增数据库表/列、prev/next 字段、变化证据库或持久化变化正文，也没有把缺失的方法全文复制回 observation_facts。新增保留的是已存在精简投影在已存在 Context 容器中的必要冻结子集，不是零字节变化；关闭开关时不保留该子集。读取不写库、不增加 LLM 调用。视图仍要求活执行和原始关联记录，不延长证据寿命。复杂度是有界发布行索引、命中 episode 内 action 排序和邻项读取，没有全库扫描或全量两两比较。

[新增生产回归](../tests/harness/test_build73_changes_production.py) 不补齐投影缺失字段，验证正式生成的精简行经过真实检索进入后续 provider request；同时覆盖不同版本、不发布、未来、淘汰、原评价缺失/过晚、开关关闭、读取无写入和原观测不变。4 项测试在 `cf56bf1` 上为 **1 失败、2 错误、1 通过**，修复后全部通过。原有 6 项局部变化测试继续通过。

限制：原预测、原评价、合法 action 关联或活执行任何一项缺失，都不重建变化；自然 attempt 不能证明因果。测试中的执行和 provider 响应为确定性 fixture，不代表预测准确率。

## P1：逐文件保留与删减依据

保留 SKILL 和原七份核心 references 的名称及阅读位置，没有新增 planning/execution 文档。按渐进披露清理重复讲解，参考 [skill-creator](https://github.com/openai/skills/blob/main/skills/.system/skill-creator/SKILL.md)、[Agent Skills 规范](https://agentskills.io/specification)、[Harness engineering](https://openai.com/index/harness-engineering/) 和 [OpenClaw Skills](https://docs.openclaw.ai/tools/skills)。

| 文件 | 保留/改善 | 删除或迁移及冗余依据 |
|---|---|---|
| [SKILL](../SKILL.md) | 原生命周期、宿主 task 补 CIR、结构多样候选、拒绝字段、执行绑定、自检/G、record/close、真实 H+ review、同一记忆库 | 两幅重复流程图改成一行流程；自检/效用细节交给原对应 reference；无 CIR 的长运输例改用 modeling 完整例；宿主协议不再要求求解 Agent 阅读 |
| [commands](../references/commands.md) | 1–10 节集中命令字典、参数/结果/JSON、T/E/D/P/EX/J、预算及异常恢复；补入诊断表和实际用量例 | 不删高频查命令入口；替换 host/snapshot/developer 链接为包内操作说明；索引维护仍列为宿主维护命令，不交给普通求解流程 |
| [modeling](../references/modeling.md) | 原任务 → 完整 task/CIR 例 → 六键/域/线性门槛/证据与校验/health → 文件隔离 → 可选 GAMS 五块语法及 C1/C2 | 前置 CIR，消除先读候选模型的顺序误导；删重复 CIR 时机说明；内核部署细节迁至既有 build63 executor 文档；GAMS 例补上引用的 budget 声明，明确 model_coupling 仅诊断 |
| [self_check](../references/self_check.md) | base/enhanced、最低充分验证、failed/insufficient/script_error、同 EX 修检查与重规划分界、独立验证载荷；B018、0087、0312、脚本失败四例全部保留 | 只删少量重复导航和宿主内部描述。四例分别教单位、最优证据/冲突、同错模型和验证自身失败，不视为重复案例 |
| [strategy_outcome](../references/strategy_outcome.md) | 候选/预测读取、G/C/R/H+ 与 U、缺失项、用户权重/尺度、预算/停机/重试和正常绑定 | 算术推导/合成检查/旧权重审计迁至既有 unified U 文档；joint 内部协议归开发报告；宿主中断归档内部步骤归 host 文档。保留足够操作解释而非仅剩公式 |
| [episode_closeout](../references/episode_closeout.md) | 观测单位、terminal/unfinished、返回值、检查修订、完整 G 字段/枚举/JSON、归因来源与证据责任；当前 C/R 含义 | 校准/Brier/发布投影/历史 R 恢复/保留与修正实现迁至对应既有 G/R/C/history/snapshot 文档。未删 G0 与 Unknown、技术失败、参考冲突及不为标签重验的区别 |
| [world_model_contract](../references/world_model_contract.md) | 输入及来源、G/C/R/H+、预测与事实、inspect/audit、结构与语义适用性、degraded.reason、ContextExpired/history_released 恢复 | 删除重复的详细 G/C/R 教学，包内链接到原专门文档；provider 压缩/预算/去重/embedding 部署迁开发资料；不要求求解 Agent 重建正式索引或调整实验设置 |
| [induction](../references/induction.md) | 未来决策增量、同一知识基线、when/do/expect、稳定机制与实例区别；所有关键 review/提交字段、全部 result、publication/version/evidence/dry-run/pending；SIRL 固定费用数学案例及完整提交例 | 删除面向预测器的 cold-start 数值/输出指导，WM prompt 不变；合并重复 worked flows，保留不同结论的完整例；高级兼容接口、对照实验/基线保留细节归既有开发文档 |

两份活动文档中“第一决策包含后续重试”的旧文字均已改为：**planning completion → 下一 planning start 或任务结束**，包含当前候选内部检查/修复，排除后续独立候选和 planning。closeout 的旧 `/1` 测量配方移出运行时；历史 scope 只保留识别说明。正式 attempt 的 0/1 增量与 C corrective rounds 始终分开，未知不填零。未改 C 代码。

### 迁出文件与消费者盘点

盘点以 `git ls-files` 和全仓（含忽略目录中的 docs）引用搜索为基础。完整 32 文件原始体积及 24 项迁移映射见 [validation JSON](build73_followup_validation.json)。没有按文件名直接删掉未知资源。

| 原 reference | 开发资料位置/处理 |
|---|---|
| `host_operations.md` | [docs/world_model/host_operations.md](world_model/host_operations.md)：保留宿主 usage、implementation_facts/coverage、correction 协议；Agent 必需的诊断和少量 record 操作合入 commands |
| `concepts.md` | [docs/concepts.md](concepts.md)：研究概念退出运行时 |
| `snapshot_lifecycle.md` | [docs/world_model/snapshot_lifecycle.md](world_model/snapshot_lifecycle.md)：TTL/lease、备份、固定记忆复制、维护归开发；必要 Context 失效恢复在运行时保留 |
| `legacy_runtime_retirement.md/.json` | [docs/validation/legacy_runtime_retirement.md](validation/legacy_runtime_retirement.md) 及同名 JSON；审计报告不属于运行时 |

`references/examples/` 的 **19 个脚本全部迁到 `docs/validation/examples/`**，没有建立大 archive/legacy 目录：

| 文件 | 角色/消费者 |
|---|---|
| `_check_docs.py`、`_result_keys.py`、`_unwrap_prose.py` | 开发检查/结果元数据/排版工具；README、文档一致性和结果字段测试引用已更新 |
| `_workflow.py` | 多个开发例的 scripted/历史导入辅助；与调用者同目录，保留导入 |
| `unified_solving.py` | 当前 scored CLI 生命周期；README、`test_end_to_end_cli`、新隔离验收使用 |
| `end_to_end.py`、`capability_gain.py`、`capability_followup.py` | 当前生命周期的开发入口/包装，均运行通过 |
| `contract_roundtrip.py`、`no_catalog.py` | 契约往返/空库例；文档接口测试使用 |
| `prediction_context.py`、`strategy_outcome.py`、`g_signal.py` | 确定性预测输入/输出/G 示例，均运行通过 |
| `task_check.py`、`episode_closeout.py`、`linkage_attribution.py` | 检查、历史校准及关联审计；三处旧断言在基线复现后按当前契约修正，不修改业务逻辑 |
| `method_evidence.py`、`usage_accounting.py` | 方法证据/用量例，均运行通过 |
| `versioned_induction.py` | 明确标注为旧 checkout 的版本门槛审计，保留开发用途，不作为当前完整生命周期验收 |

所有依赖脚本位置的 `ROOT/parents`、同目录辅助导入、测试路径、README 和 tracked docs 的实际引用已处理。修复了迁移后的 runtime anchor；历史文档中已不存在的 capability_evolution 演示链接改为退役说明和当前例。没有改业务模块的导入。

仓库没有 `.github` CI 配置，也未发现 Skill 专用复制/部署脚本；`pyproject.toml` 打包安装 `src/or_harness` 和 `orx` 入口，未改打包接口。开发者文档可指向 runtime，8 份 runtime 文档无反向 docs/README/source/test/开发脚本依赖。

### 实际体积

字符为 `len(UTF-8 解码文本)`，行数为 `splitlines()`；**不是 tokens**。

| 文件 | 字符 Before → After | 行 Before → After |
|---|---:|---:|
| SKILL | 19,717 → 15,002 | 307 → 186 |
| commands | 24,576 → 29,271 | 300 → 346 |
| modeling | 19,032 → 18,807 | 261 → 268 |
| self_check | 18,496 → 18,328 | 147 → 145 |
| strategy_outcome | 37,235 → 24,692 | 473 → 272 |
| episode_closeout | 43,857 → 23,038 | 362 → 179 |
| world_model_contract | 31,526 → 17,831 | 329 → 150 |
| induction | 60,144 → 42,109 | 739 → 550 |
| 同一核心八文件 | 254,583 → 189,078 | 2,918 → 2,096 |
| 整个原 Skill/reference 包 | 491,224 → 189,078 | 7,543 → 2,096 |

运行时文件数 **32 → 8**。核心正文减少约 25.7%；含迁出开发资料的包字符减少约 61.5%。commands 增长来自补齐原 host 文档中的必要操作，不是回退为另一个宿主手册。略超建议字符范围的几处保留了完整契约/示例，没有按大小硬裁。

## P2：检查与运行时自包含验收

`AGENT_FACING_DOCS` 现在精确列出 SKILL + 七份 references，开发者 README/已迁文件不再冒充 runtime。原来漏掉 host 文档的错误通过明确部署边界消除。

`_check_skill_result_table()` 改用显式命令章节与 workflow stage 映射，验证实际提及的 `result.*` 顶层字段归属。当前覆盖 **13 命令、29 处命令/字段关系、92 个声明字段**；每个映射命令必须非空，总覆盖为空会失败。保留 required/conditional 的实际 CLI 校验；这不是通用 Markdown 解析器，也不声称验证任意 prose 中所有嵌套路径。

检查同时保留 CLI 命令/flag、Python 符号、frontmatter 和开发例存在性，并新增本地文件/标题锚点、JSON 语法、必要章节/互补案例、运行时越界链接与多余文件检查。新反例覆盖不存在/跨命令返回字段、空覆盖、失效文件/anchor、真实存在但在 docs 的目标、未知 flag、多余脚本、关键案例被删。

隔离目录 `/tmp/build73-followup-runtime-skill/` 只有实际 8 文件。另在 `/tmp/build73-followup-installed/` 从本仓库离线安装 Harness；CLI 进程清除 `PYTHONPATH/PYTHONHOME`，在 runtime 目录启动，并核查模块来自 `site-packages`。开发驱动位于开发环境，task/workspace 为授权临时资源，未装入 Skill。

隔离生命周期沿用当前 `unified_solving` 驱动：宿主先写无 CIR 的 task → 读取并补同文件 CIR/线性证据 → profile/recall → 多候选 joint plan → 真实 sandbox solve → 自检/G assessment → record → 写入已提交答案 → closeout → 读取 J/material → 提交真实 review → 查看 completed。第二任务还验证已发布知识的采用。两次 scripted WM 调用、两次正式执行、两份答案，正触发 review 已完成；未使用真实 WM。

### 语义核查

| 操作契约 | 保留位置/证据 |
|---|---|
| CIR、profile/recall | SKILL §1、modeling 完整例/域/linearity/health；真实 profile 接受完整例并识别 MILP |
| 候选多样性、plan-next/拒绝 | SKILL §2、strategy §1–3、commands §4；结构差异、无数量配额、未知历史不等于低适用性 |
| 执行绑定与正式求解边界 | SKILL §2–3、commands §5、strategy §5；不预求解重放，一次 selected P 只授权一次 attempt |
| base/enhanced、自检修复与重试 | SKILL §3b、self_check 全文和四例；同 EX 修检查、实质模型/实现变化重规划；遵守预算/重试，不为 G 标签重验 |
| G attribution | episode 的字段/枚举/JSON、commands check-task；当前 revision、不继承；Agent 不足 G0/外部丢失 Unknown/技术失败区别 |
| 实际用量与执行记录 | commands §6、strategy 预算、episode C；当前候选窗口、资源缺失/下界、formal attempts 与 corrective rounds 区别 |
| record/commit/close | SKILL §3–4、commands §6–7、episode；terminal、unfinished、最终检查修订及真实返回 |
| 旧知识使用及效用 | SKILL §4、induction existing-entry；entry@version、采用声明、实际 helped/neutral/unrelated/refuting、版本级管理 |
| H+ review 与合法提交 | SKILL §5、induction 必要章节/完整例、commands §8；六种 result、when/do/expect、basis、publication、version、preview/commit、pending 与 hypothesis_outcome |

### 实际测试命令与结果

以下均为本轮相关检查；日志和精确测量另存 [validation JSON](build73_followup_validation.json)。重复模式运行不合并成唯一测试数。

```bash
PYTHONPATH=src:tests/harness python -m unittest \
  tests.harness.test_build73_changes tests.harness.test_build73_changes_production \
  tests.harness.test_build73_joint tests.harness.test_build73_material \
  tests.harness.test_build73_anchors \
  tests.harness.test_stage_e_history_retrieval.TestPublishedObservationJoin -q
# 37 passed

PYTHONPATH=src:tests/harness OR_HARNESS_WM_PREDICTION_MODE=independent python -m unittest \
  tests.harness.test_stage_f_selfcheck_induction tests.harness.test_documented_result_keys -q
# 56 passed；旧 review fixture 采用其支持的 independent 模式

PYTHONPATH=src:tests/harness python -m unittest tests.harness.test_documented_result_keys -q
# 默认 joint：16 passed

PYTHONPATH=src:tests/harness \
OR_RUNTIME_TEST_PYTHON=/tmp/build73-followup-installed/bin/python python -m unittest \
  tests.harness.test_runtime_skill tests.harness.test_end_to_end_cli \
  tests.harness.test_world_model_contract.TestDocumentationMatchesCode -q
# 24 passed；含 7 项包/隔离验收、13 项 CLI、4 项文档接口

PYTHONPATH=src python docs/validation/examples/_check_docs.py
PYTHONPATH=src python docs/validation/examples/_check_docs.py \
  --runtime-root /tmp/build73-followup-runtime-skill
# 两处均通过

/data/home/zhanyiqi/miniforge3/envs/vllm/bin/python \
  /data/home/zhanyiqi/.codex/skills/.system/skill-creator/scripts/quick_validate.py .
# Skill is valid!
```

安装使用 `python -m venv --system-site-packages /tmp/build73-followup-installed` 和 `PIP_NO_INDEX=1 .../bin/python -m pip install --no-deps --no-build-isolation .`。旧 `run_review_eight_demo.py` 实验驱动及 `versioned_induction.py` 仅保留开发用途、检查存在性，未作为当前生命周期运行。14 个开发例分别以 `PYTHONPATH=src python docs/validation/examples/文件名.py` 运行；清单、退出状态及各日志在 JSON 中。仅本机 scripted HTTP 示例因本地 socket 限制使用经审批的执行环境。

基线复现：原 `test_stage_f_selfcheck_induction + test_documented_result_keys` 的 55 项在 `cf56bf1` 上已有 **7 失败、10 错误**，包括旧标题/文字、旧响应 fixture 和退役 capability bank；本轮对相关验证工具按当前契约适配。旧 `task_check`、`episode_closeout`、`linkage_attribution` 三例同样在基线失败，分别为旧 guidance 字串、缺 R/retries 版本后缀的 group key、错误认为正式 retry 不计量。只改断言/fixture，不恢复退役业务接口。

本轮最终列出的检查均通过。未跑完整实验套件、正式建库或真实 WM。静态/脚本化验收证明资源、接口及数据链路自包含，**不能证明真实能力较弱 Agent 已更好遵循文档或性能提升**；数值预测质量、真实部署表现仍未测量。

## 部署清单

建库机器需要已安装的 Harness/orx、授权任务资源和下列 Skill 文件：

```text
runtime-skill/
├── SKILL.md
└── references/
    ├── commands.md
    ├── modeling.md
    ├── strategy_outcome.md
    ├── self_check.md
    ├── episode_closeout.md
    ├── world_model_contract.md
    └── induction.md
```

README、docs（含本报告/JSON）、开发例、检查工具、测试及源码目录留编码机器。运行时文件仅在这八文件间链接，无 docs 依赖。部署时按此白名单复制；不要递归带入开发目录或缓存。仓库内没有需修改的 Skill 复制脚本；若外部脚本维护旧清单，应由宿主部署方更新为此清单，本轮没有访问或修改外部脚本。
