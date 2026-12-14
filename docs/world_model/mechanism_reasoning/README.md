# C：Mechanism-centric Counterfactual Reasoning 审查报告

本轮在当前项目内的 `feature/wm-mechanism-reasoning` 分支完成，本地提交后等待 Review。起点为 `b125854ef8274bb0faa96b40aed1d84719b526ac`，包含 Replay 组件及正式 WM 提示词 B 基线 `7263ac1189f44f4024e4348bb7d0e49d39ef18bd`；开始前已 fetch 核对远端 main 仍为 B。没有合并或推送 main。

## 根因判断与改动

B 已有反事实角色、局部数学许可和停止条件，但 C 仍要求完整四步推演，R 另有四步顺序；G、联合层重复要求分析前提、机制及历史，输出规则还有 “read first”。这些措辞可能使模型在一个信号上深挖后才转向其他信号，不能据此断言其全部真实 reasoning 都按该顺序执行。

正式框架只修改 `src/or_harness/world_model/strategy_prediction.py` 的两个提示词赋值：

| 位置 | B | C |
|---|---|---|
| 角色/COUNTERFACTUAL REASONING | 识别前提、追踪后果，再限制求解深度 | 明确作用于 internal reasoning 和 final output；共同设置 → 候选机制 → 每候选 G/C/R/H+ 初步覆盖 → 按预测信息价值深化 → 合并完成 |
| G 局部指导 | 逐项追踪决定性前提 | 用表示忠实性、归约、算法适用/保证、Agent 能力和验证充分性形成预测，不要求先获得答案；保留重要前提的局部推导 |
| COST REASONING | 完整的有序四步 | 从共享机制重建 Work / Resources / Paths / Cross-check，作为深化维度而非信号优先的独立流程 |
| IMPLEMENTATION R REASONING | 独立四步技术分析 | 使用共享机制中的缺陷机会，比较实际/计划工作及历史迁移条件，不完整模拟编码和调试 |
| JOINT COMPARISON | 重复展开机制、历史和信号边界 | 引用统一指导，要求每候选先覆盖；额外精力用于方法、接口、config、scope、reuse 差异 |
| 输出指导 | OUTPUT RULES (read first, follow strictly) | OUTPUT RULES；输出内容、必需字段及最终身份检查不变 |

核心新指令包括：

> Before deep refinement, cover G, C, R and H+ for EVERY candidate.

> Deepen uncertainties by expected predictive information gain.

> The thinking budget is an upper bound, not a target to exhaust.

共享机制映射不合并信号，也不预设同向变化。G 的忠实执行条件、C 的窗口和四维期望、R 的事件及条件、H+ 的二元判断与归纳机会均保持原定义。H+ 原有内部判断程序完整保留，统一指导明确它是局部深化，不是全局重新开始的独立推演。

C 仍保留：当前剩余工作及真实复用、资源数量化、正常/修复/返工/终止路径、期望值区别于中位数、历史总量不重复加返工、缺失不填0、数值锚点检查、不使用固定系数或强制下限。新增明确区分本次 WM thinking budget 与求解 Agent 的执行工作量，未修改任何预算值。

## 数学边界、历史利用和潜在冲突

允许结构判断、算法保证、变量域/不可行性分析、局部推导、sanity check、搜索空间和数值规模估计。具体计算应解决能改变预测的重要未知；未知充分解决后，继续枚举、计算最终目标或模拟搜索不构成新增预测证据。没有固定计算次数、步骤数、数学长度或各信号 thinking 配额，也没有把置信度与亲自解题绑定。

历史指导要求区分 strict、可迁移工作和背景参考；优先处理能改变判断的差异，不重算已有统计或逐案复述。证据不足时保留机制推演与局限，不回退为机械均值。原有历史资格、统计含义和校准边界没有改动。

已检查正式请求的 system/user 构造：`system_prompt_for_request()`、单/联合 builder、Provider 实际 HTTP body 和 `numerical_anchor_guidance`。User 中 “apply COST REASONING” 仍能指向保留的同名块，没有要求先独立穷尽 C。题面、method、check 中的求解指令被明确解释为 Agent 的预期工作。联合 array/keyed 的格式前缀完整保留，只要求返回前进行必要身份检查；全局指导避免反复检查已明确的输出规则。材料生成函数和 Replay 的可见性/标签/评估没有改动。

## 不变性证据

- 去掉上述两个可编辑提示词赋值后，整个 `strategy_prediction.py` 的源码 SHA256 与 B 完全相同：`3b2e2ee977b5b8ee3d77f25cced491b530a6e009c79da961473bda9b8914e6cc`。请求构造、解析、持久化、调用和 prompt_version 计算均未改变。
- 测试将正式输出字段、G 定义及观测条件、C 定义/范围、cost_basis、R 事件/校准/timeout 定义、全部 H+ 及历史校准文本逐段与保存的 B 文本精确比较。
- 联合 array/keyed 输出前缀与 B 完全相同，JSON Schema、候选身份和 parser 未改。三个实际 HTTP 路径均验证一轮一请求、合法预测、原 model/max_tokens/enable_thinking/2048 配置和正确的新 prompt_version。
- Replay 2×2 在单候选、联合 array、联合 keyed 三种协议下验证 User Prompt、候选及其余 Provider 字段不变，只有指定 system 和 thinking budget 改变；相同模拟输出的正式 U 完全相同且可计算。
- 不修改 Provider、G/C/R/H+ 契约、U、记忆、检索、材料选择、预算裁剪、Skill 或数据库。既有记忆库及冻结实验无迁移、重索引或重建要求。

## 长度、版本和完整交付

| System Prompt | A 字符 | B 字符 | C 字符 | C−B | B→C 估算 tokens |
|---|---:|---:|---:|---:|---:|
| 单候选 | 38445 | 38407 | 38295 | −112 | 12817 → 12779 |
| 联合 array | 41282 | 41248 | 40995 | −253 | 13764 → 13679 |
| 联合 keyed | 40692 | 40658 | 40405 | −253 | 13567 → 13483 |

以上 tokens 使用正式 `measure_text()` 的保守字符估算，**不是匹配 tokenizer 的实测，也不是完整 HTTP 请求或服务端 usage**。没有强制压缩比例；新增的广度优先指导由缩短局部有序程序、重复角色/比较和输出提醒抵消，总长度略降。

完整文本和审查差异均在本目录 `prompts/`：

- A：`b902001dbe8ab794ec39f00c777059be08a90a04`；B：`7263ac1189f44f4024e4348bb7d0e49d39ef18bd`。
- A/B/C 各有 `single.txt`、`joint-array.txt`、`joint-keyed.txt`，共9份可直接用于 Replay 的完整 System Prompt，文件保留实际字符串，不额外添加换行。
- `B-to-C.*.diff` 为三种实际提示词差异。
- `manifest.json` 保存每版源码标识/哈希、字符数、计量方法、原始文本 SHA256 和正式 `protocol:digest(prompt)`。正式 digest 对 JSON 编码字符串计算，不能拿纯文本 SHA256 直接代替 prompt_version。C 在生成时标为 working-tree，用源码哈希固定内容；本次 Git 提交及完整文本可用于长期重现。

在本次交付版本的仓库根目录重新提取：

```bash
PYTHONPATH=src python scripts/export_wm_reasoning_prompts.py --output /tmp/wm-prompts-abc
```

可加 `--tokenizer /local/matching/tokenizer` 做本地 System 文本计量，不下载模型、不访问 WM。脚本只解释旧提交里的字面量字符串并调用现有 dispatcher，不混合导入不同版本框架。已有完整文本不依赖历史 Git 对象即可用于 Replay。

## 验证结果

**156项直接相关测试全部通过**：第一组113项（27.166s）覆盖机制指导、正式单/联合请求、Schema/输出契约、C basis、原生 joint、R、Replay；第二组43项（0.459s）覆盖成本案例分级/候选选择、条件分布送达及材料预算。

```bash
PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none python -m unittest \
  tests.harness.test_wm_mechanism_reasoning \
  tests.harness.test_joint_json_schema tests.harness.test_joint_output_contract \
  tests.harness.test_build73_joint tests.harness.test_c_cost_basis \
  tests.harness.test_r_prediction_reasoning.TestRiskReasoningPrompt.test_complexity_scope_and_probability_policy_reach_the_actual_provider \
  tests.harness.test_r_prediction_reasoning.TestRiskReasoningPrompt.test_synthetic_search_size_is_a_bound_not_a_runtime_label \
  wm_replay.tests.test_replay -q

PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none python -m unittest \
  tests.harness.test_cost_history_phase1 tests.harness.test_conditional_history_delivery \
  tests.harness.test_wm_material_budget -q
```

旧的 whole-prompt 哈希/长句断言改为已导出的版本哈希、稳定定义段对照和实际请求检查。C 的断言转向保留的重建维度。R 测试将 mock 接到当前 `deadline_http.read_url`，避免旧 urlopen mock 在期限传输进程中失效；校验当前 host-candidate timeout 语义，没有修改生产传输。

一次初始运行还触发同文件中不属于本轮 WM 范围的 `test_agent_guidance_reuses_evidence_without_extra_cross_task_notes`：它要求当前 Skill 已不存在的旧英文句子。该项单独报告，未改 Skill 或其断言，也未将其计入156项通过结果。

另外对本机已有4份真实 keyed 抓包准备了16个 B/C × 2048/4096 变体：User Prompt、候选和非指定字段不变；9个历史回答候选仍通过原生 parser。见 `captured_request_checks.json`。这是**离线请求准备及旧回答解析**，不是 C 的在线生成或质量验收，没有真实标签可用于判断优劣。

## 后续 Replay 与未验证事项

`replay_keyed.example.json` 是已知 keyed 抓包的四组配置。仅在审查通过并由实验 Agent 配好端点、独立输出目录后使用：

```bash
python -m wm_replay dry-run --config docs/world_model/mechanism_reasoning/replay_keyed.example.json
```

single/array 需要使用各自同协议的完整 prompt 文件，不能对混合协议样本套用同一个 keyed 前缀。带真实 G/C/R 标签的对照使用已有 reconstructed Replay，在相同资产、cutoff、合法材料和候选条件下一次构建控制 User Prompt，再比较四组；本轮不更改其可见性、标签绑定或评估实现。共同控制请求应为较长的 B System 留出空间；若某组超限，应重新准备所有组共用的合法控制请求，不能分别裁剪、增加某组预算或静默发送。当前无标签抓包只能评估输出/效率与推理内容，不能评价预测准确率。

指导层面已转向共享机制，先建立四信号基本覆盖，提供不完整求解的正向路径并保留必要数学能力；不把这些静态检查视为模型实际遵守的证明。模型仍可能机械列阶段、耗尽预算或偏重某个信号，H+ 的详细局部程序也需要在真实 reasoning 中观察是否造成重复。后续应对照推理信息价值和 G/C/R 指标，不能仅以 thinking token 下降判定成功。

本轮没有真实 WM/Embedding 调用、求解 Agent 调用、重新建库或正式实验启动，也未验证新提示词的准确性提升或真正提前停止效果。
