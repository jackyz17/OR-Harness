# OR-Harness Phase 1.2 条件历史分布送达

按 `999f003c4677bd3293c82fed3a3488c04a8a26e7` 对照。在 7 个 100K 压力回放、14 个候选上，42 个已匹配 Profile 的送达数从 **19 增至 42**。带满额证据的三组压力回放中，每个候选的 G/C/R 至少各送达 9/10，Paired Feedback 至少送达 11/12，三个完整战略知识正文全部保留。依据这次回放，P2 暂停。

[逐候选送达 CSV](wm_conditional_history_phase12_delivery_20261211.csv) · [测量、支持度与裁剪诊断 JSON](wm_conditional_history_phase12_metrics_20261211.json)

## 实现

| 文件 | 变化 | 新增 / 删除行 |
|---|---|---:|
| `src/or_harness/world_model/request_budget.py` | 将条件 Profile 纳入保留决策，按共享正文和受影响候选计算回退代价。完善匹配、送达、裁剪诊断，并让必需材料计量包含共享 Calibration 正文。 | 133 / 28 |
| `src/or_harness/world_model/strategy_prediction.py` | 将联合 Calibration 公共字段交给精确共享处理。单候选沿用原路径。 | 2 / 1 |
| `src/or_harness/world_model/provider.py` | 读取 tokenizer `Mapping` 结果中的 `input_ids`。 | 3 / 2 |
| `tests/harness/test_conditional_history_delivery.py` | 回归测试覆盖 Profile 保留、共享回退、稀疏和等价总体、Calibration 类型和内容、必需材料计量，以及 tokenizer 结果兼容。 | 180 / 0 |

P0 将 Global、Task State 和 Candidate Action 视为独立的已选材料。现有可移除背景和普通案例尾部先释放空间。极端压力下优先保留 G/C/R 基本覆盖及可行的完整知识正文，条件轴可回退到 Global，Global 保留至较晚阶段。相同共享正文在物理体积上只计一次，删除时同时考虑所覆盖的候选。最后一个引用释放后才回收正文。`request_size.material_delivery` 报告已选、已送达及裁掉的 Profile，并保留丢失条件、观测数、独立 Episode 数、各指标支持度和原因 `profile_trimmed_by_input_budget`。最终视图的轴引用、匹配条件和回退状态随之更新。

P1 对候选 Calibration 的顶层字段逐项比较完整 JSON 内容及类型。完全相同的整块继续放在公共视图中。部分相同时，在原有 `shared_history` 中保留一个公共正文，候选通过 `history_ref` 加上自身字段。差异 `conditional_g`、`conditional_g_selection`、样本数、时间范围、指标及口径说明均可按原值还原。共享前后逐候选 Calibration 的内容哈希一致。必要材料计量和知识保底检查包含共享正文，裁剪后对引用进行完整解析，未发现悬空引用。

实际本地 Transformers 5.17.0 的 Qwen tokenizer 默认返回 `BatchEncoding`。用同一段短对话独立渲染并编码得到 23 个 input IDs，基线 Provider 误把两个映射字段算作 2 tokens，修复后 Provider 得到 23。A/B 性能和材料对照对两版 tokenizer 统一显式请求 ID 列表，使计量兼容修复与材料效果可以分别核对。

用户指定的 100,000 有效输入预算通过现有 `OR_HARNESS_INPUT_BUDGET_TOKENS=100000` 生效。仓库默认值原为 105,000，代码保持该默认和现有覆盖机制。离线对照使用近期窗口 250、输出预留 12,288，沿用召回池 60、G/C/R 各 10、Pair 12。统计准入、分布计算、提示词、求解策略、预算配置及冻结实验运行模块沿用基线。

## 送达对照

A 为精确 `999f003` 源码。B 为同一源码加本轮补丁。实际运行使用 Build77 初始化副本，读取原题面、保存的 CIR/规格声明和原预算，在两组使用相同的固定候选。24 次完整 `plan-next` 覆盖 8 个原题以及单、双、三候选，各组读取相同快照。48 个候选中，42 个匹配三个 Profile，其余为低支持或未匹配条件。两组正常请求均满足预算，全部已选 Profile 送达。该运行的语义检索通道未启用，G/C/R 局部和战略知识无已选材料，不能用这组结果衡量这些材料的裁剪影响。

另有 17 个固定离线回放。其中 7 个 100K 压力样本包含对 Build77 冻结输入加压，以及来自 Phase 0.5 的合成满额 G/C/R、Pair、H+、知识夹具。加压文本只构造需求，所选 Profile 和原统计值取自各自已定的冻结材料。另覆盖同总体折叠、稀疏 solver 回退、极端 Global 回退、全部 Profile 无法容纳、必要正文超限及已有核心之外的不可约材料超限。

下表中每个斜线分隔的 Profile 数字对应一个候选。完整输入为本地真实 chat template IDs 与单列的 Schema allowance 之和。

| 100K 压力样本 | A Profile 送达 | B Profile 送达 | A → B 完整输入 tokens |
|---|---:|---:|---:|
| Build77 单候选 | 1 | 3 | 99,187 → 99,003 |
| Build77 双候选，不同 solver | 2/2 | 3/3 | 99,358 → 99,993 |
| Build77 三候选，不同 solver | 2/2/2 | 3/3/3 | 99,356 → 97,255 |
| Build77 双候选，相同 solver | 1/1 | 3/3 | 99,206 → 99,173 |
| 满额证据单候选 | 1 | 3 | 99,724 → 99,607 |
| 满额证据双候选 | 1/1 | 3/3 | 99,805 → 99,437 |
| 满额证据三候选 | 1/1/1 | 3/3/3 | 98,810 → 99,952 |

满额样本每个候选的 G/C/R 已选为 10/10/10。在 B 中，单候选送达 9/9/9，双候选各送达 10/9/10，三候选各送达 10/10/10。Pair 从每候选 12 条变成 12、11、11 条，H+ 和完整战略知识维持 1 条和 3 条。四个 Build77 加压样本的 Pair 最少 11 条，H+ 保留 4 条。甲乙两版每个保留 Profile 的 outcome、prediction、residual 和支持度均逐项与裁剪前比对，内容完全一致。CSV 列出 76 条前后候选记录，包括选中 Profile、轴送达状态和 G/C/R、Pair、H+、知识的可用 / 已选 / 送达计数。JSON 另附丢失的 Profile、条件、支持度和裁剪原因。

极端回放在 97,902 tokens 时合法保留 Global，Task State 与 Candidate Action 回退到 Global，诊断保留原两个条件的 12 和 47 个独立 Episode 支持。在更紧的 98,317 tokens 结果中，三个 Profile 都裁掉且逐一记录，剩余请求仍能发送。在两组超限夹具中，必需正文超限和不可约材料超限分别明确拒绝。两组全局与条件总体等价、以及 solver 不足样本的夹具仍沿用既有折叠或回退，分别与预算损失区分。

### Calibration 共享释放量

在同一个未裁剪请求中还原重复 Calibration，再与共享后的完整请求做差。字符包括所有候选引用和共享表正文的成本。tokens 来自 `/data/shared/models/Qwen/Qwen3.8-27B` 的本地真实 tokenizer，两个版本的 Schema allowance 在这项差值中相同。模型服务端 usage 另需在线核对。

| 固定 Build77 输入 | 消息 JSON 字符节省 | 完整 HTTP JSON 字符节省 | chat template token 节省 |
|---|---:|---:|---:|
| 双候选，Calibration 有差异 | 8,946 | 9,516 | 2,774 |
| 三候选，Calibration 有差异 | 17,993 | 19,149 | 5,579 |
| 双候选，Calibration 整块相同 | 0 | 0 | 0 |

## 性能

24 个相同固定规划请求按 A/B 各实际执行一次，用线性插值求 P50/P95。前置时间从 `plan-next` 调用到 Provider HTTP body 构造完成，扣除仅测量使用的裁剪前深拷贝时间。每个请求使用内存脚本化预测结果走既有 parser。原始执行、知识、归档、银行发布、远程 Embedding 和 WM 服务均没有为这次测量运行。请求投影与去重包含真实组装，计时不包含回答生成，阶段可以嵌套。

| 指标 | A P50 / P95 | B P50 / P95 |
|---|---:|---:|
| Context 组装 ms | 1,829.5 / 1,966.6 | 1,861.5 / 1,948.4 |
| 材料投影与去重 ms | 211.6 / 310.1 | 213.0 / 309.0 |
| 其中去重 ms | 10.1 / 12.4 | 10.9 / 12.6 |
| 预算检查与裁剪 ms | 413.7 / 478.7 | 405.7 / 457.7 |
| 完整预测前置 ms | 2,899.5 / 3,050.3 | 2,862.0 / 3,016.7 |
| tokenizer chat template 调用数 | 3 / 3 | 3 / 3 |
| tokenizer 直接 encode 调用数 | 18.5 / 24 | 18.5 / 24 |

七个压力回放的预算阶段 P50/P95 为 3,322.3/3,590.0ms → 2,744.5/3,387.9ms。chat template 调用次数 P50/P95 均为 10/11，个别联合请求因 P1 空间足够而减少完整计量轮次。这里的耗时用于同机离线比较。源码新增净 107 行，含测试总计新增 318 行、删除 31 行。

## 验证状态与交付

- 在隔离的 `999f003` 加补丁源码上通过 **173 项相关测试**，包括 6 项本轮新增测试。材料、预算、联合 Schema、Observation Points 和规划性能回归通过。`git diff --check` 和补丁在精确基线上的 `git apply --check` 均通过。
- 本地未取得 `wmcapture_accept_w5.zip` 所对应的未裁剪输入或同期 Build81 快照。报告中的 Build77 重组、固定压力回放和单元测试是三种离线证据。原抓包涉及的四个候选仍需从其原始 Context 或同期快照复测，服务端实际请求尚未验收。
- 本次通过独立 Git 提交交付。三处运行时文件与一份测试的 Diff 可直接应用于 `999f003`。
- 本地复现脚本为 `/tmp/or-phase12-EdtFJj/run_phase12.py` 和 `/tmp/or-phase12-EdtFJj/replay_phase12.py`。两组使用同一只读来源和相同请求序列。测量 JSON 记录脚本所导入的源码、输入快照、冻结输入文件及 tokenizer 文件的 SHA256。
