# Phase 1：WM 条件历史分布交付与离线验收

## 结论和基线

Phase 0.5 独立基线为 `a0699c5902257afeb97474bb130fa59888c8e5d7`，其父提交及开发前、交付前核对的远程 main 为 `7dfb3750f1f6e9dc96b92c09997f976263df9d23`。Phase 1 是其后的独立提交；两个阶段的收益不合并计算。未部署、未推送，也未启动正式建库。

已实现共享的 Outcome / matched Prediction / Residual 三类统计，沿实际发布、Context、请求去重、统一预算到 HTTP body 的路径交付。统计只提供历史描述，不校正 WM 输出，不改变 U。

本地工程检查完成，但以下验收仍有明确边界：

- 正常预算的 12 个固定请求保留全部已筛选材料；压力请求仍有少量 C / Pair 数量下降，未达到“任何预算下都不挤占”的理想结果。逐样本数据随附，未用更换样本或隐藏不可发送请求改善指标。
- 完整三 profile 摘要约 3.4K **估算** tokens，略高于 1–3K 工程参考；裁剪后 35 个可发送请求中位数为 1607。不能据此宣称 Qwen 的真实 token 占用已验收。
- 实际 plan-next 前置处理 P50 增加约 14 ms，发布 P50 增加约 7 ms；本地新增纯聚合约 5 ms。没有新增历史全库扫描或远程调用，但不能把本地合成库的时间当作生产性能承诺。
- 本仓库没有完整的严格长期检索冻结适配层。已验证当前冻结 Context、实验副本隔离、跨题合法反馈更新和长期库存不被统计写入；未宣称完整 Build81 冻结测试通过。
- 没有调用真实 WM、Embedding 或求解器；未进行预测质量实验或因果/反事实收益验证。不需要数据迁移或重新建库。

配套文件：[指标及源文件 SHA256](wm_conditional_history_phase1_metrics_20261211.json)、[144 行候选视图对照 CSV](wm_conditional_history_phase1_samples_20261211.csv)、[完整合成统计和三候选引用示例](wm_conditional_history_phase1_examples_20261211.json)。原始固定输入、完整测量结果和日志保留于 `/tmp/or-phase1-x4l74sfg`，没有提交原始记忆库或长请求正文。

## 实现位置及复用

| 文件及入口 | 本轮行为 |
|---|---|
| `world_model/conditional_history.py:64,125,185` | 复用版本化 G 标签、C 观测资格、solver 规范化及原分位数函数；对已加载的有界记录一次分组，同时生成三类统计 |
| `conditional_history.py:255,281,305` | 发布时复用已有 live Evaluation / Prediction 对及关闭窗口；一次批量索引查询读取原 Selection 的尺度、权重和候选身份，验证后计算 normalized C |
| `episode_closeout.py:4705,4943,6929` | 将派生摘要放入现有 calibration 发布对象，复用已有共同派生过程和发布时点；按模型过滤；策略版本不匹配时一并 withheld |
| `history_retrieval.py:1335` | 正常规划直接读已发布摘要；旧发布仅对已加载的 observation_facts 做一次轻量汇总，不按候选重复聚合、不查归档 |
| `context.py:2091,2184`、`conditions.py:298` | 完整统计总体不进入常规 calibration provider 视图；先过滤再复制，仅选择当前适用的少量 profiles |
| `conditional_history.py:372,390` | 两个条件轴匹配、支持与回退；相同总体及支持状态合并；provider 中将完全相同的各维度 support 记录分组，列明适用 metrics，数值不变 |
| `request_budget.py:150,747,1032,1266,1336` | 复用现有 history_ref、共享表及唯一总预算入口；按 profile 裁剪，记录生成/匹配/送达、引用和原因；最后引用删除后回收共享实体 |
| `request_meter.py:83` | 将 profiles / n_profiles_included 视为动态字段，保留增量计量与最终完整 body 检查 |
| `strategy_prediction.py:618` | 仅增加材料说明；主提示词 37768→38327 chars，5247→5311 个空白分词（+559 chars、+64 words），不改变输出契约 |
| `scripts/verify_conditional_history.py` | 固定材料对照和独立临时库的发布 / plan-next 离线验收入口，无真实外部调用 |
| `tests/harness/test_conditional_history.py` | 28 项数值、资格、时间、更新、共享、送达和预算回归 |
| `tests/harness/test_system_cost_window.py:25` | 给已有合成 Prediction 明确标记当前 execution_policy；保持原断言，修复夹具被旧默认政策隔离的问题，没有改运行政策 |

另纠正 `history_retrieval.py:843,983` 两处独立 Episode **计数元数据**：使用 `(task_id, episode_id)`，避免不同任务均叫 `E` 时被当作同一个 Episode。不改变 G/C 的数值、成本尺度或事件定义，专项夹具对此有断言。

未修改 Provider、contracts、planner、G/C/R 信号模块、execution_policy、joint_schema、API、core schema、Skill / Self-check；受保护文件的字节哈希见指标文件。未新增环境变量、统计表、索引、服务或复杂缓存；输入 105000、池 60、G/C/R 各 10、Pair 12、当前 calibration 默认 50 Episodes 均保持不变。批量 Embedding、规划总期限及预处理预算也未改。

## 数据总体、时间与资格

采用最小可行的同一近期总体：三类统计主要来自当前 calibration window 中、已关闭任务的合法评价。没有另做全量在线+归档先验，也没有把 Build81 前置报告中的全库数字混入本轮样本。

这些总体仍然分开：历史库、已关闭窗口、已发布 observation_facts、可用 Pair 池、相关性筛选的 12 条 Pair、共享检索池、每信号最多 10 个局部案例、预算后送达记录。新统计不从选中或裁剪后的案例反推全局基率。

正常路径：`calibration_window → _derive_window_evaluations（已有一次共同派生）→ g_samples（所有可读 Prediction 对，名称不表示仅 G 样本）→ from_evaluations → 已有 calibration 发布 → Context → 条件选择 → 共享/预算 → Provider body`。

- 三类统计标记 source、window、as_of、published_at 和 population。Outcome 使用合格真实值；Prediction / Residual 只使用 matched_observed_predictions。某维度实际值多于配对值时，另给 matched_outcome_mean，避免把不同样本均值直接解释为误差。
- 按模型身份精确过滤，执行政策复用既有政策版本隔离。校验 Prediction / Candidate / Evaluation 的 task、episode、prediction、模型身份及真实执行绑定。
- 已知预测、评价、关账、发布时点及已知观测结束时间不能晚于 cutoff；pending、明确未执行、identity mismatch、不可证明合法发布的来源不进入总体。缺失条件不与已知条件匹配。
- 候选去重键为 `(task, episode, prediction_id)`；重复在线/归档投影和同候选多次 Execute 不扩大候选观测数。Episode 计数为 `(task, episode)`，合法的无 Episode 与缺少身份键区分。
- G 只接收当前 faithful G 可归因标签。C 只接收当前 `remaining_to_candidate_end` 完整观测维度；lower bound 不能当完整值；未预测维度的真实值可进入 Outcome，不能进入预测/残差。R 分事件遵守当前 implementation / timeout window 与 environment 正式观测版本，unknown 不是 0。
- 原始绝对成本、四个维度、评价记录、观测窗口、预测/U 均不变。没有将发生 R 事件直接计为 retries。

旧版兼容：有时间证明的 `observation_facts/1` 可在已加载集合上做一次汇总，绝不使用选中 12 条替代。其历史配置窗口无法从旧块证明时标为 `limit:null`，报告实际 distinct Episodes；不猜测旧窗口为 50、不伪造历史顺序。缺少可用摘要及合法发布证明时明确 unavailable。下一次按当前原有发布入口正常发布，便产生带明确 50-Episode 窗口的新摘要。

## 条件、统计及共享表示

任务状态轴：`family+problem_class → problem_class → global`，至少 10 个独立 Episode。候选行动轴：预测时声明 solver interface → global，至少 5 个独立 Episode；两轴互补，不把 solver 当作任务状态的回退。阈值集中在 `conditional_history.py:25`，只是工程参考值。

每信号/维度分别报告 observation、matched 和独立 Episode 支持。一个条件 profile 中某维度稀疏时，该维度数值不输出，并标记回退到共享 global；全局稀疏值保留明确计数/支持状态。小样本不构造置信区间；分位数描述历史分布，不代表置信界。正例 Episode 支持单独列出，稀有风险只保留 global。solver profile 仅投影 C 与 implementation_failure，实际接口不是预先条件，也不宣称因果 solver 性能。

| 统计 | 内容 |
|---|---|
| Outcome G/R | 正负例数、真实率、候选观测数、独立 Episode 数 |
| Outcome C | Mean/P50/P90；retries 的零比例、至少一次比例和非零分布 |
| Prediction | matched 历史预测 Mean/P50/P90；支持达到 10 Episodes 的概率预测增加 P10 |
| Residual G/R | observed−predicted 均值和 Brier，分事件而非聚合成“失败率” |
| Residual 原始 C | 同量纲有符号均值、MAE；前三维另给 log(actual/predicted) 的 P10/P50/P90、正值覆盖和零值排除数量 |
| Residual retries | 加性误差及 MAE，禁止强行 log 变换 |
| normalized C | 只在找到并验证原 Selection 的完整候选身份、维度、尺度、归一权重和原得分后，在同一历史冻结尺度下映射 actual/predicted；报告尺度集合数和异质性，不用今天的尺度重写历史 |

profile_id 是模型/条件层级/条件内容的稳定标识；不同发布时间仍使用相同条件标识，具体内容由冻结 Context 和发布版本界定。同一候选总体和全部相应支持状态相同才合并 profile，不凭数值相同就认定相同总体。provider 只携带 global 和选中状态/行动 profile，不发送所有分组及原始 ID 列表。

多个候选复用既有 `shared_history` / `history_ref`。provider support 列表每项明确列出 `metrics` 及其共同计数、资格；可无损展开为内部的逐 metric 字典，无新的引用协议。原始/冻结发布对象保持逐 metric 字典且不原地修改。

保留旧 G 的少量均值/Brier 及旧 C 锚点/分位数字段：前者必须在新摘要被预算删除后仍可用，后者还用于已有尺度和覆盖刷新；R 旧实际接口总体也没有改为新声明接口总体。这些少量标量未强删，不以修改原有信号机制换取压缩。完整新 global profile 只共享一份；不存在每候选再拷贝全部统计总体的路径。

预算顺序沿用 Phase 0.5。新增条件 profile 与 attempt changes 优先于普通案例尾部裁剪，先删 solver / state，尽量保留紧凑 global；最后 global 的保护低于最后一条可容纳的完整知识规则。全部统计仍可删除，不是 protected core，没有独立 token 配额。全部删完时同时去除空统计头；原 G/C 标量仍在。必要题面超限时不可发送，delivered=0；不会通过增加请求、自动重试或扩大预算补送。

`request_size.material_delivery` 区分可用 profiles、匹配 profiles、实际保留/可发送 profiles、引用及裁剪原因。这是本地发送资格计数，不是服务端接收凭证。诊断字段不进入正常 HTTP user content。

实际新增英文说明（两种输出形式复用同一主提示词）：

> CONDITIONAL HISTORY: outcome_distribution describes actual historical outcomes; prediction_distribution describes matched past forecasts; residual_distribution uses observed minus predicted. Task-state and declared-action conditions are complementary axes. Read population, independent-episode support and fallbacks. Sparse groups and historically selected actions do not establish causal solver performance. Combine these summaries with the current problem, strategy, mechanism evidence and knowledge; never copy a mean or apply a fixed residual correction.

没有全面改写已有推演程序或添加统计教程。

## 示例和真实资料只读检查

示例 JSON 包含任务状态 profile、solver profile、未知条件回退 global 的完整选择结果，以及最终 JSON Schema HTTP body 中的三候选统计摘录。均来自人工独立 50-Episode 夹具，不冒充 Build81：

- `allocation+milp` 有 13 个独立 Episode，使用该最具体状态层；声明 highs 的行动层有 25 Episodes。
- 未知 family/class/solver 回退 global 并给出原因，不匹配实际接口 `actually-different-interface`。
- 三候选分别声明 highs、python、未知接口。global/state 在原共享表中各一份；各 solver 的单独使用 profile 可以内联，所有引用可解析。文件给出完整三类数值，不仅字段骨架。

另只读检查本地 Build77 旧发布文件：77 条候选观测、65 个独立 Episode，未进入新的 50-Episode 发布过程，不能将它称为 Build81 严格历史重建。有效 G=62，output_tokens=61，latency/tool_calls 各77，retries=65；各 R 事件有效数分别为 implementation=62、timeout=63、environment=67。不同维度样本数确有差异，没有补零。G 真实率 55/62；output_tokens 平均实际 43623.163934、平均有符号残差 +19537.918033；R environment 只有 1 个正例，不能据其总量足够就推断稳定规律。normalized C 在这个旧投影中无可验证原冻结尺度，因此未伪造数值。原始输入 SHA256 和完整聚合结果在 metrics JSON，读取前后哈希一致。

## 固定材料对照

复用 Phase 0.5 原始 36 个裁剪前样本，SHA256 `4ebe5b5bc72d3e36359383d87c7a09717a5393d1f1e91145d3c8954918a4c17f`。4 组 family/class × 1/2/3 候选 × ample/pressure/extreme；空材料、超大完整知识、必需题面超限三个边界都保留。同一个独立 50-Episode 发布夹具供两版本生成全局统计，不用选中的反馈作为总体。

单候选按既有 JSON Object，多候选明确使用 JSON Schema；两组模式完全相同。输出预留 12288，与有效输入 105000 分开。记录实际 provider body（messages/template/schema）；匹配 tokenizer 不可用，表中所有 tokens 都是 `labeled_conservative_estimate`，未将估计系数当实测。

| 全样本指标 | Phase 0.5 | Phase 1 |
|---|---:|---:|
| 请求 / 候选视图 | 36 / 72 | 36 / 72 |
| 可发送请求 | 35 | 35 |
| 可发送输入估算 P50/P90/P95 | 103718 / 104125 / 104199 | 102263 / 104812 / 104912 |
| 统计边际估算 P50/P90/P95（35 个可发送请求） | 0 / 0 / 0 | 1607 / 3423 / 3423 |
| 裁剪条目轮数 P50/P90/P95 | 0 / 43 / 70 | 3.5 / 47 / 77 |
| 组装秒 P50/P90/P95 | .058439 / .097058 / .106647 | .072917 / .113201 / .115012 |
| 裁剪/诊断秒 P50/P90/P95 | .032600 / .317392 / .440504 | .093825 / .341976 / .477528 |

新增统计边际值是完整 body 有/无该块之差，含共享实体只计一次；不含新主提示词本身的额外体积。输入中位数下降源于裁剪后的离散取舍，不能解释为统计增加后请求反而天然更小。不可发送样本不进入 token 中位数，仍进入所有请求送达分母、记录为 0 送达。

下表是候选视图的送达合计；每组 12 请求 / 24 视图。selected 数始终相同：ample 各 G/C/R=230、Pair=276、SK=69（含空样本），其他组分别 240/288/72。

| 预算组 | G | C | R | Pair | SK | 新 profiles |
|---|---:|---:|---:|---:|---:|---:|
| ample：0.5→1 | 230→230 | 230→230 | 230→230 | 276→276 | 69→69 | 0→72 |
| pressure：0.5→1 | 225→224 | 219→216 | 225→218 | 265→257 | 63→63 | 0→32 |
| extreme：0.5→1 | 113→110 | 113→104 | 113→110 | 137→126 | 46→46 | 0→21 |

预算充足时每个匹配视图的三类统计全部送达；压力/极限的 profile 中位数均为 1。其余非 global 条件被明确裁剪而非静默解释为不存在历史。24 个压力请求 SK 全失仍为 2/24：一例完整规则不可适配，一例题面本身超限，没有新增 SK 全失请求。

压力条件下，C 合计下降 12/332，Pair 下降 19/402；中位数分别 7.5→7.5、9.5→9（两组压力合并）。这是仍需 Review 的有限预算取舍，不能宣称 C/Pair 数量毫无损失。没有通过更改既有条数上限或牺牲完整题面/知识正文修饰结果。

## 性能和更新隔离

独立临时库导入相同 50 个合成已评价 Episode，实际调用 republish_calibration 20 次和三候选 plan-next 20 次。Provider 是本地脚本响应，每题 1 次，不访问网络；前置耗时截止调用它之前，不混入 WM 推理。两组顺序运行，包含冷首样本；P90/P95 用 nearest-rank，P50 用 median。

| 本地秒，P50 / P90 / P95 | Phase 0.5 | Phase 1 |
|---|---|---|
| plan-next 前置总耗时 | .096700 / .104735 / .109293 | .110783 / .117326 / .122055 |
| 发布总耗时 | .104429 / .109893 / .112397 | .111576 / .119020 / .129993 |
| 发布内新增统计聚合 | 0 / 0 / 0 | .005228 / .006262 / .006630 |
| 历史读取/投影 stage | .002174 / .002363 / .002484 | .002861 / .003214 / .003237 |
| 材料组装 stage（含序列化/去重） | .029365 / .031416 / .033159 | .033586 / .035342 / .037442 |
| 统一计量/裁剪 stage | .007650 / .008247 / .008624 | .008736 / .009227 / .009374 |
| Context 持久化 | .017689 / .020338 / .020407 | .021228 / .023084 / .023379 |

阶段可以嵌套，不能简单相加。SQL 读计数两组均为 plan-next 395、publish 506 次/次；Python SELECT execute/fetch 耗时的 P50/P90/P95 见指标 JSON，未声称包括 SQLite 内部工作或 iterator-fetch 全耗时。统计原冻结尺度批读在存在 decision_action_id 时至多每 400 个 decision 一次索引查询；50-Episode runtime 夹具没有原 Selection 尺度，额外查询及 normalized C 由另一 20 样本测试覆盖，不能把这组性能称为完整归一化生产最坏值。

固定材料重放使用旧发布兼容入口，新增内存聚合 P50/P90/P95 约 .0055/.0061/.0062 秒量级；正常已发布摘要规划路径不重新聚合。真实关账中新增代码复用同一个发布入口；未单独测生产完整关账或归纳链路，不把它们说成零开销。

原有共同派生、原始反馈发布和窗口未重做。主要额外耗时来自小型摘要的复制、Context 写入、序列化和统一裁剪分析；没有把重计算转移为额外模型请求。20 次 planning 每次的统计生成/引用均断言非空，避免只测没有材料的空路径。完整体积/时序/源模块 import 路径与 SHA 随指标保留。

更新测试确认：

1. A 的 pending 结果不影响 B；已存储但未合法发布的评价也不影响 B。
2. 既有发布入口完成后，B 的统计从 20→21；旧 Context 的完整对象和另一副本仍为 20。
3. 摘要不包含新增 task / prediction / execution 的原始 ID，不成为新增案例的旁路；两个副本长期 Execution Evidence=0、Strategic Knowledge=0。
4. 累计历史 50/100/200/500/1000 时，每次新统计仍恰为 50 个窗口 Episode；重复发布不重复计数、摘要体积有界，无递归嵌套。
5. 这些证据是当前 API 的冻结/隔离兼容性；原 main 缺少完整长期检索严格冻结适配，未用“空长期库”冒充有 Build81 长期证据的严格冻结验收。

## 测试和已知旧失败

最终新专项 **28/28 通过**，批量检索/期限 **10/10 通过**。连同材料、预算、Pair、Schema、增量计量、成本尺度和已有检索检查，共涉及 257 个独立用例；在各自支持的模式下 251 通过，旧历史检索套件仍有 5 failure / 1 error，全部在归档 Phase 0.5 基线相同复现。没有把它们删除、skip 或放宽断言。

旧失败：`TestCFourDimensionContract.test_new_prediction_accepts_only_the_four_active_dimensions` 仍断言 `wm-c-predict/4`，当前正式契约已为 `/6`；另五处 scope/attribution/observation-join 夹具依赖旧范围/政策，分别为 `TestCHistoryEvidence.test_scope_mismatch_is_unavailable_and_not_relabelled`、`TestCostComparabilityDeductions.test_scope_mismatch_stays_the_only_hard_exclusion`、`TestEvidenceAttribution.test_cost_window_is_one_reference_with_covers_ids`、`TestPublishedObservationJoin.test_omitted_pairs_join_all_signals_and_keep_case_and_request_caps`、`test_retired_publication_budget_changes_neither_pairs_nor_global_population`。完整名称见 metrics，不在本轮更改运行政策来迎合这些旧夹具。

批量检索旧 mock 必须在 joint 模式运行；强行 independent 的两处失败经正确模式复跑通过。常规旧单候选 mock 在 independent 模式运行；Schema 自行启用 joint。实际命令：

```bash
env PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none OR_HARNESS_WM_PREDICTION_MODE=joint \
  python3 -m unittest -q tests.harness.test_conditional_history \
  tests.harness.test_batch_embedding_deadline.TestBatchRetrieval
env PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none OR_HARNESS_WM_PREDICTION_MODE=independent \
  python3 -m unittest -q tests.harness.test_wm_material_delivery_phase05 \
  tests.harness.test_wm_material_budget tests.harness.test_paired_feedback_material \
  tests.harness.test_joint_json_schema tests.harness.test_history_feedback_budget \
  tests.harness.test_planning_performance.TestIncrementalBudget \
  tests.harness.test_system_cost_window.TestVersionIsolation tests.harness.test_c_aggregation_weights
```

本地用 `/tmp/or_wm_test_runner.py` 包装同一 unittest loader，保存逐项 JSON/log；额外整个 `test_stage_e_history_retrieval` 在本轮和 baseline 各执行 61 项核对上述旧失败。最终新测试在 `final_new_tests.json`，批量结果在 `final_joint_batch.json` 的对应 10 项，其他相关检查在 `related_regression.json`，基线在 `baseline_stage_e.json`。完成 py_compile、diff whitespace 和 JSON/CSV 静态完整性检查。

## 服务器离线验收及回滚

先整体同步两个独立提交，在单独测试副本中验证，不手换某一个文件，不部署到当前建库流程。保留原始快照只读。输入 default 105000，显式 `OR_HARNESS_INPUT_BUDGET_TOKENS` 仍可覆盖；本轮不引入新的配置覆盖机制。

冻结样本生成沿用 Phase 0.5 `verify_wm_material_delivery.py prepare`；本轮 material 接受原样本及独立发布反馈，runtime 接受同一已冻结的 Prediction / Evaluation / registry 文件（`predictions`、`evaluations`、`window` 三个数组）。当前本机三份输入和 SHA 在 metrics，服务器可复制这三份合成输入作一致性检查，或使用其自己事先脱敏冻结、时间可证明的合法资料。不要用最终全库冒充过去时点。

```bash
# 保留 Phase 0.5 源副本；两个版本使用同一输入及输出配置。
git archive a0699c5902257afeb97474bb130fa59888c8e5d7 --output=/tmp/phase05-source.tar
mkdir -p /tmp/phase05-source
tar -xf /tmp/phase05-source.tar -C /tmp/phase05-source

python3 scripts/verify_conditional_history.py material \
  --source-root /tmp/phase05-source --samples /tmp/phase1-input/samples.json \
  --feedback /tmp/phase1-input/window_feedback.json --as-of 1000 \
  --response-format json_schema --group phase05 --output /tmp/phase05-material.json
python3 scripts/verify_conditional_history.py material \
  --source-root "$PWD" --samples /tmp/phase1-input/samples.json \
  --feedback /tmp/phase1-input/window_feedback.json --as-of 1000 \
  --response-format json_schema --group phase1 --output /tmp/phase1-material.json
python3 scripts/verify_conditional_history.py runtime \
  --source-root /tmp/phase05-source --samples /tmp/phase1-input/runtime_samples.json \
  --repetitions 20 --group phase05 --output /tmp/phase05-runtime.json
python3 scripts/verify_conditional_history.py runtime \
  --source-root "$PWD" --samples /tmp/phase1-input/runtime_samples.json \
  --repetitions 20 --group phase1 --output /tmp/phase1-runtime.json
```

上面的 cutoff=1000 仅用于附带合成资料。真实冻结发布必须传其实际合法 cutoff；当前脚本 material 是冻结已选材料的组装重放，不冒充完整历史 Context 恢复。runtime 只写自动删除的临时库，使用本地脚本 Provider，不接真实 WM。

部署计量前读取并核对实际 vLLM max_model_len、模型 config/tokenizer 和最终 CLI 输出上限。可在 material 命令加 `--max-output-tokens <实际值> --server-context-tokens <已核验容量>`；105000+12288 至少需 117288 tokens，上下文容量未证实则不能宣称兼容。匹配的本地 tokenizer 使用已有 `OR_WM_TOKENIZER_PATH`，没有配置仍明确为估算；schema allowance 仍须与服务端实际 usage 交叉核验。脚本只做离线计量和配置检查，不做生成调用。

首次新摘要随既有正常发布产生；不需要修改原始事实、迁移数据库、重建长期索引或重新建库。仅在测试副本使用已有发布入口验证，不能为生成摘要直接启动正式建库。

回滚运行源码到 Phase 0.5 独立提交即可；旧代码忽略新增派生字段，下一次旧版正常发布自然替换派生摘要。不要改写原始快照或用 `git reset --hard` 处理含有其他未提交改动的工作区。真正上线回滚应在独立 checkout 中完成。

尚待服务器验收：Build81 合法冻结资料上的真实 tokenizer 体积与覆盖、完整严格长期冻结/跨题动态反馈边界、含原 Selection 冻结尺度的完整关账性能，以及工程 Review 后少量时间一致的 WM 预测实验。本次没有用合成预测、被选择的实际样本或前置查证增益声称新的 WM 准确度或候选排序收益。
