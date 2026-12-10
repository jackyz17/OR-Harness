# Phase 0.5：WM 材料传递及 Paired Feedback 验收

## 结论与边界

基线为远程 main `7dfb3750f1f6e9dc96b92c09997f976263df9d23`；交付前再次 fetch，远程未变化。改码前已归档该提交并冻结 36 个裁剪前样本，最终四组统一采用 JSON Schema 模式重放。原始样本文件 SHA256：`4ebe5b5bc72d3e36359383d87c7a09717a5393d1f1e91145d3c8954918a4c17f`。

- 已消除裁剪排序中的材料名称、路径和候选 ID 字典序；没有交换 G/C/R 固定优先级，也没有随机裁剪。
- Strategic Knowledge 在原 retrieval 列表内作为独立类别处理。预算可行时保留至少一条完整、已筛选的规则；不可行时明确报告，不截断正文。
- 发布保真和 provider 精简已分开：复用现有 `compact_feedback_pair()`，当前 `material_version=/1` 也执行安全投影。持久化版本不变，provider 块版本改为 `/2`，不逐行重复添加投影版本。
- 默认有效输入预算变为 105000；现有环境变量显式值仍优先。输出及思考配置未改，Provider 文件字节未改。
- 全请求 tokenizer 路径改为有界批次裁剪、末批缩小和最终完整计量；未匹配 tokenizer 时保留原保守估算，没有采用 0.76 系数。
- 本地 24 个压力样本的候选级中位数：C 6.5→8，Pair 1→9.5，G/R 各 10→8。最后一项是实际取舍，不能宣称所有材料均改善。
- 真实 Build77 的 12 条反馈整体约减少 5.9% chars；单行仅减少 30 chars。10 条真实 R 案例没有进一步缩小。没有实现或宣称 45%–55% 的真实数据压缩率。

**未调用真实 WM、远端 Embedding 或正式求解服务，未部署、未启动建库，也未修改原始库。** 本地计量为估算；实际 tokenizer、服务端容量及 Build81 请求验收未完成。不需要重新建库或迁移数据。本轮不实施 Phase 1。

完整汇总见 [metrics JSON](wm_material_delivery_phase05_metrics_20261211.json)，144 条逐样本结果见 [CSV](wm_material_delivery_phase05_samples_20261211.csv)。完整临时实验输入及日志在 `/tmp/or-phase05-0aog2_cy`，不提交原始反馈或长请求正文。

## 改造及证据链

| 文件/函数 | 原始问题 | 修改及证据 |
|---|---|---|
| `strategy/evidence_views.py:454` `compact_feedback_pair` | 旧压缩器会丢弃完整方法、条件和部分未知字段 | 增加明确的 provider 分支：完整复制后只替换精确重复项；不重新推断方法偏差 |
| `evidence_views.py:1003,1384` 两个 provider 入口 | 当前发布材料绕过单条投影；块内含重复体积诊断 | 发布路径保持原样；provider 路径实际执行紧凑投影，移出管理及自描述体积信息 |
| `world_model/request_budget.py:121,203` 去重与共享 | Pair 重复条件未共享；单候选缺少同等处理 | 扩展现有 `history_ref`，支持同角色的完整值及安全公共子对象；递归解析和回收共享 DAG |
| `request_budget.py:1023` `_trim_one` | 相同等级下按块名/候选名取舍；SK 随尾部删除 | 保留类内尾部排序，比较有效覆盖、局部保留比例和真实共享引用边际体积；稳定事实标识只作最后平局依据 |
| `request_budget.py:832` `_knowledge_floor` | 最相关知识可能比整个预算还大 | 测量必需材料加每条不同的已选完整规则，选择最相关的可行项；未额外请求模型 |
| `request_budget.py:1144,1281` 计量及送达报告 | 精确 tokenizer 可能每次删除都扫完整请求；不可发送请求仍显示送达 | 至多 8 条一个计量批次、末批前缀细化、最终完整检查；区分 retained 与 delivered，不可发送时 delivered=0 |
| `world_model/context.py:2723` | 默认仍为 100000 | 只改已有默认值为 105000 |
| `world_model/strategy_prediction.py:1142` | 单候选未统一应用共享处理 | 显示条数封顶后执行同一去重入口，再进入唯一全请求预算入口；联合路径幂等 |
| `world_model/history_retrieval.py:2322` | 少量潜在重复事件对象 | 与 Pair 复用同一个精确相等合并器；无进一步 R 投影重构 |
| `scripts/verify_wm_material_delivery.py` | 无固定配对的离线验收入口 | 生成样本、完整组装/计量、Pair/R 审计、四组比较；不访问模型服务 |
| README、6 个直接相关测试文件 | 默认值、表达形式及覆盖不符 | 部署说明；保留语义的断言替换；新增 21 项专项回归 |

真实路径为：

`published feedback → 既有选择 → PredictionContext → provider_paired_feedback → 单/联合请求 → 共享去重 → 全请求预算 → HttpChatProvider.budget_payload/_chat_body`。

测试通过真实 Context 和请求构造器覆盖单、双、三候选及 JSON Object/Schema，解析实际 HTTP body 的 user content，核对完整方法、12 条反馈、输出上限及诊断隔离；没有以单独压缩函数的输出替代路径验收。

## preserve_core 历史及逐字段处理

`fbf818d9ca39872788d51efab3d25c20224e2ebf`（2026-11-28，`Compact paired feedback material deterministically`）引入 `preserve_core`。该提交注释和测试明确防止再次压缩时丢失 `values_not_scored`、local links、完整方法步骤、记录原因、lower bounds 和可比条件。旧压缩器还可能根据文本差异添加 `minor_textual_difference`。

因此本轮没有直接取消 preserve_core：`for_publication=True` 仍走原保真路径，完成后只有 provider 调用执行新增的保守分支。未修改 `_publication_pair_fields`、`build_paired_feedback`、`publish_paired_feedback` 或 `observation_facts`。

| 内容 | 本轮处理 | 保留边界 |
|---|---|---|
| 完整 attribution | 仅当 assessment 整段与已有 reason/一条 note 精确相同，才换为现有局部引用；否则全文保留 | 不按 240 chars 截断；来源、不确定性、模型解释与事实不合并 |
| planned/actual 方法 | 同长度步骤表在确实节省体积时可表达为完整 actual 加逐步 planned 差异；完整重复步骤可共享 | 名称、差异步骤、真实 method_deviation 不变；不制造新的偏差判断，不限制到 3–4 步 |
| G 验收及归因重复项 | 完全相等且更小时引用另一已保留字段 | 不同 acceptance_rule 保留各自内容；不合并不同任务的审计引用 |
| 条件、策略、维度 scope | 同角色/路径、完整 JSON 内容和局部引用绑定相同才共享；完整对象不宜共享时尝试安全的字面子对象 | planned、actual、observed 角色不跨层混用；未知字段、null、bool/number 区别参与相等比较 |
| 风险事件 | 仅 `events` 与 `r_events`/`r_events_observation` 整对象精确相等时改为引用 | 未发生、未观测、不可评价、窗口、观测规则、预测概率、失败和修复事实均保留；formal technical outcome 仍独立 |
| `evidence_refs` | 本轮没有删除；仅随完全相等、绑定安全的父对象共享 | 不因字段名相同而共享来源；`#...` 指针绑定所属 Evaluation，无法证明相同则不共享 |
| Pair 根 `action_id` | 从 provider 视图移除这一管理绑定 | Evaluation、Prediction、Task、Execution 身份及 detail_ref 保留，原记录未改 |
| 块管理字段 | 移出 `provider_compaction`、selection/signature、publish/withheld 管理计数、used_chars/budget_chars；沿用此前移出 observation_facts/selection_meta 的做法 | selected/included/available、风险 legend、必要窗口及未知语义字段仍在；底层字段未删除 |

除明确的管理/诊断字段省略，没有新增自由文本摘要或任意字符截断。共享实体的角色/path 被记录在原 `shared_history` 中；所有实体及引用均计入预算，最后一次引用消失后递归回收。共享是否节省体积使用实际 JSON 序列化成本，包括实体字段路径及每个引用，而非固定压缩系数。

R 原投影已经没有直接携带原始 `observed_units/scored/unscored` 等全部审计结构；不能把此前已经移出的字段计作本轮收益。本地 10 个真实 R 投影逐条 SHA256 完全一致，块大小前后均为 31271 chars，case chars P50/P90=3086/3901，估算 text tokens=1029/1301。

## 裁剪和计量语义

保留原共享池、排序、条数及证据准入；不把不同 G/C/R 词表映射出的数字当作等价价值。各类别只能从原有有序列表尾部删除，SK 和 execution evidence 分别取各自尾部。普通材料之间先比较剩余不同历史事实覆盖和局部保留比例，再比较本次删除真正能释放的共享实体体积。没有 G/C/R 固定比例或 Pair 独立 token 硬顶。

noncore 和 attempt changes/comparison 仍较早裁剪；既有最后条目保护保留。SK 最后一份可行锚点优先保留；其他规则仍可裁剪，不将全部知识变成永久 core。没有可容纳完整规则时记录 `no_complete_rule_fits_remaining_mandatory_material`，超大规则移除原因是 `complete_rule_exceeds_feasible_input`。

额外回归先复现了“只含标量的非核心背景，比最后一条可行规则更晚删除”的边界；现已在同一入口修复。非核心列表仍逐条裁剪，剩余背景对象在关键证据之前移除，避免出现可行性检查成功却丢掉最后完整规则的情况。

字符软参考仍读入兼容诊断字段，但不再参与跨类别固定分配或按块体积施压。105k 全请求入口才决定是否开始裁剪。

原保守字符估算常数及计数口径未改：ASCII/3、CJK×1.2、其他非 ASCII×1，整体上取整；包括 system/user、JSON 转义、chat envelope 和 schema allowance。这仍不是模型真实 token 数。配置匹配的 tokenizer 后，最终实际消息/template 和独立 schema allowance 全量计量；中间字符缓存值明确标作估计，不作精确 token 声称。测试使用非线性的假 tokenizer 验证计量分支，不等于 Qwen tokenizer 验收。

精确计量按至多 8 次删除形成一个前缀批次，最后一个批次用少量前缀重放细化，再对最终完整 body 检查。8 是计算批次大小，不是任何材料的条数配额。每个不同已选规则增加一次可行性计量，未在每次普通删除时重新全量 tokenize。原增量字符缓存、批量 Embedding 和规划期限检查保留。

默认诊断保留标识/类别/候选、计数、原因、边际估算或计数依据、总预算和完整规则送达状态；`OR_HARNESS_WM_MATERIAL_DEBUG=1` 另含 grade、覆盖判据、名义/边际体积及释放的共享实体。默认不存请求正文。`request_size` 和 `request_diagnostics` 不进入模型输入。

`retained_count` 是最终组装对象中仍存在的数量；`delivered_count` 是可发送对象中的数量，**不是服务端接收凭证**。真正的 transport invocation 单独记录。SK 是 retrieval 的子集，不可把两者相加统计。库存空、语义通道故障、未召回和预算裁剪继续分别表示。

## 四组固定配对结果

36 个合成压力样本：4 个 family/problem_class × 1/2/3 候选 × ample/pressure/extreme；每视图 G/C/R 上限 10、Pair 12、检索尾部有 SK、含共享大事实。保留一个空材料样本、一个不可容纳规则样本、一个必需题面超限样本。混合相关等级、材料改名、候选重排另由专项测试覆盖。

- A：原投影 + 原裁剪 + 100000。
- B：新投影/共享 + **原裁剪与原计量循环** + 100000。
- C：与 B 相同，输入 105000。
- D：新投影/共享 + 新裁剪/计量 + 105000。

B/C 是只读临时源副本，断言其 `_trim_one` 和 `_enforce_full_request_budget` 与归档 A 的函数逐字相同。四组均采用 12288 输出上限、同一 JSON Schema 模式和原始输入；没有增加 WM 调用。所有 token 数均为 `labeled_conservative_estimate`，不是 observed_prompt_tokens。

下表送达中位数基于 **24 个压力请求的 48 个候选视图**；SK 丢失按请求计数。不可发送样本保留在分母，送达记 0。

| 压力样本指标 | A | B | C | D |
|---|---:|---:|---:|---:|
| G | 10 | 10 | 10 | 8 |
| C | 6.5 | 7 | 8 | 8 |
| R | 10 | 10 | 10 | 8 |
| Pair | 1 | 1 | 1 | 9.5 |
| SK | 0 | 0 | 0 | 3 |
| H+ settled examples | 1 | 1 | 1 | 1 |
| 有 SK 命中请求完全未送达 | 13/24 | 13/24 | 13/24 | 2/24 |
| 裁剪次数 P50/P90 | 24/109 | 21.5/103 | 15/101 | 13/69 |
| 估算输入 P50/P90 | 97336.5/99043 | 98787/99952 | 104057/104933 | 103325/104594 |

36 个完整样本均为 35 可发送、1 必需题面超限。全样本裁剪 P50/P90：A=19/67、B=4/64、C=0/62、D=0/43。全样本候选级 G/C/R 中位数 A=10/10/10，D=9/9/9；Pair A=1，D=11。

同机顺序执行 36 样本，组装累计秒数 A/B/C/D=2.087/2.073/2.102/2.044；裁剪及诊断累计=10.665/5.196/4.734/4.952。D 比 A 总计减少约 45%，但比 C 稍慢，主要多了覆盖/引用分析及 SK 可行性检查。未使用此小规模单次计时推断生产吞吐。最终重放逐一核对六个模块的实际 import 路径及 SHA，四组使用隔离的 Python 字节码缓存。

压力样本裁剪后 Pair 的**完整请求边际估算占用**中位数 A=22305.5、D=28157.5 tokens。总量增加源于送达更多不同候选视图/反馈，不可误说“每行压缩后总块只需几千 token”。本表不是每行独占体积之和。

剩余两个 SK 丢失请求分别为完整规则本身不可适配、必需题面超限；22 个其余压力请求没有 SK 全失。总体 2/24=8.3% 仍高于建议 5% 目标；全样本为 2/35=5.7%。没有为了改善比率删除这两例。G/R 压力中位数从 10 减至 8，是完整 Pair 和多个信号共同竞争有限预算的取舍，未达到“不明显减少 G/R 数量”的理想目标；需真实请求验证预测信息价值及准确度，不能仅凭数量保证效果。

## Paired Feedback 真实数据专项

只读使用用户提供 Build77 快照中导出的 **77 条已发布 Pair**，不是实验端报告的 Build81 52 条。原块 1284142 chars。下表使用同一原始 Pair 和前 12 条固定输入，实际序列化；不将块平均值冒充单行精确 token。

| 指标 | 基线 | 本轮 |
|---|---:|---:|
| 发布单行 chars P50/P90 | 9622/11084 | 保持不变 |
| provider 单行、共享前 chars P50/P90 | 9622/11084 | 9592/11054 |
| 同口径行文本估算 tokens P50/P90 | 3208/3696 | 3198/3686 |
| 12 行共享前 union chars | 119753 | 119150 |
| 12 行共享后 union chars，含公共实体一次 | 119753 | 112716 |
| 12 行在完整请求中的边际估算 tokens | 44365 | 41794 |
| Pair 共享实体数 | 0 | 9 |

12 行含公共体的总字符减少约 5.9%，边际估算 token 减少约 5.8%。当前真实行已在发布层表达了方法/风险引用；新的保守单行投影主要减少管理绑定，未强行摘要长 attribution。主要新增共享来自确实相同的策略、scope 及条件公共子对象。不同 Evaluation 的审计指针仍保持独立，不能为了压缩率强行共享完整条件。

另将已有冻结 Context 夹具与按原 selector 筛选的 12 条真实 Pair 组合，重建单/双/三候选：A→D 的 Pair 送达为 9→11、7→10、6→10；G/C/R 单候选均 9→9，双候选均 9→8，三候选 G=9→8、C/R=9→7；H+ 为 2→2、2→1、2→1。该输入没有 SK 命中，不能据此评价 SK 保障。它是**重建夹具，不是找回的生产请求**；全部可发送。原始 Context/Pair 未被修改。

专项结论：preserve_core 绕过安全 provider 投影的问题已修复；复用现有函数而非平行压缩体系；保留独立机制文本和方法差异；没有更改发布及动态校准；长期稳定性检查通过。真实收益有限，仍需 Build81 完整请求核验，不能把合成重复材料的收益推广到真实所有 Pair。

## 测试、范围和冻结语义

最终针对性结果：**134 项通过，0 失败、0 错误、0 跳过**。

- 21 项新测试：当前版本发布→provider→Context→共享→预算→HTTP body；单/双/三候选、两种输出模式；完整归因/方法/未知风险；共享条件差异及最后引用回收；字段改名、候选重排、混合 grade；SK 可行/不可行及背景挤占边界；完整计量批次；debug 隔离和不可发送零送达。
- 103 项既有材料/预算、反馈发布、Schema、增量预算契约。旧单候选 mock fixture 在其支持的 `independent` 模式执行；Schema 套件自行启用 joint。把这些旧 mock 强行切 joint 时的 3 处失败在归档基线同样存在，不据此改框架。
- 10 项批量检索/规划期限回归在 joint 模式通过。批量 Embedding、共享池排序及 WM 前超时保护保留。

实际使用 `/tmp/or_wm_test_runner.py`（unittest 包装器）记录逐项结果到 `final_new_joint.json/.log`（新增及批量检索，共 31 项）和 `final_legacy_and_contracts.json/.log`（103 项）。等价可复用命令：

```bash
env PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none OR_HARNESS_WM_PREDICTION_MODE=joint \
  python3 -m unittest -q tests.harness.test_wm_material_delivery_phase05 \
  tests.harness.test_batch_embedding_deadline.TestBatchRetrieval
env PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none OR_HARNESS_WM_PREDICTION_MODE=independent \
  python3 -m unittest -q tests.harness.test_wm_material_budget \
  tests.harness.test_paired_feedback_material tests.harness.test_history_feedback_budget \
  tests.harness.test_joint_json_schema tests.harness.test_planning_performance.TestIncrementalBudget
```

长期测试在隔离库模拟 50/100/200/500/1000 个 closed episode，实际使用既有 window/publish/read/select 链路：窗口始终 50；单行体积不会随累计历史持续增长；共享实体数量有界；重复投影幂等；没有递归嵌套；原始反馈及旧冻结 Context 不变；`induction_mode=frozen` 下新动态反馈可更新且知识库仍空。没有重写冻结适配器。

本基线尚无另一个完整冻结实验适配层的合并记录。本轮验证的是现有 frozen induction、不可变 Context 和动态反馈，未把这些局部验证称为新的执行事实隔离系统验收。

Provider、contracts、joint_schema、episode_closeout、embedding_index、planning_runtime、api、core/schema 和 SKILL 共 9 个文件与基线字节相同；两个世界模型 system prompt AST 相同。SHA256 在 metrics 中。G/C/R/H+/U、观测窗口、归纳、准入/检索排序、原始存储未改。静态 `py_compile` 与 `git diff --check` 通过；未运行无关全量测试或远端服务测试。

## 离线复用与部署验收

### 配置和计量

现有 `context._input_budget_chars()` 读取 `OR_HARNESS_INPUT_BUDGET_TOKENS`，显式值覆盖默认 105000；历史字符参考不再是输入 token 真实计量。最终 `request_size.budget.source/tokens` 可核实来源/值。若部署 wrapper 仍 export 100000，默认调整不会覆盖它，需在部署配置中明确调整现有值。

输出取 Provider 实际 `max_output_tokens`；CLI `--wm-max-tokens` 覆盖 `OR_WM_MAX_TOKENS`，未设置仍为原默认 8192。thinking 已包含在这个总生成预算内。本轮没有修改求解 Agent、Provider 思考开关或 output/timeout 默认。

105000 输入 + 12288 输出所需服务端总容量至少 **117288**。当前实际 `max_model_len` 未取得，不能假设仍为 262144。部署侧只读核验：

```bash
curl -sS 'http://<WM-host>:<port>/v1/models' | jq '.data[] | {id, max_model_len}'
python3 -c 'import json; c=json.load(open("/absolute/model/config.json")); print({k:c.get(k) for k in ("max_position_embeddings","rope_scaling")})'
```

接口未暴露容量时查看最终启动配置/启动日志；模型配置本身也不能代替 vLLM 最终值。不要粘贴凭证。无需重启或生成请求来核验这些配置。

匹配 tokenizer 的原有配置为 `OR_WM_TOKENIZER_PATH=/absolute/path/to/deployed-tokenizer`。须匹配模型 revision 和实际 chat template；加载只读、本地且不执行自定义代码。未配置时仍是估算。即使配置，本地 schema allowance 也不等于服务端 observed usage，最终须结合一条已授权真实请求的完整消息和服务端 usage 核对。

### 固定样本及四组入口

```bash
python3 scripts/verify_wm_material_delivery.py prepare --output /tmp/phase05-samples.json
env OR_WM_RESPONSE_FORMAT=json_schema python3 scripts/verify_wm_material_delivery.py run \
  --samples /tmp/phase05-samples.json --budget 105000 --max-output-tokens 12288 \
  --group D --output /tmp/phase05-D.json
# 取得实际容量后附加 --server-context-tokens <verified-max-model-len>。
# 不传 --budget 时使用现有环境配置/默认值；不自动发现服务器容量。
```

也接受 `{"samples":[{"sample_id":"...","context":<PredictionContext.to_dict>,"candidates":[<CandidateRef>]}]}`，或者带 `request` 的**裁剪/去重前材料**。不要将已经裁剪过的请求用作未裁剪基线。入口处理发布版本、Context、显示条数、共享、预算和 Provider body；不会调用 `predict()`。

重现 A 时，用 `git archive 7dfb3750f1f6e9dc96b92c09997f976263df9d23` 导出只读临时目录，并传 `--source-root`、`--budget 100000 --group A`。B/C 使用该归档的副本：覆盖本轮 evidence_views、history_retrieval、strategy_prediction；request_budget 仅替换从 `resolve_joint_material` 至 `_joint_delivery` 前的共享函数段，并将 `_refresh_material` 的回收条件从 `request.get("candidates")` 改为存在 `shared_history`。其余保持原样，断言 `_trim_one` 和 `_enforce_full_request_budget` 源函数与 A 相同。分别用 100000/105000 跑 B/C。这只是隔离目录内的消融重放，不是单文件部署方案；本次实际副本及源 SHA 已保留在临时产物/metrics 中。

```bash
python3 scripts/verify_wm_material_delivery.py compare \
  --groups /tmp/phase05-A.json /tmp/phase05-B.json /tmp/phase05-C.json /tmp/phase05-D.json \
  --output /tmp/phase05-comparison.json
python3 scripts/verify_wm_material_delivery.py audit-pairs \
  --samples /path/to/exported-published-pairs.json --output /tmp/pairs-audit.json
python3 scripts/verify_wm_material_delivery.py audit-r \
  --samples /path/to/exported-r-source-rows.json --output /tmp/r-audit.json
```

审计输出区分“行文本 token（不含引用体）”“块与公共实体并集”“完整请求剔除 Pair 后的边际差”；不把共享体摊薄后伪装为单条独立成本。提供 tokenizer 时使用相应计量，未提供则明确标作估算。

### Review 后同步与尚待验证

必须整提交同步并确认实际 import 路径及 metrics 中关键源码 SHA，不再手动只替换 strategy_prediction。没有数据迁移；旧发布材料/冻结 Context 继续读取。回滚使用本轮提交的反向提交即可，不需要回滚事实库。

部署后验收：实际输入来源=105000，实际输出上限及总容量兼容；匹配 tokenizer/template 与服务端 usage；每视图 G/C/R、Pair、H+ 选中→送达；有 SK 命中后的完整规则送达和不可行原因；共享体边际释放；裁剪时间与规划总时限。仍需用 Build81/后续冻结裁剪前 Context 验证真实压缩率、G/R 数量取舍及预测效果，不要求重新建库。

本地现有原始银行数据删除/未跟踪大文件属于开工前状态，未纳入本轮提交或回滚。
