# Phase 1.1：长期数值事实与近期校准分离

实施日期：2026-12-11（Asia/Shanghai）。基线：`fdc4e7fe502b5b6d89186f85afda2ab2c38429b6`；Phase 0.5：`a0699c5902257afeb97474bb130fa59888c8e5d7`。本报告的测试均离线进行，没有调用真实 WM、远程 Embedding 或优化求解器，没有运行建库。

## 1. 结果和边界

- 框架 `DEFAULT_CALIBRATION_WINDOW=250`，仍由 `OR_CALIBRATION_WINDOW` 覆盖。环境中遗留的 `50` 仍会生效；已经发布的窗口也不会因修改环境自动重算。状态命令分别报告默认值、环境值、当前有效值、已经发布值和实际恢复数量。
- 长期分布来自持久化 `wm_observation_points`，独立于近期校准、12 条 Paired Feedback、60 条召回池和各 10 条 G/C/R 展示限制。默认输入预算仍为 105,000；没有新增预算或实验开关。
- 1A/1B/1C 共用一份候选级数值事实。保留原值和资格，复用 Phase 1 的精确统计、支持阈值和条件轴；不保存三份重复样本，不从旧分位数推算新分位数。
- 长期摘要持久化在既有 `meta`；正常 `plan-next` 只读摘要，不扫描数值点、历史评价或归档，不执行回填，不用近期窗口冒充长期分布。缺少初始化、待修订、版本不一致或未来发布均有独立诊断。
- 正常结算复用同一 publish-scoped evaluation derivation，将新增或变化的事实幂等更新；点发生变化时对轻量点精确重新分组一次。点未变化时复用摘要。近期窗口之外的新关账或合法修订只定位相关 Episode，不重新派生全部历史 Evaluation。
- 归档及正常 Evidence eviction 前保存仍缺失的数值事实；正常保留期结束不撤销事实。已存在点不因原始明细过期而回到旧值。真正的撤销使点不再有效；可合法恢复时重新启用。
- `conditional-history --backfill` 从在线、现有归档及 Closeout Registry 一次性初始化，并只补回当前近期窗口缺少的 Prediction/Evaluation 明细。无需重解历史任务，无需重新建库。不能恢复的来源、时间、身份和资格会报告，不能保证已经丢失的历史能够还原。
- Build81 未提供。本地确定性夹具、真实 Build77 在线快照副本及合成的现有格式归档已验证；这不等于 Build81 验收。

## 2. 代码路径与改造清单

| 模块 | 文件 / 入口 | 原行为 → 当前行为 |
|---|---|---|
| 存储 | `core/storage.py`：`wm_observation_points`、`closeout_registry(not_after=...)` | 新增独立于案例库的数值表与索引；近期和待发布窗口排除未来关账 |
| 长期状态 | `world_model/observation_points.py` | 新增白名单投影、幂等点更新、精确摘要、事务发布、定向修订、显式初始化及只读预览 |
| 近期发布 | `world_model/episode_closeout.py`：`republish_calibration`、`build_calibration_summary` | 默认 50→250；保留一次派生、BudgetLedger 共用机制；近期发布不再生成长期分布 |
| 保留策略 | 同文件：`archive_calibration_detail`、`enforce_evidence_window` | 删除详细材料前保存缺失点；归档附加字节定位，方便后续修订单条读取 |
| 统计 | `world_model/conditional_history.py`：`project_evaluations`、`build_conditional_history`、`for_model` | 原资格和聚合复用；分开可比真实观测与当前 WM 自己的匹配预测；持久化冻结 C 尺度依据 |
| 热路径 | `world_model/history_retrieval.py`：`build_history_retrieval` | 窗口聚合 / 旧 Pair fallback → 单次读取长期已发布摘要 |
| 最终投影 | `world_model/request_budget.py`：`_refresh_material` | 条件 profile 被裁剪后同步引用、条件级别、匹配条件和 fallback；不重写裁剪算法 |
| 修订来源 | `api.py`、`strategy/experience_bank.py`、`strategy/evidence_access.py` | 合法 cost/check/validity 修改与待修订标记同事务；既有发布触发器处理窗口外的相关点 |
| 管理 | `cli.py`：`conditional-history`、`cmd_amend_cost` | 状态 / dry-run / 正式回填 / 重建；补齐已有 amend-cost 的发布触发 |
| 提示词 | `world_model/strategy_prediction.py` | 仅增加一句长期分布与近期校准的区别 |
| 验证 | `test_observation_points.py`、`test_conditional_history.py`、`verify_observation_points.py` | 生命周期、统计、最终请求、隔离、并发，以及跨版本离线性能 / 材料对照 |
| 文档 | `README.md`、本报告及配套测量文件 | 默认配置、初始化、边界及可复核结果 |

历史优化提交 `e3c7b25232a808ded94a7db451bfea0ce8d82128` 的 `_derive_window_evaluations` 共用派生、任务限定的 BudgetLedger 和边界约束保留；`test_r22_publish_performance`、`test_r24_archive_scan` 验证计数型约束。没有改动 G/C/R/H+ 定义、U、归一化公式、观测窗口、候选执行 / 重试政策、输出 Schema、Skill、历史案例索引或知识维护机制。

## 3. 数据结构及统计总体

### 3.1 一条候选级当前事实

`wm_observation_points.prediction_id` 是主键；`evaluation_id` 唯一。一次候选多次 Execute 仍是一条候选观测。历史存在同一预测的多个评价修订时选择最新可证明修订；相同时间且不一致的修订明确报告歧义，不任意选取。正常写入使用内容指纹，内容未变化不重复插入或重新聚合。

表中还有 `task_id`、`episode_id`、`model_identity`、`policy_key`、`active`、`revision`、`updated_at`、`fingerprint`、`payload`、`source_refs`；按任务 / Episode、评价、执行策略 / 有效性建立索引。撤销保留 inactive tombstone，不让新旧有效版本同时进入分布。

`payload` 由 `numeric_point()` 白名单生成：

| 内容 | 保存的最小依据 |
|---|---|
| 身份与时间 | Prediction/Evaluation/Task/Episode、候选 digest、来源执行 ID、原预测 / 评价 / 关账时间、合法可用时间 |
| 可比性 | WM 身份、执行策略、预测契约、C/R 契约与评价规则版本 |
| 条件 | 预测时声明的 family、problem_class、solver；不以执行后获知的条件补造历史预测条件 |
| G | 原预测与观测、faithful 指标 / 版本、观测及标签资格 |
| C | 原四维预测 / 实测、每维规则、删失下界及完整性、观测窗口 / scope / retry 规则 |
| 归一化 C | 只有可证明的历史 frozen scales / weights 才保存数值对、原尺度 / 权重及 basis digest；不采用当前尺度替换历史尺度 |
| R | 原事件概率、真实标签、规则 / 资格、必要的候选结束边界 |
| 修订资格 | eligible / matched metric 名称、有效 / 不可用原因；归档来源文件与字节位置独立保存 |

没有完整题面、method 步骤、自由文本 attribution、预测上下文、Pair 正文或执行日志。没有新 Embedding / 记忆索引，也没有把全部点或全部条件组发送给 WM。来源指针不是案例检索 API。

### 3.2 1A / 1B / 1C

- 1A 使用满足现有观测契约的可比真实观测，包括其他 WM 预测过但执行口径相容的事实。
- 1B 与 1C 只使用当前 WM 自己的合法预测—观测配对。缺预测不补 0，缺观测不补 0；未执行或 pending 不虚构 G/R。合法 C-only 可独立入库。
- 删失 C 下界保留资格信息，但不作为完整实测混入精确成本分布。只有通过历史 frozen basis 校验的归一化 C 才进入相应统计。
- `policy_key` 按现有执行策略比较规则过滤。旧策略的合法数值点可保留，但不混入当前策略摘要。报告区分全部合法点 `n_eligible_points`、当前策略点 `n_current_policy_points`、不兼容数量及当前实际发布点数 `n_published_points`；`metric_counts` 和条件覆盖采用当前策略总体。
- 任务条件继续采用 `family+problem_class → problem_class → global`；候选行动条件继续采用 `solver interface → global`。保留原独立 Episode 支持阈值、稀疏 fallback 与非因果解释。
- 历史并未统一记录求解宿主的可靠模型身份。材料明确说明“执行策略可比不证明宿主相同”，没有新增未经证实的宿主分层或把未知身份宣称为相同。

### 3.3 发布与恢复

`meta['conditional_history|published']` 保存状态版本、`point_revision`、`summary_revision`、策略键、发布时间、覆盖情况、待修订 Episode 和摘要。摘要注明 `source=durable_wm_observation_points`、`temporal_scope=cumulative_eligible_history`、统计时间和支持度。近期 Calibration Summary 则注明 `recent_closed_episode_window`。

点更新及对应摘要在同一既有 Store 事务中提交。多 Worker 的既有结算锁和 SQLite 事务串行化写入；读者只能读到提交前或提交后的完整版本。注入发布异常会同时回滚点和摘要；重新结算可恢复。事实修订在其写入事务里留下 pending 标记；如果后续发布失败，规划明确显示待修订，`--rebuild` 可以修复相关来源后重新发布，不能永久静默使用旧版本。

成本补充、late task check、exclude / restore 和 validity 更改通过既有入口进入这一链路。窗口外修订读取相关 Registry 和点，必要时按已知字节位置读取对应归档记录；不扫描全归档。若原生事实已淘汰，不支持重新推导的修订会使相关点停止参与并报告 `unrecoverable_revision_sources` / coverage partial；不会凭旧评价编造新判定。单纯正常归档 / 淘汰保持已有最终点。可证明的 withdraw→restore 可恢复原最终值。

## 4. 初始化与部署操作

所有写操作先在 Build81 隔离副本中执行。本地没有修改任何实验组件配置；下列为服务器操作指南，尚未在 Build81 实行。

### 4.1 共同初始副本

先停止对源快照的写入或使用现有快照机制，然后复制**完整 home**，包括 SQLite、归档、artifacts、索引及相关事实，不只复制一个 Python 文件或只复制裸 DB。源数据库仍有写入时，使用 SQLite backup 生成一致 DB，并用部署方的快照机制保证外部材料的一致性；不要直接复制活动 WAL 数据库作为完整备份。

```bash
# bank_snapshot 是既有、无写入的 Build81 快照；目录名自行替换。
cp -a /path/to/bank_snapshot /path/to/build81_phase11_initial
export OR_CALIBRATION_WINDOW=250
orx --home /path/to/build81_phase11_initial conditional-history
orx --home /path/to/build81_phase11_initial conditional-history --backfill --dry-run > phase11-preview.json
orx --home /path/to/build81_phase11_initial conditional-history --backfill > phase11-initialize.json
orx --home /path/to/build81_phase11_initial conditional-history > phase11-status.json
```

状态和 dry-run 不在源 home 增表、改 schema、写事实或归档。预览使用只读 SQLite 连接，在临时 DB 副本上运行原生读取适配器，外部材料只读。正式回填是显式写操作，可重复运行：同一事实不重复增加；中断的 SQL 事务回滚，再执行同一命令即可。

回填扫描在线及归档、按身份去重，并优先采用在线现状；同身份冲突归档、损坏行、缺 Prediction、未知原始时间、未来时间、未关闭 / 未关联评价、版本不兼容均分别报告。缺少可证明的预测时间时，只有独立可证明的真实观测可以保留，不能补造匹配预测或条件。

`--backfill` 同时恢复最近实际关闭的 250 个 Episode 所需的缺失 Evaluation / Prediction，保留原始时间，不重复在线记录，不批量恢复所有历史 payload，不恢复完整预测上下文。`recent_recovery` 报告需要补回的数量、未恢复原因、配置窗口及最终发布 Episode / Evaluation 数；近期摘要的 `detail_coverage` 继续报告实际有效材料，不把窗口配置数当作有效样本数。Paired Feedback 仍是现有发布及选择规则，不把 250 解释为要向 WM 展示 250 条 Pair。

### 4.2 检查和修复

```bash
# 无归档扫描：检查默认 / 环境 / 有效 / 已发布窗口、点数、coverage、pending。
orx --home /path/to/build81_phase11_initial conditional-history
# 对持久化点精确重建摘要；有 pending 时只修复相应 Episode 来源。
orx --home /path/to/build81_phase11_initial conditional-history --rebuild
# 必要时单独重发近期校准；不等于历史回填或恢复归档。
orx --home /path/to/build81_phase11_initial calibration --rebuild
```

验收 `source_counts`、`missing`、`rejected`、`partially_recovered`、`n_eligible_points`、`n_current_policy_points`、`metric_counts`、`condition_coverage`、`recent_recovery` 和 `coverage`。`complete_recoverable_sources` 仅指实际可读来源的覆盖，不保证已经被彻底删除的未知历史完整。正常运行首次积累而尚未回填时标为 `incremental_only / backfill_required`；缺旧来源时不声称全量历史已经初始化。

不要直接使用历史参考数字 346 / 919 当作应通过的样本量。Episode 数、候选点数、各信号实测数、各信号配对数、策略兼容数分别核对。

初始化完成并验收后，把这一完整初始副本分别复制为各测试 home。每个 home 的后续合法结算更新自身数值点及摘要；不共享活动 DB。长期开关、目录或服务不存在，服务重启无须重扫归档；正常 closeout 自动更新点和摘要。保存初始副本及对应 Git SHA / 配置用于回滚；本次是加表与新 meta 的增量结构，未改原工件格式。需要回滚实验状态时恢复完整副本及匹配代码，不只回退单个文件；旧代码不会维护新增长期统计，重新升级后应核验 / 显式回填。

### 4.3 冻结边界

数值点和摘要属于允许动态变化的统计材料，不进入 Execution Evidence 或 Strategic Knowledge 索引。已测试共同初始状态复制、各副本统计独立、A 的合法结算进入后续 B 的请求、pending / 未来反馈不进入总体，以及新增统计操作不写记忆索引。

**当前严格冻结长期案例检索的宿主适配尚未完整验收。** 本轮没有实现独立冻结系统；不能仅凭 `induction_mode='frozen'` 承诺新的执行案例绝不会进入 B 的既有检索范围。部署侧仍需验收冻结 Execution Evidence、Strategic Knowledge、长期检索索引、H+ 维护的实际机制。不要将本轮统计副本测试写成整个正式冻结测试已经通过。

## 5. 自动化与真实数据验证

最终针对性运行 **153 项全部通过，0 failure / 0 error / 0 skip**，另通过 `py_compile` 和 `git diff --check`。扩大检查的 275 项旧测试中，当前有 12 条 failure / 28 条 error 记录（含 subtest）；同环境未修改基线有 14 / 28 条，所有当前失败 ID 均在基线复现。没有修改这些旧测试来掩盖结果。

回归集中验证：300 累计 / 250 近期、先 A 后 B 的条件保留、窗口为 0 的独立长期发布、超过窗口的待发布批次、幂等与多次 closeout、初始化 / 分批增量一致、G 1→0、部分 C 补齐、R unknown→observed、C-only、删失、冻结尺度、撤销 / 恢复、窗口外修订、正常归档 / eviction、旧库只读预览、事务回滚与重启、确定性进程同步和半发布不可见、最终三候选原生 Schema 请求、105K 预算、共享引用与条件裁剪元信息。

本轮不以全套历史测试全绿为结论；额外检查的基线既有失败及复现结果收录于测量附件，未扩大范围修复旧契约 / 旧夹具问题。

对用户提供的真实 **Build77** tar 单独解压，先只读预览，再复制到另一个隔离 home 正式初始化及重复验证。该 tar 没有 calibration 归档，真实归档恢复由合成的现有格式归档测试覆盖；不能用它冒称 Build81 归档验收。

| 指标 | 实测 |
|---|---:|
| 已关闭 Episode | 66 |
| 在线 Evaluation / Prediction | 82 / 247 |
| 有效候选点 / 当前策略点 | 77 / 77 |
| G 观测 / 配对 | 62 / 62 |
| C output / latency / tools / retries 观测 | 61 / 77 / 77 / 65 |
| R implementation / timeout / environment 观测 | 62 / 63 / 67 |
| 拒绝：无真实候选绑定 / pending 或结算时序不可证明 | 2 / 3 |
| 回填后近期实际 Episode / Evaluation | 66 / 82（配置窗口 250） |
| 缺失评价 / 预测 / 恢复 payload | 0 / 0 / 0 |
| 正式初始化 / 只读预览耗时 | 23.602s / 10.349s |
| 点 payload 合计 / 每点均值 | 236,027B / 3065.3B |
| 重复回填新增 / 修订点 | 0 |

覆盖状态为 **partial**，如实列出上述 5 条资格排除。按 family 分布：`nlp4lp=14, industryor=22, nl4opt=23, mamo_complexLP=18`；按 class / solver 的完整覆盖见测量附件。原 tar 和解压源 DB 的 SHA256 前后相同，113 条 Execution、20 条规则、247 条 Prediction、66 条 Registry 的计数不变；记忆索引文件、H+ jobs 和既有 mode 逐项一致。重启后复用原统计 revision，不重扫归档。

真实快照含未完成的 required induction receipts，既有接口因此拒绝显式切换 `frozen`。没有完成或绕过这些 receipts，也没有改变原 mode；本地回填仅在保留原模式的副本上进行。此事实进一步说明，严格冻结需要服务器单独验收，不能把统计初始化当成冻结操作。

## 6. 性能与材料送达

### 6.1 可比测量方法

使用同一冻结 50 组数值预测 / 评价扩展为 50 / 250 / 500 / 1,000 / 5,000 / 10,000 条不同候选；每组使用独立 home。A=`fdc4e7f` + 近期 50，B=`fdc4e7f` + 近期 250，C=本轮 + 近期 250。旧版本通过独立 Git archive 运行，并记录实际导入源码 SHA256。

三组先建立相同的“旧 50 条在线、其余现有格式归档”状态。B 夹具只恢复原有近期 250 数据，使比较不把“缺失历史”当作性能优化；C 使用本轮真实 backfill 完成恢复。预备归档属于夹具准备，不计入日常关账。每个规模每组重复 7 次，报告线性插值 P50 / P90 / P95；样本较少，P95 不是生产长尾保证。初始化为一次完整扫描的实际耗时，未冒称多次测量分位数。

日常关账测量执行实际 `plan_next → report_action(implementation_coverage) → finish_task → close_episode` 的合法 C-only 原生链路，无正式 Execute / 优化求解器；WM 使用内存脚本化的 HttpChatProvider 子类，在原请求构造边界捕获材料和 Schema，HTTP 不出站。历史点夹具保留可用 Evaluation 数值、而不恢复已过期的原始 Execution；因此这些结果不能替代大量原生执行 / 重派生负载或生产服务的延迟验收。实际 G 执行、late Check、撤销及保留期测试另行覆盖。

SQL 计量为 Python SQLite `SELECT` 调用、返回行和文本单元 UTF-8 字节，不是操作系统物理读盘 / 页缓存指标。DB 大小包括 SQLite 空闲页，并另列新增点表 / 索引页、有效点 payload、摘要、在线 Prediction 和完整 Pair 发布体积。

| 累计点数 | A 关账 ms P50/P90/P95 | B 关账 ms P50/P90/P95 | C 关账 ms P50/P90/P95 | C 点更新 / 摘要 ms P50 | C plan 前置 ms P50/P95 | C 初始化 s |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 250.5/324.5/331.0 | 265.7/336.2/347.6 | 276.8/354.8/361.3 | 4.3 / 10.4 | 130.6/187.1 | 0.167 |
| 250 | 271.7/331.3/340.8 | 728.3/778.7/790.6 | 756.9/817.6/825.1 | 20.1 / 47.1 | 276.5/344.5 | 0.805 |
| 500 | 268.4/333.7/342.5 | 720.8/788.0/790.0 | 797.6/877.3/884.3 | 20.5 / 67.9 | 276.5/349.0 | 1.139 |
| 1,000 | 406.2/494.3/504.2 | 830.6/929.5/936.6 | 1013.5/1083.1/1095.9 | 20.1 / 156.5 | 281.5/337.7 | 1.746 |
| 5,000 | 1108.9/1173.8/1178.3 | 1624.5/1689.7/1697.2 | 2399.8/2466.0/2499.4 | 20.4 / 832.0 | 335.3/357.3 | 6.846 |
| 10,000 | 2014.7/2148.2/2160.1 | 2478.8/2630.9/2647.7 | 4152.8/4255.1/4277.3 | 20.3 / 1716.3 | 275.1/516.5 | 13.454 |

在 N=1,000 的同批负载上，50→250 使未变事实的 recent publication P50 从 112.4ms 增至 563.4ms，C 为 569.9ms；完整 Pair 发布体积从 273,575B 增至 1,357,380B，C 为 1,357,380B。在线历史 Prediction 分别为 50 / 250 / 250，展示仍最多 12 条 Pair。完整关账还含既有归档 / Registry 等工作，因此 A/B 也随累计历史增长；不能把所有增长算到新统计机制上。

N=10,000 的 C：数值 payload 26,912,430B（均值 2691.2B），点表及索引实际页 43,102,208B，持久化摘要状态 55,812B；DB 总页 84,168,704B，含空闲页 36,179,968B。关账 SQL SELECT P50=42194，返回文本 34,807,403B；plan 为 292 次 / 2,835,640B。点更新阶段包括近期 250 点的幂等检查；摘要阶段包括读点和精确聚合，二者内部计时不可重复相加。各规模全部指标及 SQL / 存储详表见 CSV / JSON。

精确重分组在 10,000 点时已带来约 1.72s 的新增摘要阶段；这不是常数时间实现。本轮按要求保留简单精确算法，交付真实开销，生产更大规模需要再按实测评估。上述初始化 / 测量没有批量重新运行优化求解器。

### 6.2 同批 36 条材料回放

复用 Phase 0.5 的同一 36 组冻结请求（4 类任务 × 1/2/3 候选 × 3 档压力），保留已选局部案例、Pair、H+ 和知识材料，只用各组真实发布状态替换相应全局统计并叠加条件分布。三组累计历史均为 1,000 点，近期分别为 50 / 250 / 250，走正常 provider projection、共享去重、Schema、总预算和最终 body 计量。

未配置匹配 tokenizer；所有 token 为 `labeled_conservative_estimate`，包括完整 system / 消息 / Schema / 正文的计量，不是服务端 usage。105K 仍指有效输入；输出预算独立，部署总容量兼容性仍需在服务器核实。

| 压力 | A/B/C 可发送请求 | G 送达 A/B/C | C 送达 A/B/C | R 送达 A/B/C | Pair 送达 A/B/C | H+ 反馈 A/B/C | 知识 A/B/C |
|---|---:|---:|---:|---:|---:|---:|---:|
| ample | 12/12/12 | 230/230/230 | 230/230/230 | 230/230/230 | 276/276/276 | 11/11/11 | 33/33/33 |
| pressure | 12/12/12 | 224/224/219 | 216/216/216 | 218/218/218 | 256/256/256 | 12/12/12 | 33/33/33 |
| extreme | 11/11/11 | 106/106/106 | 104/104/104 | 110/110/110 | 125/125/125 | 11/11/11 | 26/26/26 |

三组均为 **35/36** 可发送；唯一不可发送夹具的必要题面本身超预算，明确拒绝而未发送。ample 的全部已选材料完整送达，均无局部或总预算裁剪；Pair、H+ 反馈及战略知识保持原送达结果。pressure 的 G 展示计数从 224 降到 219（约 2.2%），其余块不变；新增长期资格 / 覆盖 / 条件元信息占用输入空间，在临界压力下造成细粒度少量取舍，没有整块清空或增加本地硬上限。extreme 三组送达相同。

表中 G/C/R/Pair 为各候选送达计数之和，H+ / 知识为 shared 块计一次，不能解读为物理唯一案例数。C 的长期统计边际输入估算最大 3748 tokens；请求只含选中的 global / 任务 / solver profile，并保持共享。源码回归另验证条件 profile 裁剪后 `profile_axes`、level、matched conditions 和 fallback 与最终内容一致。完整逐请求结果见 [材料 CSV](wm_observation_points_phase11_material_20261211.csv)。

### 6.3 复现入口

```bash
PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none OR_HARNESS_WM_PREDICTION_MODE=independent \
  python3 -m unittest tests.harness.test_observation_points tests.harness.test_conditional_history \
  tests.harness.test_r22_publish_performance tests.harness.test_r24_archive_scan \
  tests.harness.test_wm_material_budget tests.harness.test_paired_feedback_material tests.harness.test_joint_json_schema

python3 scripts/verify_observation_points.py runtime --source-root /path/to/source \
  --fixture /path/to/runtime_samples.json --points 10000 --window 250 --repetitions 7 \
  --group C --output /tmp/phase11-C-10000.json
python3 scripts/verify_observation_points.py material --source-root /path/to/source \
  --fixture /path/to/runtime_samples.json --samples /path/to/frozen-phase05-samples.json \
  --points 1000 --window 250 --group C --output /tmp/phase11-C-material.json
```

夹具来自先前阶段同一冻结文件；哈希和本轮源码哈希见 [测量 JSON](wm_observation_points_phase11_metrics_20261211.json)，逐规模对照见 [性能 CSV](wm_observation_points_phase11_runtime_20261211.csv)。本地绝对临时路径不是服务器部署前提。

## 7. 待服务器验收

- Build81 完整在线 / 归档来源的实际数量、缺失、合法性、当前执行策略兼容性、250 窗口恢复和按 family / class / solver 覆盖。
- 真实大量原生执行的关账时间及并发宿主串行结算；本地合成规模与确定性并发不能代表生产 I/O 或网络负载。
- 严格冻结案例检索及 H+ 维护的宿主实现，复制后各测试分支的持续隔离。
- 真实 WM 的材料收讫、匹配 tokenizer 计量和部署上下文容量。本轮未调用真实 WM，不对预测质量或有限思考执行效果作结论。

潜在副作用：长期点有意持续增长；精确摘要重分组为 O(N)，随兼容 WM 身份数增加也会重复相应统计，不是常数时间流式算法。无法证明来源完整时可能保留旧明细并推迟正常淘汰，以免丢失统计事实；需要按诊断初始化 / 修复。归档源或原生事实已彻底丢失时不会凭空恢复，摘要明确标记覆盖不完整。完整性能结果用于判断当前规模是否足够；没有增加隐式服务、异步队列、自动 WM 重试或新案例库。
