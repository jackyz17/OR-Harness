# WM Replay 0.1.0

独立实验组件，位于当前框架仓库的 `wm_replay/`。使用已有 Evaluation 作为监督，不重新求解任务。正式框架 Python 源码无需修改。

## 安装

在已审查的框架 checkout 中安装，保持源码和依赖来自同一环境：

```bash
python -m pip install -e /path/to/OR-Harness --no-deps
python -m pip install -e /path/to/OR-Harness/wm_replay --no-deps
wm-replay --help
```

也可在仓库根目录使用 `PYTHONPATH=src:. python -m wm_replay ...`。组件压缩包只包含组件；正式框架需单独安装。本轮测试的框架 SHA 为 `585d5b12a1d2a8ef691ff3137036d8b87c76ef22`，其父提交包含已审查的 `7263ac1` 及冻结统计修复 `605b2eb`。

配置中的 `framework_commit` 可设为实际安装 checkout 的完整 SHA；不匹配即报错。省略时仍记录实际导入源码路径、Git SHA、所有框架 Python 文件的聚合 SHA256，以及组件版本和源码哈希。框架需要从 Git checkout 导入；普通无 Git 元数据的 wheel 不属于本版支持的部署方式。

## 两种模式

`fixed` 接受 ZIP、目录或单个完整 HTTP JSON 请求。目录/ZIP 自动发现 `02_request_full.json` 和 `*.http.json`。必须为 system、user 两条消息，User Prompt 为 JSON 字符串。保留该字符串、候选身份、顺序及原生 Schema；数组和 keyed 联合响应均交给正式 parser 校验。

只有 `groups` 中显式声明的字段会改变捕获请求：`system_prompt`（文件路径）、`model`、`thinking_token_budget`、`enable_thinking`、`max_tokens`、`temperature`、`top_p`、`seed`。顶层 `provider.model` 不覆盖 fixed 抓包内模型；需要切换时在 group 中声明。Fixed 模式默认无标签，只报告预测与效率，不将 r3 抓包按 task_id 猜接 r2 标签。

`reconstructed` 从原生 ActionLog、Prediction、冻结条件及 closeout 恢复首次有效规划。保留完整候选集合；只有实际执行且通过正式契约的标签参与对应信号评估。框架在独立临时 home 内重新检索、组装、去重及裁剪；不逐字恢复原历史请求。

两组提示词、模型或预算实验共用一次构造的 User Prompt；每组实际 system、user、完整请求哈希都写入 manifest。材料构造实验应在各版本的独立 Python 环境中，使用相同只读资产和样本清单，分别运行再 compare。

## 服务器分阶段验收

先准备稳定的 r2 数据库及索引副本。源库、WAL 和索引在运行期间必须保持不变；组件不对源执行 checkpoint。读取时先以只读文件句柄复制数据库/WAL，再以 SQLite `mode=ro` 打开临时副本并备份到内存，避免 SQLite 在源目录更新共享内存文件。源资产变化时立即报错。输出目录必须在源 home 之外。

第一阶段只读盘点与抽样：

```bash
wm-replay inventory --home /snapshots/build82r2/home --output /experiments/replay/inventory.json
wm-replay build-dataset --home /snapshots/build82r2/home --output /experiments/replay/samples.jsonl --limit 20 --seed 42
wm-replay validate --dataset /experiments/replay/samples.jsonl
```

筛选支持可重复的 `--task`、`--family`、`--solver`，Unix 秒数 `--since/--until`，以及 `--split development/evaluation`。划分由 seed+task_id 固定，同题不会跨划分。清单中保留排除原因；不能把 `samples` 数量当成合法标签数量。`--include-replans` 用于盘点后续规划，但本版对其标记排除，尚未支持复杂中间工件恢复。

第二阶段复制 `configs/reconstructed.example.json`，设置 home、dataset、output、模型及完整框架 SHA；路径相对配置文件解析。执行：

```bash
wm-replay dry-run --config /experiments/replay/reconstructed.json
```

dry-run 不调用 WM；启用 HTTP Embedding 时可能为缺少缓存的 query 发请求。要完全离线，保留 `embedding.kind=none`，该模式明确降级为结构检索，不冒充生产语义召回。检查 `manifest.json`、`requests/`、`excluded/` 和可选 `assets/`，确认身份、cutoff、合法历史、缺失说明、User Prompt 一致性和输入计量。

第三阶段由实验 Agent 选少量合法样本，在验证实际端点后运行：

```bash
wm-replay run --config /experiments/replay/reconstructed.json
wm-replay evaluate --results /experiments/replay/reconstructed --output /experiments/replay/metrics.json
wm-replay compare --left /experiments/replay/reconstructed/results/baseline --right /experiments/replay/reconstructed/results/thinking1024 --output /experiments/replay/paired.json
```

第四阶段验收通过后扩大样本清单，复用相同配置。默认2并发、0重试；重试可设0–3次，仅传输错误触发，非法模型回答不自动修复、降级或重试。超时由独立请求绝对 deadline 控制，不受正式建库规划期限控制。已完成 run_key 跳过；失败请求不会突破累计 Attempt 预算。同一 output 的运行有进程锁。

API key 通过配置中 `api_key_env` 指定的现有环境变量提供；配置和捕获文件均不可包含凭证。manifest 不保存认证头。组件保存的完整题面、标签和 reasoning 属于实验资产，应按原库相同权限管理。

## 历史可见性与数据契约

- 样本包含 task/episode/decision/context/snapshot、冻结候选及 digest、原预测、execution_policy、执行条件、Evaluation 引用和逐信号有效标签。cutoff 来自原决策根冻结快照，不能使用完成时间；与日志开始顺序冲突时要求根快照显式绑定，否则排除。
- Source asset_id 由逻辑数据库内容与索引哈希决定。run 会重新从源提取并核对样本，允许筛选和修改 split，不允许改写候选、冻结条件、原预测或标签。
- 目标任务全部执行及派生统计都不进入材料。历史经验需要 Evaluation、已发布 closeout、对应 active observation point，且 Evaluation、closeout、point 修订时间及 available_at 严格早于 cutoff。等时视为顺序不明而排除；未来修订不能用最终 active 标志洗回过去。
- 执行正文有已知晚于 cutoff 的关联修改时排除该正文。数值事实独立按正式资格处理，不把缺失正文补成虚构事实。已归档而在线表缺少可靠版本的记录不恢复。
- 战略规则需要冻结 snapshot 的 availability_revision、该 revision 内 present 状态、cutoff 前明确 active 的 publication、对应不可变 rule_version 正文和合法 seed evidence。当前最终状态和使用次数不复制。
- 校准、Paired Feedback 和长期/条件分布先过滤后用正式构造函数生成。统计沿用原预测模型身份，两组使用相同历史校准材料；不伪装成新模型已经得到的校准效果。H+ review feedback 缺少时点版本证明，本版统一省略并记录缺口；H+ 定义与新预测解析不变。
- 历史向量先按合法证据、正文 digest、模型和维度过滤，再执行框架检索。不重嵌入全库；无法证明正文版本的向量排除。Query 可批量编码，磁盘缓存键包含后端配置、模型、维度和文本。
- 源库仅作读取；所有新上下文、请求、预测响应及统计位于 output 或临时 home。真实目标标签不传入 `build_context` 或 HTTP body。

## 配置、缓存与评估

示例重建请求为 Qwen3.8-27B、thinking=on、budget=2048、max_tokens=12288、timeout=360s；正式 Provider 校验开关、预算和答案空间。实验配置独立于求解 Agent，不修改宿主设置。发送参数不证明服务端已执行预算。

`material_env` 只允许现有材料配置白名单，临时使用后恢复。输入预算默认100000，输出独立。可用 `provider.tokenizer_path` 指向本地匹配 tokenizer；未配置时使用正式框架明确标识的估算。manifest 记录每条实际 HTTP body 的计量方法、总输入预算和输出预留；估算和 Schema allowance 不当作服务端实测。部署方仍须确认 max_model_len 足够。

HTTP Embedding 示例（只编码 query）：

```json
{"kind":"http","base_url":"http://embedding-host/v1","model":"deployed-model-id","dimension":2048,"api_key_env":"OR_EMBEDDING_API_KEY","timeout_s":60}
```

必须与源索引模型/维度匹配；`local-hashing` 只适用于相同本地索引的测试。历史向量缺失、版本不明和后端不匹配均记录在 visibility 中。

`cache/contexts` 按样本、cutoff、源资产、冻结条件、材料环境、Embedding、框架和组件源码版本隔离；`cache/requests` 保存实际 control。`results/<group>/<run_key>/` 保存每次原始响应和结算结果，run_key 包括实际请求、组名、标签及 U 条件。修改实验变量不会错误跳过新请求。

evaluate 按组分别报告 G/R 的 AUC、Brier、校准分箱、同子集经验基率参考，C 四维的 MAE、预测减真实值的 Signed Bias、Spearman 和实际成本 p90 尾部低估。每项有标签数、有效配对数和覆盖率；缺失值不补0。完整标签交集与无标签候选单列。AUC 缺少正负类、秩恒定等返回 null 及原因。

compare 要求每侧一个组，使用 sample+candidate 的有效信号交集，检查真实标签一致。U 仅在原决策能恢复全部尺度和权重时调用正式 scorer；Top-1 翻转只表示预测选择变化，不代表实际收益。无权重或尺度时 U 为 null。

效率汇总保留各 Attempt 的 usage、耗时和最终截断/超时/语义有效率。服务端没有 reasoning_tokens 时不从文本长度猜测 thinking 量。原始 reasoning 保存在每次响应和结果中；本版不自动分类。

`record_assets=true` 额外保存裁剪前 context（含共享召回池及候选视图）、可见性证明、正式 request 和真实 Evaluation。默认关闭；基础请求、原始响应及评估结果始终保存。

## 本地测试

在正式框架仓库根目录运行，使用原生框架 fixture 和合成无网络 Provider：

```bash
PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none python -m unittest wm_replay.tests.test_replay -v
```

测试包括未来真实执行/标签、规则版本和统计观测投毒，先过滤向量再检索，源资产哈希不变，原生单/多候选解析，完整重建请求，两组固定控制、缓存隔离及逐信号配对评估。实际运行结果和资产缺口见 `WM_Replay_Implementation_Review.md`。
