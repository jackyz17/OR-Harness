# WM Replay 实现审查

组件版本：**0.1.0**。目录：本仓库 `wm_replay/`；开发分支：`feature/wm-replay`。本轮停在本地提交，未推送、未合并 main。

## 基线与范围

开始时已核对远端 main 为 `7263ac1189f44f4024e4348bb7d0e49d39ef18bd`。实际开发及测试框架为本地已同步的 `585d5b12a1d2a8ef691ff3137036d8b87c76ef22`，包含该远端提交和 `605b2eb` 的冻结经验统计修复。框架 Python 源码聚合 SHA256：`d9cdca984655f224ab3f6b37d8bd5be4a941c8f36b1a5f6e6285f16c9f75e48d`。

本轮所有新增文件均在 `wm_replay/`。未修改框架、Skill、模型配置及正式实验组件。开始前工作区已有的文档修改及文件删除保持原样，不纳入本组件提交。

本机未找到附件所述 `wm_replay_audit.zip`、其中的 manifest/fixtures、完整 Build8.2r2 库和10份抓包。已有 `wm_capture_20261214T153143.zip` 含4份完整请求及回答、共9个候选。本轮使用这些抓包和通过正式执行/检查/结算 API 生成的合成小库验收，不宣称已经验证服务器的339条 Evaluation 或全部10份请求。

## 完成的闭环

| 文件 | 职责 |
|---|---|
| `assets.py` | 只读源字节、数据库/WAL 隔离快照、资产指纹、表盘点及运行前后校验 |
| `dataset.py` | 首次有效决策、完整候选集合、冻结条件、逐信号标签和原库一致性验证 |
| `historical_view.py` | cutoff 前合法执行、发布、规则版本、观测点及历史向量的独立投影 |
| `context_builder.py` | 复用正式召回、Calibration、Paired Feedback、Conditional History、build_context |
| `embedding.py` | 指定后端、query 批量编码及按后端身份隔离的磁盘缓存 |
| `fixed_request.py` | 完整抓包发现、严格固定 User Prompt、实验变量替换与冲突检查 |
| `transport.py` | 复用框架 deadline HTTP、严格 JSON、Schema 适配及正式信号 parser，保留原响应 |
| `runner.py` | 一次构造控制材料、分组运行、输入计量、有限重试、锁、断点及合法 U 计算 |
| `evaluator.py` | 逐组/逐信号分母、质量与效率指标、有效样本交集、同尺度 U 对照 |
| `recorder.py` | 可选独立资产记录，无正式运行时 hook |
| `cli.py` / `__main__.py` | inventory、build-dataset、validate、dry-run、run、evaluate、compare |
| `configs/`、`pyproject.toml`、`README.md` | 两种模式配置、独立安装和四阶段服务器验收命令 |

不重新建库的 WM 迭代评估已经实现：固定任务、冻结候选和合法历史材料，重建一次请求，替换指定实验变量，解析新预测并对照既有 Evaluation。run 不调用求解 Agent，不执行任务代码，不发布新经验或更新源统计。

## 标签、恢复条件与隔离

真实标签通过 decision → prediction → candidate → bound execution window → Evaluation → 已发布 closeout 关联，采用框架 `_paired_feedback_row` 和 `_metrics` 的资格判定。C 只取候选窗口四维，缺少一个维度不会废弃其他有效信号；未执行候选保留在联合请求但无真实标签。原生合成库的正式 G Evaluation 已通过读取、部分标签和错误绑定测试；真实 r2 标签恢复数量待服务器确认。

能够恢复冻结根快照中的题面、问题/进度/预算状态、决策冻结的执行策略与约束、完整候选身份和原预测；availability revision、发布事件及不可变版本均齐全时可恢复当时战略规则。源数据不能证明的状态不当作空状态。

本版不恢复原检索池、原相似度、原材料顺序及复杂重新规划的中间工件。`--include-replans` 仅用于盘点并给出排除原因。在线表已经归档或被未来修订覆盖、且没有合法旧版本的记录保守排除。没有历史版本证明的 H+ review feedback 对所有组统一省略，缺口进入 context.missing 和 visibility；不修改 H+ 定义。

未来隔离实际覆盖：目标任务的全部事实排除；Evaluation/closeout/point 修订/availability 严格早于 cutoff；同时间戳排除；规则按 frozen availability_revision 和当时 publication 选择，不用最终 active 状态冒充过去；向量按合法证据、正文 digest、模型和维度先过滤后检索。统计使用过滤后的材料和原预测模型身份，两组不随运行顺序更新反馈。

数据库/WAL 先以只读文件方式复制到独立临时目录，再以 SQLite `mode=ro` 读取临时副本，避免只读 SQLite 仍可能更新源 shm 文件的问题。源数据库、WAL、索引在复制后和关闭时检查哈希及新增文件。源快照必须稳定；组件不会主动 checkpoint 源库。新结果只写实验目录或临时 home。

## 框架复用及开销

未增加正式框架接口，也未放松 `build_prediction_context(historical=True)` 的时间保护。组件向现有纯 `build_context` 提供已证明合法的显式输入，再用正式单/联合请求构造、Provider 请求体、预算管理、JSON parser 及 U scorer。没有另一套 G/C/R 定义、成本归一化、案例分级或材料投影。

源资产每次 prepare 读取一次；各样本临时 home 只装入合法子集，不写源。样本集合会重新与原库提取结果核对，防止修改清单意外改变候选、约束或标签。上下文缓存区分 source/cutoff/样本/材料配置/框架及组件源码；实际模型、提示词及预算改变会产生新的请求 key。

不重嵌入全库。`embedding.kind=none` 为明确的结构检索降级，不发 Embedding 请求；启用匹配 HTTP 后端时，首次缺缓存的 query 需要额外 Embedding，后续批量/磁盘缓存复用。源向量不能证明版本时排除。本轮未测服务器全量预处理耗时、历史向量保留率及真实调用费用。

## 离线验收结果

1. **组件22项测试：全部通过**，最终运行 `Ran 22 tests in 8.607s`。覆盖原生单/多候选恢复、独立信号标签、未执行候选、错误绑定、缺失快照、时间冲突、未来执行/标签/规则/统计投毒、历史向量预过滤、只读哈希、两组请求固定、参数冲突、正式数组/keyed parser、四维 C、断点/缓存、超时重试及交集指标。
2. **扩展相关回归：163项，162通过、1项既有失败**。命令涵盖组件及 `test_joint_json_schema`、`test_cost_history_phase1`、`test_conditional_history_delivery`、`test_prediction_context`。失败为 `TestDegradationIsDistinguishable.test_backend_error_is_reported_not_swallowed`：期望 `backend exploded`，实际 `index missing`。不导入 Replay、仅运行此框架测试仍独立复现同样失败（0.443s）。测试只替换 `embed_query`，当前框架入口已使用 `embed_queries` 批量路径。没有为此改动或跳过框架测试。
3. **真实抓包离线检查：4份请求、9/9候选通过正式 parser**；生成2组共8个请求，组间 User Prompt 字符串哈希一致。原始抓包 SHA256 为 `35dd85933a6459e79ccd7c2f621408fc8ba574ce1c7af62c27fd953363f586d6`。详见 `reports/offline_capture_acceptance.json`。
4. 四份实际 HTTP 请求体的保守估算输入分别为 **99149、99814、98627、99492** tokens，均在100000内；没有使用匹配 tokenizer，不能视为真实 token 计量。Fixed 模式超限直接报错，绝不改写捕获的 User Prompt 来凑预算。
5. 离线 wheel 构建及安装到 `/tmp` 成功；安装后 CLI、静态语法和暂存 diff 检查另见交付校验。未调用真实 WM、HTTP Embedding 或正式求解任务。

可复现测试命令见 README。扩展回归命令：

```bash
PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none python -m unittest \
  wm_replay.tests.test_replay \
  tests.harness.test_joint_json_schema tests.harness.test_cost_history_phase1 \
  tests.harness.test_conditional_history_delivery tests.harness.test_prediction_context -q
```

## 审查结论与服务器待验收

已具备在既有库副本上开展小样本 Replay 的代码基础；尚未完成真实 r2 和实际 WM 端点验收。正常 Agent 与冻结实验不受本组件导入、配置或写入影响；无需迁移、重索引、重建正式库或变更 Skill。

实验 Agent 应按 README 四阶段执行，重点回传：真实首次规划可恢复率及各排除原因、各信号标签分母、发布/修订时间一致性、可恢复规则及历史向量数量、最终材料送达、两组 user_hash、真实请求/响应与 usage、匹配 tokenizer 和服务端容量、少量样本的逐信号及配对指标。仅在端点实测后评价 thinking budget 执行效果和预测质量；thinking 量减少本身不代表预测改善。

本轮不声称提升了 G/C/R 质量，不生成未执行候选的真实收益，也不把 Top-1 翻转解释为实际决策收益。U 缺少可证明的原始归一化尺度或权重时返回不可用，不能用当前默认值补齐。
