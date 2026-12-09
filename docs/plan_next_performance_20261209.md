# Plan-next 性能与资源治理交付记录（2026-12-09）

基线为已核实的远程 main `d4f3cfb898b6269765c14d92d33266d38c65e217`。
工作区原有的 Review 补丁一并保留：`local_attempt_changes` 裁剪优先级修正、对应回归测试、README 部署预算说明。性能对照使用 main **加这三项原有补丁**，没有将优先级差异算作性能收益。用户已有的记忆库 JSON 删除及未跟踪数据文件不纳入提交。

## 修改清单

| 修改项 | 文件及函数 | 修改前 | 修改后 | 风险与边界 |
| --- | --- | --- | --- | --- |
| 索引复用 | `strategy/embedding_index.py`: `read_scope`, `status/load/items`, `_publish_locked`; `api.py`: context/recall 入口 | status/load/多个查询重复解析 | 每次上下文组装按层固定文件版本，共享一次解析的只读对象；退出即清空缓存、关闭 FD；可选 `.meta` 提供版本匹配的状态信息 | 原子替换在下一 scope 生效；当前冻结 scope 继续读旧完整版本；检测到原地修改则明确失败。旧索引无需重建 |
| 裁剪计量 | `world_model/request_budget.py`; 新增 `world_model/request_meter.py` | 每裁一条重新遍历、复制、序列化及扫描全文 | 缓存不变事实的 JSON 字符计量，局部重算变化容器；字符分类保持原公式；最终完整计量；不一致或不支持时恢复原输入并精确重放 | 只加速原字符估算器。真实 tokenizer/自定义计数器继续完整计量；不将块 Token 数直接相加 |
| Snapshot | `api.py`: `snapshot`, `_harness_state_view`; `strategy/experience_bank.py`: `read_scope/_decode`; `strategy/stats.py`: `read_scope/_all_attempt_records` | 同一锁内重复解码、过滤历史记录；为计数和20个 ID 解码完整执行 | 只在原有排他锁内共享解码记录、统计记录集；元数据查询使用 COUNT/ID SELECT；历史遍历及聚合周期性检查截止时间 | 保留原排序及历史可见性，未缩小锁范围；不跨请求缓存统计 |
| 无效投影 | `world_model/context.py`: `provider_view` | 复制、处理 `conditional_cost` 后再删除 | 在 provider 投影前跳过 | 原冻结 context、Closeout 统计、发布内容及审计读取保留，未把该字段恢复到 WM |
| 阻塞与截止时间 | `deadline.py`, `core/storage.py`, `execution/inputs.py`, `world_model/conditions.py` | 部分 flock 无限等；SQL 可各等30s；输入复制/统计/裁剪晚发现超时 | 同一绝对截止时间覆盖 CLI 打开 Store、输入冻结、锁等待、索引、统计、预算及 SQL/commit；SQLite busy_timeout 按剩余毫秒更新，长 SQL 用 progress handler；失败回滚并释放 FD/lease | 非规划调用保留原锁语义和30s默认；清理不启动生成、不授权执行 |
| 规划所有权 | 新增 `planning_ownership.py`; `api.py`: `plan_next`；`cli.py`: `cmd_plan_next` | 重计算后才发现已有 running 决策；异常退出依赖外部确认 | task/episode admission 锁先挡住重复预处理；已提交决策持有独立 liveness 锁，取消后允许新决策；只在确认标记所有者锁已释放后回收其 action/context | 不靠 PID 猜测死亡，不撤销活跃或未标记的旧决策；多条旧 running 记录须逐一取得锁证明，不能据一条推断全部失活 |
| 低成本观测 | 新增 `planning_runtime.py`；`api.py`, `cli.py`, `provider.py`, `strategy_prediction.py`, `state.py`, `history_retrieval.py`, `episode_closeout.py`, `conditions.py` | 缺少统一分阶段信息 | 返回 `performance`，并利用原 ActionLog 结算写入紧凑观测；覆盖输入、候选、Snapshot/profile、Embedding、索引、检索、战略知识、calibration/pairs、组装、预算、持久化、锁及 WM | 不进入 WM 材料、G/C/R 观测或成本计费；没有新增性能日志表或监控专用重复写入 |
| 测试/回放 | 新增 `tests/harness/test_planning_performance.py`, `scripts/benchmark_plan_preprocessing.py`；更新 `test_batch_embedding_deadline.py`、原有 `test_candidate_retry_budget.py` | 缺少相关资源/等价性回归 | 本地 fixture、受控进程与锁、完整请求对照、失败恢复及离线基准 | 无真实 WM、远端 Embedding、生产库写入或正式求解 |

同一索引版本的识别包含设备、inode、mtime_ns 和 size。原子发布替换整个 inode；冻结 FD 保持本次旧版内容，不把 unlink 导致的 ctime 变化误判为内容改写。元数据仅为可删除的派生文件，缺失、过期或格式错误时回退至完整索引读取。

裁剪保留原有逐条顺序、相关性排序、软分配、最后一条保护、共享引用及核心保护。优化没有批量跳过原有裁剪决策。回退副本在首次刷新前保存，因此原始 `n_hits` 等计数不一致的诊断也能保留。必要材料超限仍明确拒绝发送。

## 性能对照

以下均为本机离线微基准，**不是 Build8.1 生产实测**。同一脚本分别在两个源码根目录的独立进程运行；相同输入，记录进程 RSS 高水位，未调用模型。索引为1,250行、768维、双向量的合成 JSON（38,041,338 bytes），Snapshot 使用600条合成执行记录。预算压力样例保留100k输入上限，原始裁剪179轮；它比报告中的68–97轮更长，不能据此外推生产加速比例。

前三轮中位数如下；最终源码另做同输入重放核对，原始结果保留于本地交付目录。

| 指标 | 基线 | 补丁 | 变化 |
| --- | ---: | ---: | ---: |
| 大索引完整解析次数 | 9 | 1 | −88.9% |
| 大索引读取/复用耗时 | 5.733s | 1.180s | −79.4% |
| 大索引进程峰值 RSS | 138.8 MiB | 139.1 MiB | 基本持平 |
| 裁剪耗时 | 22.421s | 1.502s | −93.3% |
| 完整请求计量次数 | 182 | 4 | −97.8% |
| 请求/包络 JSON 序列化计数 | 365 | 10 | −97.3% |
| Token 文本估算调用次数 | 207 | 29 | −86.0% |
| 裁剪轮数 | 179 | 179 | 顺序及结果相同 |
| 裁剪进程峰值 RSS | 32.5 MiB | 34.0 MiB | 增加约1.5 MiB |
| Snapshot 完整执行解码次数 | 1,200 | 600 | −50.0% |
| Snapshot 耗时（persist=False） | 1.151s | 0.628s | −45.4% |
| Snapshot 外层锁持有时间 | 1.150s | 0.627s | −45.4% |
| Snapshot 进程峰值 RSS | 55.0 MiB | 55.2 MiB | 基本持平 |
| 小索引、不需裁剪的完整规划预处理 | 7.211s | 7.081s | −1.8% |
| 上述规划进程峰值 RSS | 59.7 MiB | 55.2 MiB | −7.6% |

序列化基准用同一 `json.dumps` 包装计数，包含保护核心及固定包络；运行回执中的计数只统计完整请求操作，因此数值口径不同。Token 调用次数包含最终材料块诊断，不能等同于服务端计量。本轮不声称所有场景内存下降：只读索引包装、局部计量缓存及精确回退副本均有有界开销。

小索引完整规划样例的索引解析从24次变为1次，但历史材料读取占主要时间，整体改善有限。没有将独立组件的加速比例相加当作生产 Plan-next 的收益。纯计算移出 Snapshot 排他锁需要额外的一致版本与 publication 校验，本轮暂缓。

复现命令（准备目录必须不存在；`BASELINE` 为 main 加前述三项 Review 补丁的导出）：

```bash
python scripts/benchmark_plan_preprocessing.py prepare --directory /tmp/plan-fixtures
python scripts/benchmark_plan_preprocessing.py run --directory /tmp/plan-fixtures \
  --source-root "$BASELINE" --workload index --output /tmp/before-index.json
python scripts/benchmark_plan_preprocessing.py run --directory /tmp/plan-fixtures \
  --source-root "$PWD" --workload index --output /tmp/after-index.json
# 以相同输入依次替换 workload 为 budget、snapshot、plan；串行执行以减少竞争。
```

## 语义与兼容性证据

- 预算压力回放的最终 wire、送达清单、逐条裁剪顺序及最终估算值哈希全部一致；索引查询结果及顺序一致。回归覆盖单候选、联合 JSON Object 和原生 JSON Schema。
- 保留100k有效输入、独立输出预留、共享召回池及结构性展示条数。原有 Review 仅纠正 surplus attempt change 的优先级：noncore=0、change=1、普通证据=2，最后完整 change 组仍受原最后一条保护。
- G/C/R 定义、归一化、U、H+、候选/执行重试政策、`vector_recall.py`、Skill 均未改动；系统提示词表达式、输出 schema 和 SQLite schema 与基线一致。
- 原有 Build77 数据归档的隔离副本可读取113条 Execution、20条战略知识。执行记录与 Snapshot 内容哈希相同；以该副本真实材料构造的冻结 fixture 中，单候选请求为63,710估算 tokens、三候选为72,794，两种模式的完整 wire 和送达清单哈希一致，均无裁剪。这份 fixture 是离线组装材料，**不是恢复出的线上原始请求**。
- 未取得实际 Build8.1 记忆库或服务器环境，不能把上述结果称为 Build8.1 现场验收。格式未改，无需重新建库，仍须 owner 在其库的备份副本上确认。
- Closeout 的 `conditional_cost` 统计及原冻结内容保留；只避免进入 provider 前的无效处理。不新增条件分布材料。

## 针对性测试

最终定向验收 **190通过、0失败、0跳过**。覆盖缓存命中/失效/不可修改、实际完整规划的一次索引解析、最终请求等价、精确回退及原始计数诊断、统计循环截止时间、嵌套清理共享截止时间、CLI Store 打开、thread/flock/SQLite 等待、长 SQL 中断与回滚、同 task/episode 重复调用、取消后重规划、进程退出回收、活跃/旧版所有者保护、迟到响应单次记费及禁止授权。最终提交后才发现过期时，保留已结算生命周期和真实费用，撤销该决策的业务授权。本地模拟 HTTP 还验证了超时、子进程 reap，以及四个并发 CLI 不将网络串行化。

```bash
PYTHONPATH=.:src:tests/harness OR_EMBEDDING_BACKEND=none \
OR_HARNESS_WM_PREDICTION_MODE=joint python -m unittest \
  test_planning_performance test_batch_embedding_deadline test_vector_recall \
  test_planning_lifecycle test_wm_material_budget test_candidate_retry_budget \
  test_prediction_context.TestContextIsFrozen \
  test_stage_e_history_retrieval.TestUnifiedRetrieval test_joint_json_schema -q
```

预处理保存 pending 批次期间超时，现在由 SQL 截止时间中断并**原子回滚整个批次**，返回失败决策；相关旧测试已改为验证无遗留 Prediction、running action 或 lease，而非要求额外写入三条未调用模型的失败预测。无额外 WM 请求，不消耗候选 Attempt。

排查中另运行的两项旧测试在基线和补丁均有相同错误，未顺手修改：

- `test_snapshot_equivalence.TestStorageEquivalence.test_fixed_memory_hits_statistics_targets_and_provider_input`：旧复现脚本导入已退休的 `world_model.prediction`。
- `test_memory_storage.TestCompactExecution.test_old_rows_read_without_migration_and_shared_inputs_roundtrip`：旧 fixture 没有可用有限 U，在执行授权前拒绝，未进入其旧数据读取断言。

另外通过 `git diff --check`、修改 Python 文件的语法检查及提示词/契约/数据库 schema 静态一致性核查。没有运行全仓测试。

## 截止时间与宿主责任

默认仍是480s总规划、360s WM预留，即120s预处理。过期不再发 WM 或产生执行授权；已返回响应的真实成本仍按原联合 owner 记一次。状态清理/已知费用结算使用一次共享、最多约1s的额外期限，嵌套操作不重新领取期限。这不是新的推演预算。

文件锁、数据库等待和常规循环可以在正常调度下有界退出；一次原生 JSON 操作、文件系统 I/O，以及整机 CPU/内存饥饿不能靠协作检查保证准点。若清理时数据库仍被长期占用，可能无法即时写回终态；文件锁最终释放后，下次新规划只针对有锁释放证据的标记所有者恢复状态。崩溃前已发出但未获得响应的服务端费用仍未知，框架不编造零成本。

运行回执的 `performance.stages_s` 是包含子阶段的累计计时，不能直接相加；总耗时看 `elapsed_s`。RSS 为**进程生命周期**高水位。ActionLog 利用原结算写入保存当时观测，返回值还覆盖后续结算耗时，不为补齐计时再增加专门数据库写入。所有权文件是每次决策的空文件，保留以避免 unlink/重开竞态；长期文件数量应随 home 生命周期由宿主离线维护。

实验 runner/shim/OpenClaw 的进程管理不在本仓库。仅更新框架不能保证3个 Worker 就没有13个宿主子进程。宿主须为每个规划 invocation 建立明确进程组/cgroup 归属，传递取消、等待退出并回收子孙进程，约束 Agent 绕过归属的 setsid/nohup；不可按 home 路径扫描并无差别杀 orx。框架没有新增这种杀进程逻辑。HTTP 传输子进程不会继承规划所有权锁。

## 最小部署与待验收项

1. 由 owner 按提交整体同步框架，先确认旧任务及其进程是否已妥善结算；不要手工替换单个文件。框架不自动判死没有所有权标记的旧 running action。
2. 保留原库、索引、模型与实验参数；无需重建库或强制重建索引。先在 Build8.1 备份副本读取和回放验证，确认完整材料/排序/绑定等价。
3. 对活跃规划继续用现有 `plan-next --resume latest` 恢复；框架不增加自动重试或恢复检查点。最早 admission 阶段尚未有 action 时，只返回未授权的 in_progress，由原调用继续推进。
4. 宿主独立完成进程组/cgroup、取消及 reap 核查，并复核实验参数覆盖。README 的模型容量/匹配 tokenizer 配置说明保留；未配置 `OR_WM_TOKENIZER_PATH` 时仍为标识清楚的估算，实际容量和服务端计量尚待实验 Agent 验证。
5. 恢复后关注真实索引每版本解析次数≤1、缓存命中、总预算计量次数、裁剪轮数、实际送达量、锁等待/持有、失败阶段、进程高水位和 Worker/子进程数。使用真实 tokenizer 的裁剪性能以及 Build8.1 实际总预处理耗时仍需现场测量。

本轮未部署、未启动正式建库。
