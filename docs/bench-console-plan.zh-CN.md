# Bench 闭环与 Web 控制台实施方案

> P4 之后的引擎维度 / 工作负载 / schema v2 改造见 [bench-engine-dimensions-plan.zh-CN.md](bench-engine-dimensions-plan.zh-CN.md)。

参考官方 sglang 的 benchmark 设计（`python/sglang/benchmark/` 的 serving / goodput / stream_metrics 与
服务端 `/metrics`），在本仓库搭建一个最小可用的 bench 闭环，并提供只读 Web 控制台查看历史与对比。

设计原则：先正确、可复现、可存储，再谈可视化和实时性；控制台与 GPU 解耦，macOS 上可用样例/同步回来的数据预览；
不破坏现有 `tools/bench.py`、`scripts/bench_serving.py`、`scripts/generate_continuous.py` 的 `--append-log` 能力。

## 1. 最小闭环

```text
Bench 配置(profile)
  → 启动或连接 minisgl 服务
  → 预热(warmup)
  → 并发压测（客户端流式计时） ──同时──▶ 定时抓取服务端 /stats + GPU 资源
  → 生成 RunRecord（配置/元数据/请求级记录/汇总指标/时序）
  → 落 SQLite 索引 + JSON/JSONL 产物
  → 与基线对比（回归判定、退出码）
  → Web 控制台：Run 列表 / 详情 / A-B 对比 / 历史趋势 / Live（可选）
  → 可选：追加 experiments/log.md（兼容 --append-log）
```

## 2. 指标

### 2.1 请求级（客户端观测，核心）

| 指标 | 定义 |
| --- | --- |
| 成功率 / 错误分类 | ok、HTTP 错误、超时、流中断 |
| TTFT p50/p90/p99 | 发出请求 → 首个输出 token（含排队、prefill、网络） |
| ITL p50/p90/p99 | 相邻输出 token 间隔（处理 chunk 合并） |
| TPOT | `(E2EL - TTFT) / (output_tokens - 1)`；单 token 请求按 0 计 |
| E2EL p50/p90/p99 | 端到端延迟 |
| 输出吞吐 tok/s | `sum(completion_tokens) / wall_time` |
| 总吞吐 tok/s | `(sum prompt_tokens + completion_tokens) / wall_time` |
| 请求吞吐 req/s | 成功请求数 / wall_time |
| Goodput | 给定 SLO（TTFT/TPOT/E2EL）下的达标率、good req/s、分指标达成率 |
| Steady-state 解码吞吐 | 满 batch 窗口（全部请求已开始、尚无请求结束）内的 output tok/s |
| 实际 token 数 | 优先取服务端 usage，流式回退为 content chunk 计数 |

### 2.2 引擎 / 服务端指标（`/stats` 快照采样）

- `num_running_reqs`、`num_waiting_reqs`（排队 / prefill 等待）
- KV 使用：已用/空闲页数、token usage 比例
- 前缀缓存命中率（radix cache）、命中 token 数
- 每步 prefill tokens / decode tokens、batch size
- 调度步耗时（scheduler → GPU → 结果处理）、preempt/abort 次数
- 显存 allocated / reserved

### 2.3 资源与环境元数据

- GPU 峰值显存、GPU 利用率、功耗（可选）
- 模型、dtype、GPU 型号、驱动、torch 版本、git commit（含 dirty）
- 全部配置开关：page_size、cache_type、attn backend、chunk size、sched policy、
  max_running_requests、并发数、输入/输出长度、seed、warmup、重复次数
- 正确性门禁：与离线/基线输出一致率（复用 `compare_serving.py` 逻辑）

## 3. 代码结构

```text
python/minisgl/
  metrics/stats.py           # [P2] 调度器计数器 / 快照 / Prometheus 导出
  scheduler/scheduler.py     # [P2] 埋点、stats_snapshot、usage_sink
  scheduler/prefill.py       # [P2] 前缀命中统计
  scheduler/io.py            # [P2] stats 广播、usage 随 DetokenizeMsg 下发
  server/api_server.py       # [P2] GET /stats、/metrics、真实 usage
  server/args.py             # [P2] zmq_stats_addr、--stats-interval

tools/benchkit/              # 压测与闭环（纯 CPU 可测；避免与已有 tools/bench.py 重名）
  schema.py                  # [P1] RunRecord / RequestRecord / MetricSummary（带 schema_version）
  client.py                  # [P1] aiohttp 异步流式客户端，SSE 解析、TTFT/ITL 采集
  datasets.py                # [P1] 合成 prompt / 请求体；后续扩展 random / shared-prefix / JSONL
  aggregate.py               # [P1] 百分位、吞吐、TPOT、goodput；P3 补 steady-state
  store.py                   # [P1] SQLite(runs.sqlite3) + artifacts 目录（P3 自动补列）
  sampler.py                 # [P2] 定时采样 /stats + GPU 资源
  profiles.py                # [P3] Profile 定义、内置 profile 与负载矩阵展开
  server_ctl.py              # [P3] 构造命令、启停 minisgl 子进程、健康检查、日志
  offline.py                 # [P3] 离线引擎基准适配（同 RunRecord schema）
  runner.py                  # [P3] 统一入口 python -m tools.benchkit.runner
  compare.py                 # [P3] 基线对比、回归判定、退出码

console/                     # [P4] 只读 Web 控制台
  __init__.py
  server.py                  # FastAPI：/api/health、/api/runs、/api/runs/{id}、/api/compare + 静态资源
  static/
    index.html               # 单页结构（Runs / Detail / Compare）
    app.js                   # 原生 JS + SVG 图表（零外部依赖，无 node 构建）
    styles.css               # 浅色/深色主题与 dataviz 调色板 CSS 变量
```

### 3.1 存储布局

```text
out/bench/
  runs.sqlite3               # 索引：run_id、时间、model、label、commit、关键 KPI、tags
  runs/<run_id>/
    config.json              # meta + 全部配置
    metrics.json             # 汇总指标
    requests.jsonl           # 逐请求记录
    server_stats.jsonl       # 服务端 + 资源时序采样
  logs/
    server-<ts>-<profile>.log # runner 自动拉起服务时的服务日志
```

`run_id` 形如 `20261220T120000Z-e906eef-serving-c32-in256-out32`（UTC 时间 + commit + label + 关键参数）。
SQLite 只存索引和 KPI 列，明细在 JSON/JSONL；把 `out/bench` 从 GPU 主机同步回 mac 后可直接用控制台查看。

### 3.2 依赖

- `bench` 可选依赖：`aiohttp`（压测客户端）；核心安装不变。
- 控制台复用已有的 `fastapi` / `uvicorn`。
- GPU 资源采样（`pynvml` / `nvidia-smi`）缺失时自动降级为空指标。

## 4. Web 控制台（MVP）

- 只读 SQLite/JSON，默认绑定 `127.0.0.1:8000`
- P4 采用原生 JS + SVG 图表，零外部依赖、无需 node 构建（不引入 ECharts 等大体积资源）
- 页面：
  1. **Runs 列表**：按 model/label/mode/tag/commit 筛选，展示核心 KPI，行可键盘/点击进入详情
  2. **Run 详情**：KPI 卡片、延迟分位柱状图、服务端时序（队列/KV 页/显存/缓存命中率）、请求散点、配置快照、正确性与请求明细
  3. **Compare**：选择 A/B 两个 run、阈值、并排指标表与 delta%、延迟/吞吐对比图、回归标记、配置差异、正确性结果
  4. **Live**（后续可选）：轮询运行中的 run，实时刷新

## 5. 阶段划分

| 阶段 | 内容 | 估时 | 验收 |
| --- | --- | --- | --- |
| P1 数据协议 + 落盘 | schema / store / aggregate；异步流式客户端；`bench_serving.py --record`，保持 `--append-log` 兼容 | 1–2 天 | CPU 假 SSE 服务测试全绿；一次压测产出完整 `run_id` 目录 |
| P2 服务端观测面 | scheduler stats 埋点、`/stats`、`/metrics`、真实 usage 返回；sampler 采样 GPU/资源 | 1–2 天 | 压测时 `server_stats.jsonl` 含运行/排队/KV/cache/显存序列 |
| P3 统一 runner + 负载矩阵 | 一键启停服务并压测；profile 配置；goodput/steady-state；基线对比与回归退出码；离线基准适配 | 2–3 天（需 GPU） | 一条命令跑完启动→预热→压测→落库→对比 |
| P4 Web 控制台 MVP | 控制台 API + 前端页面 + 对比视图 | 2–3 天（可先在 mac 用样例数据） | 浏览器可看列表/详情/对比；API 单测通过 |
| P5 闭环收尾 | baseline 标记、Live 视图、文档与路线图、GPU 全量回归 | 1–2 天 | 文档/测试/`--append-log` 一致；GPU 完整跑通 |

## 6. P1 已实现架构

P1 只覆盖「运行时客户端压测 → 汇总指标 → 结构化落盘 / 日志追加」，不包含服务端 `/stats`、统一 runner、基线对比与 Web 控制台。

### 6.1 模块依赖与分层

```mermaid
flowchart TD
    subgraph CLI["scripts/bench_serving.py"]
        ARGS["parse_args<br/>--record / --append-log / --slo ..."]
        MAIN["main<br/>打印摘要 / 组织 RunRecord"]
        LEGACY["兼容层<br/>RequestResult / summarize /<br/>make_payload / run_load"]
    end

    subgraph KIT["tools/benchkit/"]
        DS["datasets.py<br/>make_prompt / build_chat_payload"]
        CL["client.py<br/>ClientConfig / run_requests"]
        SC["schema.py<br/>RequestRecord / MetricSummary /<br/>RunMeta / RunRecord"]
        AG["aggregate.py<br/>percentile / summarize / parse_slo"]
        ST["store.py<br/>RunStore"]
    end

    LOG["tools/logbook.py<br/>insert_log_entry"]
    DB[("out/bench/runs.sqlite3")]
    ART[("out/bench/runs/&lt;run_id&gt;/<br/>*.json / *.jsonl")]
    MD["experiments/log.md"]

    ARGS --> MAIN
    MAIN -->|ClientConfig| CL
    CL --> DS
    CL --> SC
    MAIN -->|requests, wall_time_s| AG
    AG --> SC
    MAIN -->|RunRecord| ST
    SC --> ST
    ST --> DB
    ST --> ART
    MAIN -->|format_entry| LOG
    LOG --> MD
```

| 模块 | 职责 | 关键接口 | 依赖 |
| --- | --- | --- | --- |
| `tools/benchkit/schema.py` | 版本化数据协议，纯 dataclass + JSON | `RequestRecord`、`MetricSummary`、`RunMeta`、`RunRecord.to_dict/from_dict/to_json/from_json`、`make_run_id`、`format_utc` | 仅标准库 |
| `tools/benchkit/datasets.py` | 构造压测输入 | `make_prompt(input_len)`、`build_chat_payload(...)` | 仅标准库 |
| `tools/benchkit/client.py` | 并发发请求并采集流式时序 | `ClientConfig`、`BenchOutput`、`run_requests(cfg, prompts=None)`、`run_requests_async(...)` | `aiohttp`、`datasets`、`schema` |
| `tools/benchkit/aggregate.py` | 请求记录 → 汇总指标 | `percentile`、`percentile_map`、`parse_slo`、`summarize(requests, wall_time_s, slo_ms)` | `schema` |
| `tools/benchkit/store.py` | 持久化与查询 | `RunStore(root).save/get/list_runs`、`save_record` | `sqlite3`、`schema` |
| `scripts/bench_serving.py` | CLI 入口，组装流程并兼容旧接口 | `main(argv)`、`format_entry`、旧版 `RequestResult/summarize` | 上述模块 + `tools/logbook.py` |

依赖方向严格单向：`schema` / `datasets` 为叶子层（不 import aiohttp/torch），`aggregate` 只依赖 `schema`，`store` 只依赖 `schema`，`client` 只依赖 `datasets + schema`。因此除 `client.py` 外全部可在无 `aiohttp`、无 GPU、无模型的环境下导入和测试。

`scripts/bench_serving.py` 对 `client` 采用**函数内延迟导入**，保留旧的 `RequestResult / summarize / percentile / make_prompt / make_payload / run_load` 接口，避免破坏 `tests/test_bench_serving.py` 与外部脚本。

### 6.2 一次压测的时序

```mermaid
sequenceDiagram
    participant CLI as bench_serving.py
    participant C as client.py
    participant S as OpenAI 兼容服务 minisgl
    participant A as aggregate.py
    participant ST as store.py
    participant L as experiments/log.md

    CLI->>C: run_requests(ClientConfig)
    Note over C: 构造 num_requests 个 payload<br/>（同 prompt，stream/ignore_eos/temperature）
    opt warmup > 0
        C->>S: 串行预热请求 × warmup（记录丢弃）
    end
    C->>C: bench_start = perf_counter()
    par Semaphore(concurrency) 并发
        C->>S: POST /v1/chat/completions (stream=true)
        S-->>C: SSE data: chunk ...
        Note over C: 首个 content chunk → ttft_ms<br/>后续 chunk 间隔 → itl_ms<br/>末帧 usage / finish_reason
    end
    C-->>CLI: BenchOutput(requests, wall_time_s)
    CLI->>A: summarize(requests, wall_time_s, slo_ms)
    A-->>CLI: MetricSummary
    CLI->>CLI: 打印摘要 / 收集 first_error
    opt --record
        CLI->>ST: save(RunRecord)
        ST-->>CLI: artifact_dir
    end
    opt --append-log
        CLI->>L: insert_log_entry(stage, format_entry)
    end
    CLI-->>CLI: exit 0 if failed == 0 else 1
```

**计时口径：**

- `start_s`：拿到信号量、发出 `POST` 前的 `perf_counter()`，相对 `bench_start`；
- `ttft_ms`：首个非空 content chunk 到达时间 − 请求发出时间（含排队、prefill、网络）；
- `itl_ms`：相邻非空 content chunk 到达时间差列表；`latency_ms = end - start`；
- `end_s`：收到 `[DONE]` 或连接关闭时刻；
- `wall_time_s`：预热结束后 `bench_start` 到全部请求完成的墙钟时间，**不含 warmup 与 CLI 处理耗时**；
- 失败请求保留 `error` 与 `latency_ms`，不参与延迟/吞吐统计，但计入 `total` 与 goodput 分母；
- `--no-stream` 时 `ttft_ms == latency_ms`，`itl_ms = []`，token 数优先取 `usage.completion_tokens`，否则按内容长度 `/4` 估算。

**SSE 解析与错误映射（`client.py`）：**

- 仅处理 `data:` 行，忽略注释/空行/非法 JSON；`data: [DONE]` 结束；
- 读取 `choices[0].delta.content` 或 `choices[0].text`；无 choices 的 usage 帧也解析；
- 任意帧出现 `usage.completion_tokens > 0` / `prompt_tokens > 0` 时覆盖 chunk 计数；
- 错误统一写入 `RequestRecord.error`：`HTTP <status>: <body[:200]>`、`no content returned`、`timeout`、`<异常类型>: <消息>`；
- `finish_reason` 取最后一个非空值，便于后续校验 `length` / `stop`。

### 6.3 数据模型

```text
RunRecord (schema_version=1)
├── meta: RunMeta
│   ├── run_id          # <UTC时间>-<短commit>-<label>-<关键参数>
│   ├── created_at      # ISO UTC
│   ├── label / mode / model / git_commit / tags / notes
├── config: dict        # 本轮压测参数与设备信息（base_url、并发、长度、slo_ms ...）
├── summary: MetricSummary
│   ├── ok / failed / total / wall_time_s
│   ├── ttft_ms / itl_ms / tpot_ms / e2el_ms  # 均为 {p50, p90, p99}
│   ├── input_tokens / output_tokens
│   ├── output_throughput_tok_s / total_throughput_tok_s / request_throughput_rps
│   ├── goodput: dict | None      # goodput_slos_ms、good_requests、slo_attainment ...
│   ├── peak_memory_gb: float | None   # P2 填充
│   └── extra: dict
├── requests: list[RequestRecord]
│   └── index / ok / start_s / end_s / latency_ms / ttft_ms / itl_ms
│       / output_tokens / input_tokens / finish_reason / error
├── server_stats: list[dict]   # P1 为空占位，P2 采样写入
└── correctness: dict | None   # P3 正确性门禁预留
```

- `RunRecord.from_dict` 强制校验 `schema_version == 1`，不匹配抛 `ValueError`；
- 各 dataclass 的 `from_dict` 会忽略未知字段，便于后续小版本加字段；
- `make_run_id` 对时间、commit、label、参数做 slug 化，例如 `20261220T120000Z-e906eef-serving-c32-in256-out32`。

### 6.4 存储架构（`store.py`）

SQLite `out/bench/runs.sqlite3` 表 `runs`：

| 列 | 说明 |
| --- | --- |
| `run_id` (PK) | 唯一标识；重跑同名 `run_id` 时 `INSERT OR REPLACE` 覆盖 |
| `schema_version` / `created_at` / `label` / `mode` / `model` / `git_commit` | 检索维度 |
| `tags_json` / `config_json` / `summary_json` | 完整配置、汇总与标签快照 |
| `artifact_dir` | 相对 `out/bench` 的产物目录，便于整体拷贝 |
| `ok` / `failed` / `total` | 请求计数 |
| `ttft_p50_ms` / `ttft_p99_ms` / `itl_p50_ms` / `itl_p99_ms` / `tpot_p50_ms` / `e2el_p50_ms` | 列表页 KPI 列 |
| `output_throughput_tok_s` / `request_throughput_rps` / `wall_time_s` / `peak_memory_gb` | 吞吐与资源 KPI 列 |

产物目录 `out/bench/runs/<run_id>/`：

| 文件 | 内容 |
| --- | --- |
| `config.json` | `schema_version` + `meta` + `config` + `correctness` |
| `metrics.json` | `MetricSummary.to_dict()` |
| `requests.jsonl` | 每行一个 `RequestRecord` |
| `server_stats.jsonl` | 每行一个服务端/资源采样点（P1 为空文件） |

写入顺序：先落四个产物文件，再执行 SQLite upsert；`get(run_id)` 先查 DB 取 `artifact_dir`，再从 JSON/JSONL 还原 `RunRecord`；`list_runs(model=, label=, tag=, limit=)` 按 `created_at DESC, run_id DESC` 返回索引行并附加 `tags` 列表。`server_stats.jsonl` 与 `stdout.log`（runner 阶段）写入职责在 P2/P3 扩展。

### 6.5 CLI 行为与兼容性

`scripts/bench_serving.py` 新增参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--record` | off | 生成 `RunRecord` 并调用 `RunStore.save` |
| `--bench-dir` | `out/bench` | SQLite 与产物根目录 |
| `--run-label` | `serving` | 写入 `RunMeta.label` 与 `run_id` |
| `--tag` | 空 | 可重复，写入 `RunMeta.tags` |
| `--warmup` | `0` | 预热请求数，不计入指标与 `wall_time_s` |
| `--slo` | 无 | `ttft=500,tpot=50,e2el=3000`（ms），触发 goodput 计算 |

保留参数：`--base-url`、`--model`、`--num-requests`、`--concurrency`、`--input-len`、`--output-len`、`--no-stream`、`--timeout`、`--device`、`--append-log`、`--log-path`、`--log-stage`、`--log-note`。`--append-log` 日志条目与原格式一致，并在 `--record` 时额外写入一行 `run_id`，便于日志与产物互查；退出码仍为 `0 = 全部成功`、`1 = 存在失败请求`。

### 6.6 测试架构

| 测试文件 | 覆盖范围 | 是否依赖 aiohttp |
| --- | --- | --- |
| `tests/test_bench_schema.py` | 序列化往返、版本校验、`run_id`/时间格式 | 否 |
| `tests/test_bench_aggregate.py` | 百分位、SLO 解析、吞吐、TPOT、goodput | 否 |
| `tests/test_bench_store.py` | 产物落盘、SQLite 读写、筛选排序、覆盖写 | 否 |
| `tests/test_bench_client.py` | 流式/非流式、usage 覆盖、HTTP/空流错误、并发上限、warmup 排除 | 是（缺失自动 skip） |
| `tests/test_bench_serving.py` | 旧接口兼容 + `--record --append-log` 端到端 | 端到端用例需要 |

`tests/fake_openai_server.py` 提供纯标准库假服务：支持 `stream` / `json` / `error` 三种模式、可配置 token 列表/间隔/usage，并统计 `hits`、`max_active`、`payloads`，使客户端与 CLI 测试无需 GPU 与模型权重。

### 6.7 当前边界与后续扩展点

- `server_stats` / `peak_memory_gb` / `correctness` 字段已在协议中预留，P2/P3 直接填充，不改 `schema_version`；
- `client.py` 的 `run_requests(cfg, prompts=...)` 已接受外部 prompt 列表，P3 可直接接 tokenizer 精确长度、共享前缀或 JSONL 数据集；
- `store.py` 封装了所有 SQLite 访问，P4 控制台直接复用 `RunStore.list_runs/get`，不感知文件布局；
- 若未来出现不兼容字段变更，提升 `SCHEMA_VERSION` 并在 `RunRecord.from_dict` 中做迁移/拒绝。

## 7. P2 已实现架构（服务端观测面）

P2 补齐「服务端可控指标 + 真实 usage + 压测期间采样」，与 P1 的 RunRecord/Store 无缝衔接。

### 7.1 进程与数据流

```mermaid
flowchart LR
    subgraph Sched["调度器进程"]
        SCH["Scheduler<br/>add_request / abort / step / _finish"]
        PRE["PrefillAdder<br/>前缀命中的 cached_len"]
        ST["SchedulerStats<br/>计数器 + 最近步指标"]
        SNAP["Scheduler.stats_snapshot()"]
        PUB["ZmqPubQueue(PUB)<br/>zmq_stats_addr"]
        IO["SchedulerIO<br/>usage map + send_result"]
        SCH --> ST
        PRE --> ST
        SCH --> SNAP
        ST --> SNAP
        SNAP --> PUB
        SCH -->|usage_sink| IO
    end

    subgraph TOK["Tokenizer/Detokenizer 进程"]
        TMSG["DetokenizeMsg<br/>+ prompt/completion_tokens"]
        TW["tokenize_worker"]
        RPLY["UserReply<br/>+ prompt/completion_tokens"]
        TMSG --> TW --> RPLY
    end

    subgraph API["API 进程"]
        SUB["FrontendManager<br/>ZmqAsyncSubQueue"]
        LATEST["latest_stats"]
        R1["GET /stats (JSON)"]
        R2["GET /metrics (Prometheus)"]
        CHAT["chat_completions<br/>流式 include_usage / 非流式 usage"]
        SUB --> LATEST --> R1
        LATEST --> R2
        RPLY --> CHAT
    end

    subgraph BENCH["压测进程 (bench_serving.py)"]
        CLI["bench client"]
        SMP["StatsSampler 线程"]
        REC["RunRecord.server_stats<br/>summary.peak_memory_gb"]
        CLI --> REC
        SMP --> REC
    end

    PUB -->|"PUB/SUB 定时广播"| SUB
    IO -->|"DetokenizeMsg"| TMSG
    CLI -->|"POST /v1/chat/completions"| CHAT
    SMP -->|"GET /stats + GPU 采样"| R1
```

### 7.2 调度器埋点（`SchedulerStats`）

`python/minisgl/metrics/stats.py` 定义低开销计数器与快照构造，`Scheduler` 在关键路径更新：

| 埋点位置 | 更新内容 |
| --- | --- |
| `Scheduler.add_request` | `requests_added` |
| `Scheduler._finish` / `abort_request` | `requests_finished` / `requests_aborted` |
| `PrefillAdder._try_allocate_one` 成功时 | `prompt_tokens_total`、`cache_hit_tokens_total`（前缀匹配长度，只统计首次准入） |
| `Scheduler.step` | 每步耗时、phase、batch_size、prefill/decode token 数、累计步数 |

`Scheduler.stats_snapshot()` 实时读取队列与 KV 状态，生成扁平 JSON 快照：

- 队列：`num_running_reqs`（decode 集合大小）、`num_waiting_reqs`（pending 列表大小）；
- 请求：`requests_added_total` / `requests_finished_total` / `requests_aborted_total`；
- 步级：`steps_total`、`prefill_steps_total`、`decode_steps_total`、`prefill_tokens_total`、`decode_tokens_total`、`last_step_ms`、`avg_step_ms`、`max_step_ms`、`last_phase`、`last_batch_size`；
- KV：`kv_total_pages`、`kv_free_pages`、`kv_used_pages = total - free`、`kv_cache_pages`、`kv_evictable_pages`、`kv_protected_pages`、`kv_token_usage = used / total`；
- 前缀缓存：`prompt_tokens_total`、`cache_hit_tokens_total`、`prefix_cache_hit_rate = hit / prompt`；
- 显存：`gpu_memory_allocated_bytes` / `gpu_memory_reserved_bytes`（CUDA 下调用 `torch.cuda.memory_*`，CPU 为 `None`）；
- 配置：`num_pages`、`page_size`、`max_running_req`、`max_seq_len`、`cache_type`、`sched_policy`；
- 元信息：`available: true`、`timestamp`、`uptime_s`。

### 7.3 进程间广播与 HTTP 观测面

- `ServerArgs` 新增 `zmq_stats_addr = ipc:///tmp/minisgl_5.pid=<pid>` 与 `--stats-interval`（默认 `0.2s`，`<= 0` 关闭广播与端点数据源）；
- 调度器进程创建 `ZmqPubQueue(create=True)`，`serve_forever` 在每步结束、消息处理、空闲超时（`ZmqPullQueue.poll(timeout_ms)`，不增加请求唤醒延迟）时按间隔发布快照；
- API 进程 `FrontendManager.start()` 创建 `ZmqAsyncSubQueue` 后台任务 `_listen_stats`，收到快照后写入 `latest_stats`；
- 路由：
  - `GET /stats`：返回最新 JSON 快照；尚未收到时返回 `{"available": false}`；
  - `GET /metrics`：`render_prometheus(latest_stats)` 输出 `text/plain; version=0.0.4`，指标名统一 `minisgl_*`（如 `minisgl_num_running_reqs`、`minisgl_kv_used_pages`、`minisgl_prefix_cache_hit_rate`、`minisgl_last_step_ms`、显存字节等），`None` 字段跳过；无快照时输出注释 `# no scheduler stats available`。

### 7.4 真实 usage 透传

```text
Scheduler._process_output（请求结束）
  → usage_sink(uid, prompt_tokens=len(state.input_ids), completion_tokens=len(state.output_ids))
  → SchedulerIO._usage[uid] = (prompt, completion)
  → send_result() 构造最后一个 DetokenizeMsg 时带上 prompt_tokens/completion_tokens（并 pop）
  → tokenize_worker 透传到 UserReply
  → API 进程：
       - 非流式：response.usage = {prompt_tokens, completion_tokens, total_tokens}
       - 流式：请求 body 支持 stream_options.include_usage=true，
         在 finish_reason 帧后发送 choices=[] 的 usage 帧
```

- `DetokenizeMsg` / `UserReply` 新增字段默认值为 0，保持旧消息兼容；
- 压测客户端 `build_chat_payload` 在 `stream=true` 时自动附带 `stream_options.include_usage=true`，P1 已支持解析任意帧 usage，因此无需改动汇总逻辑；
- abort / 超长丢弃请求没有完整输出，usage 为 0 或缺失。

### 7.5 压测期间采样（`tools/benchkit/sampler.py`）

- `bench_serving.py` 新增 `--sample-interval`（默认 `0.2s`）；`--record` 时启动后台 `StatsSampler` 线程，压测结束后停止；
- 每次采样：
  - `fetch_server_stats(base_url)`：HTTP GET `/stats`，不可用/非 200/`available=false` 返回 `None`；
  - `sample_gpu_resources()`：优先 `pynvml`，失败回退 `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits`，再失败/无 GPU 返回空；
  - 合并为一条样本，至少包含来源之一：`t_s`（相对采样起点秒）、`sampled_at`（Unix 时间）、服务端快照字段、`gpu_util_percent` / `gpu_mem_used_mb` / `gpu_mem_total_mb` / `gpu_power_w`；
- 样本列表写入 `RunRecord.server_stats` → `server_stats.jsonl`；
- `peak_memory_gb(samples)` 计算峰值显存（优先服务端 `gpu_memory_reserved_bytes`，回退 allocated / 外部 `gpu_mem_used_mb`），写入 `MetricSummary.peak_memory_gb` 与 SQLite `runs.peak_memory_gb`。

### 7.6 P2 测试

| 测试文件 | 覆盖范围 |
| --- | --- |
| `tests/test_metrics_stats.py` | 计数器、快照字段与零值保护、Prometheus HELP/TYPE/数值/跳过 None |
| `tests/test_scheduler_stats.py` | Scheduler 全生命周期埋点、abort、usage_sink、前缀命中（radix）、空闲 KV 完整性 |
| `tests/test_server_stats.py` | `/stats` `/metrics` 路由、ZMQ PUB/SUB 订阅、流式 usage 帧、非流式 usage、SchedulerIO usage 映射、serve_forever 发布与退出 |
| `tests/test_bench_sampler.py` | nvidia-smi 解析、峰值显存计算、`/stats` 拉取、采样合并/跳过空样本 |
| `tests/test_server_args.py` / `test_zmq_ipc.py` / `test_tokenizer_worker.py` | 新地址与参数、poll 语义、usage 字段透传 |
| `tests/test_bench_serving.py` | `--record` 采集 server_stats 并写入 peak_memory_gb |

```bash
# CPU：P2 相关单测（假服务端 / 假后端 / 小模型）
pytest tests/test_metrics_stats.py tests/test_scheduler_stats.py \
       tests/test_server_stats.py tests/test_bench_sampler.py \
       tests/test_bench_serving.py tests/test_tokenizer_worker.py \
       tests/test_server_args.py tests/test_zmq_ipc.py -q

# GPU 主机：启动服务并查看观测面；压测时采样 + 落盘 + 追加 log.md
python -m minisgl --model Qwen/Qwen3-0.6B --device cuda:1 \
    --page-size 16 --cache-type radix --port 1919
curl -s http://127.0.0.1:1919/stats
curl -s http://127.0.0.1:1919/metrics
python scripts/bench_serving.py --base-url http://127.0.0.1:1919 \
    --num-requests 20 --concurrency 20 --input-len 256 --output-len 32 \
    --record --sample-interval 0.2 --append-log --log-stage 6 \
    --log-note "P2 server stats"
```

## 8. P3 已实现架构（统一 Runner + 负载矩阵 + 基线对比）

P3 把压测收敛为一条命令：`profile → 启停/连接服务 → 预热+压测（+采样）→ 落库 → 基线对比 → 退出码`，并新增离线引擎适配与稳态吞吐。

### 8.1 一条命令的数据流

```mermaid
flowchart TD
    P["Profile<br/>内置 smoke/matrix/offline 或 JSON 文件"] --> EX["expand_cases()<br/>bench list 字段笛卡尔积 × repeats"]
    EX --> M{"mode"}

    M -->|serving| CTL{"--base-url?"}
    CTL -->|无| SC["ServerController<br/>python -m minisgl<br/>日志 -> out/bench/logs/"]
    SC -->|GET /v1 健康检查| RUN1
    CTL -->|有| RUN1["execute_serving_run<br/>prompts -> ClientConfig -> run_requests<br/>StatsSampler 并发采样 /stats + GPU"]
    RUN1 --> REC1["aggregate.summarize()<br/>goodput + steady-state + peak_memory"]
    REC1 --> STORE["RunStore.save()<br/>SQLite + runs/<run_id>/"]

    M -->|offline| OFF["build_llm() / 注入 LLM<br/>run_offline_requests()<br/>raw token ids 精确长度"]
    OFF --> REC2["aggregate.summarize()"]
    REC2 --> STORE

    STORE --> BASE["resolve_baseline()<br/>run_id 或 latest（按配置签名匹配）"]
    BASE --> CMP["compare.compare_runs()<br/>latency/throughput/failure 回归阈值"]
    CMP --> OUT["打印摘要/对比表<br/>--append-log 写 experiments/log.md<br/>exit 0 / 1"]
```

### 8.2 模块职责

| 模块 | 职责 |
| --- | --- |
| `tools/benchkit/profiles.py` | `Profile` / `BENCH_DEFAULTS` / `BUILTIN_PROFILES` / `load_profile(spec)` / `Profile.cases()`；bench 中值为 list 的字段做笛卡尔积展开，内置 `smoke`、`matrix`、`offline` |
| `tools/benchkit/server_ctl.py` | `SERVER_ARG_FLAGS` 映射与 `build_server_command()`；`ServerController` 负责启动子进程、日志落盘、`GET /v1` 轮询健康检查、SIGINT→SIGTERM→SIGKILL 优雅停止 |
| `tools/benchkit/runner.py` | CLI `python -m tools.benchkit.runner`：CLI 覆盖 profile、`run_profile()` 编排、`execute_serving_run()` / `execute_offline_run()`、唯一 `run_id`、摘要与日志格式、对比与退出码 |
| `tools/benchkit/offline.py` | `OfflineConfig`、`build_llm()`（ModelScope 模型加载）、`make_offline_prompts()`（精确 `input_len` 的 raw token ids）、`run_offline_requests()`（直接驱动 Scheduler，将 `RequestState` 时间戳/输出转为 `RequestRecord`） |
| `tools/benchkit/compare.py` | 指标方向与回归阈值、`compare_runs()`、`format_compare_table()`、`resolve_baseline()`、独立 CLI `python -m tools.benchkit.compare` |
| `tools/benchkit/datasets.py` | 新增 `make_text_prompts()`（共享前缀 + 确定性后缀）、`make_token_prompts()`（精确 token 数）、`make_exact_chat_prompt(s)()`（tokenizer 构造近似精确 chat prompt） |
| `tools/benchkit/aggregate.py` | 新增 `steady_state_throughput()` 与 `MetricSummary` 的稳态字段 |
| `tools/benchkit/store.py` | 表 `runs` 新增稳态三列，旧库启动时自动 `ALTER TABLE` 补列 |

### 8.3 Profile 配置格式

```json
{
  "name": "custom-matrix",
  "description": "可选说明",
  "mode": "serving",
  "server": {
    "model": "Qwen/Qwen3-0.6B",
    "model_source": "modelscope",
    "device": "cuda",
    "dtype": "bfloat16",
    "page_size": 16,
    "cache_type": "radix",
    "max_running_requests": 50,
    "port": 1919,
    "stats_interval": 0.2
  },
  "bench": {
    "num_requests": [8, 32],
    "concurrency": [1, 4, 16],
    "input_len": 128,
    "output_len": 32,
    "warmup": 1,
    "stream": true,
    "shared_prefix": 0,
    "seed": 0,
    "exact_input": false,
    "slo": {"ttft": 1000, "tpot": 50, "e2el": 5000},
    "sample_interval": 0.2
  },
  "repeats": 1,
  "tags": ["custom"]
}
```

- `bench` 的 list 字段任意组合展开，每个组合生成独立 RunRecord；`repeats > 1` 时同一组合运行多次并在 `run_id` / 配置中记录 `repeat_index`；
- `--concurrency 1,4,16`、`--input-len 128,512` 等 CLI 覆盖支持逗号矩阵；
- `mode=offline` 使用 `offline` 配置段（`model`、`device`、`dtype`、`page_size`、`cache_type`、`max_running_req`、`max_extend_tokens` 等），`bench` 使用 `num_requests/input_len/output_len/warmup/shared_prefix/seed`；
- 常用覆盖参数：`--model/--device/--page-size/--cache-type/--max-running-requests/--attn/--max-extend-tokens/--num-pages/--port/--num-requests/--concurrency/--input-len/--output-len/--warmup/--seed/--shared-prefix/--slo/--sample-interval/--exact-input/--repeats`。

### 8.4 稳态吞吐（steady-state）

`steady_state_throughput(requests)` 从每个成功请求的 `start_s + ttft_ms` 与 `itl_ms` 还原 token 到达时间：

- 窗口：`start = max(各请求首个 token 时间)`，`end = min(各请求末个 token 时间)`；
- 窗口内 token 数：统计 `start < t <= end` 的 token 到达事件（按 `output_tokens / token 次数` 分摊权重）；
- 吞吐 = `window_tokens / (end - start)`；任一成功请求少于 2 个 token、非流式、或 `end <= start` 时返回 `None`；
- 结果写入 `MetricSummary.steady_state_output_throughput_tok_s`、`steady_state_duration_s`、`steady_state_tokens`，并落到 SQLite 对应列；
- `summarize()` 同时保留已有 goodput（`--slo` / profile `slo`）与 TPOT/ITL/TTFT/E2EL。

### 8.5 基线对比与回归判定

- `compare_runs(baseline, candidate, thresholds)` 对比指标：
  - 延迟类（越低越好）：TTFT p50/p99、ITL p50/p99、TPOT p50、E2EL p50/p99；回归条件 `candidate > baseline * (1 + latency_pct)`（默认 `0.10`）；
  - 吞吐类（越高越好）：输出/总吞吐、请求吞吐、稳态吞吐、goodput req/s；回归条件 `candidate < baseline * (1 - throughput_pct)`（默认 `0.10`）；
  - 失败数：`candidate.failed > baseline.failed` 判定回归；另 runner 对任何 `failed > 0` 返回退出码 1；
  - `peak_memory_gb` 仅作为 info 展示，不参与回归；
- 兼容性：`meta.model` 或 `meta.mode` 不一致时 `compatible=false`，结果 `passed=false`；
- `config_diff` 展示配置差异，忽略 `base_url`、`server_log`、`repeat_index`（以及 `server` 内的 host/port/startup_timeout 等）；
- `resolve_baseline(store, candidate, selector)`：`selector` 可为具体 `run_id`，或 `latest`——按 `model + label + mode + config_signature（忽略易变键与 repeat_index）` 查找最近一次历史 run，并排除本次调用中新生成的 run；
- 退出码约定：`0` 全部成功且（若指定 baseline）无回归；`1` 有失败请求 / 回归 / 不兼容 / 基线缺失 / 参数错误；
- 独立对比：`python -m tools.benchkit.compare --baseline latest --candidate <run_id> --bench-dir out/bench`。

### 8.6 离线基准适配

- `execute_offline_run()` / `run_profile()`（`mode=offline`）与在线共用 `MetricSummary / RunRecord / RunStore` 和 `compare`；
- prompt 使用 `make_token_prompts()` 生成精确 `input_len` 的 raw token ids，支持 `shared_prefix` 与确定性 `seed`；
- `run_offline_requests()` 通过 `LLM.scheduler` 直接 `add_request` + `run_until_complete`，开启/关闭 `ignore_eos=True` 固定输出长度，跳过 warmup，最后由 `RequestState.arrival_time / token_times / finished_time / stop_reason` 构造 `RequestRecord`；
- 显存峰值取 `torch.cuda.max_memory_allocated`（CUDA），CPU 为 `None`。

### 8.7 P3 测试

| 测试文件 | 覆盖范围 |
| --- | --- |
| `tests/test_bench_profiles.py` | 内置 profile、矩阵展开、JSON 加载、校验错误 |
| `tests/test_bench_datasets.py` | 文本/共享前缀、精确 token prompt、tokenizer 精确 chat prompt |
| `tests/test_bench_server_ctl.py` | 命令构造、健康检查、真实子进程启停/早退/超时 |
| `tests/test_bench_compare.py` | 指标 delta、延迟/吞吐/失败回归阈值、兼容性、配置签名、latest 解析、CLI 退出码 |
| `tests/test_bench_offline.py` | 小模型离线请求记录、校验、注入 prompts、`run_profile` 离线闭环 |
| `tests/test_bench_runner.py` | 连接已有假服务、矩阵覆盖、latest 回归退出码、真实拉起/停止假服务子进程、精确 prompt、profile 列表/模式切换 |
| `tests/test_bench_aggregate.py` / `test_bench_store.py` | 稳态吞吐窗口与边界、SQLite 新列与旧库迁移 |

```bash
# CPU：P3 相关单测
pytest tests/test_bench_profiles.py tests/test_bench_datasets.py \
       tests/test_bench_server_ctl.py tests/test_bench_compare.py \
       tests/test_bench_offline.py tests/test_bench_runner.py \
       tests/test_bench_aggregate.py tests/test_bench_store.py -q

# GPU 主机：一条命令启动服务 + 压测 + 采样落库 + 基线对比 + 写 log.md
python -m tools.benchkit.runner --profile smoke --bench-dir out/bench \
    --baseline latest --append-log --log-stage 6 --log-note "P3 smoke"
python -m tools.benchkit.runner --profile matrix --bench-dir out/bench \
    --append-log --log-stage 6 --log-note "P3 matrix"
# 复用已启动服务 / 离线引擎
python -m tools.benchkit.runner --profile smoke --base-url http://127.0.0.1:1919
python -m tools.benchkit.runner --profile offline --mode offline
# 独立对比
python -m tools.benchkit.compare --bench-dir out/bench --baseline latest --candidate <run_id>
```

## 9. P4 已实现架构（Web 控制台 MVP）

P4 提供只读 Web 控制台，直接读取 `out/bench` 的 SQLite 与产物，不修改任何 run 数据。

### 9.1 架构

```mermaid
flowchart LR
    subgraph DISK["out/bench"]
        DB["runs.sqlite3<br/>索引 + KPI + summary_json"]
        ART["runs/&lt;run_id&gt;/<br/>config/metrics/requests/server_stats"]
    end

    subgraph SRV["console/server.py (FastAPI)"]
        BE["ConsoleBackend<br/>has_store / list_runs / get_record"]
        API1["GET /api/health"]
        API2["GET /api/runs?model&label&mode&commit&tag&limit"]
        API3["GET /api/runs/{run_id}"]
        API4["GET /api/compare?baseline&candidate&thresholds"]
        STATIC["GET / + /static/*"]
    end

    subgraph WEB["console/static (浏览器)"]
        IDX["index.html"]
        JS["app.js<br/>Runs / Detail / Compare"]
        CSS["styles.css<br/>light/dark 主题变量"]
        CHART["原生 SVG 图表<br/>分组柱状 / 折线 / 散点"]
    end

    DB --> BE
    ART --> BE
    BE --> API1
    BE --> API2
    BE --> API3
    API4 --> BE
    API2 --> JS
    API3 --> JS
    API4 --> JS
    STATIC --> IDX
    STATIC --> JS
    STATIC --> CSS
    JS --> CHART
```

### 9.2 后端 API（`console/server.py`）

- `create_app(bench_dir="out") -> FastAPI`：工厂函数，默认传入 `out`（若直接包含 `runs.sqlite3` 则使用该目录，否则自动识别其下的 `bench/runs.sqlite3`）；测试可传入临时目录；模块级 `app = create_app()` 供 uvicorn 直接加载；
- `ConsoleBackend`：`has_store` 检查 `runs.sqlite3` 是否存在（不存在时列表返回空、详情 404，不创建数据库）；`list_runs()` 复用 `RunStore.list_runs`；`get_record()` 复用 `RunStore.get`；
- 路由：

| 路由 | 说明 |
| --- | --- |
| `GET /api/health` | `{status, bench_dir, has_store}` |
| `GET /api/runs` | 查询参数 `model/label/mode/commit/tag/limit(1..2000)`；返回列表，元素含核心 KPI、`tags`、`summary`（完整 MetricSummary，含 goodput/steady-state）与 `artifact_dir` |
| `GET /api/runs/{run_id}` | 返回 `RunRecord.to_dict()`（meta/config/summary/requests/server_stats/correctness）；不存在 404 |
| `GET /api/compare` | 查询参数 `baseline/candidate/latency_threshold/throughput_threshold`；复用 `compare.compare_runs`，附加 `baseline_meta/candidate_meta` 与双方 `correctness`；缺失 run 返回 404 |
| `GET /`、`/static/*` | 返回单页 `index.html` 与静态资源 |

- CLI：`python -m console.server --host 127.0.0.1 --port 8000`，默认只绑定本机；
- 路由全部只读（GET），不提供任何写入/删除接口；
- `RunStore.list_runs` 同步扩展了 `mode`、`git_commit` SQL 过滤，并在返回行中加入 `summary` 字段供控制台展示 goodput/稳态吞吐。

### 9.3 前端（`console/static/`）

- 单页无构建、无外部资源：`index.html` + `app.js` + `styles.css`；
- **Runs 视图**：顶部一行筛选（模型/Label/Mode/Tag/Commit）→ 表格展示 run_id、时间、mode、模型、label、tags、ok/失败、TTFT/ITL p50·p99、TPOT p50、E2EL p50、输出/稳态吞吐、请求/秒、峰值显存、Goodput 达成率；行支持点击与 Enter 打开详情；
- **Detail 视图**：
  - KPI 卡片（请求数、TTFT/ITL/TPOT/E2EL 分位、输出/稳态吞吐、请求吞吐、峰值显存、Goodput）；
  - 延迟分位分组柱状图（p50/p90/p99 × TTFT/ITL/TPOT/E2EL）；
  - 服务端时序折线图（running/waiting 队列、KV 已用/缓存页、显存、前缀缓存命中率；无采样时显示空态）；
  - 请求散点图（输入 tokens vs TTFT，成功/失败双系列，最近点 hover）；
  - 配置快照 JSON、正确性 JSON、请求明细表（最多展示前 300 条，显示 ITL 中位数等；悬停请求行查看 prompt 预览，点击行打开完整请求详情：完整 prompt / token ids、请求指标、ITL 逐步耗时与原始 JSON）；
- **Compare 视图**：顶部提供与 Runs 相同的筛选行（模型 / Label / Mode / 来源 / 类型 / Tag / Commit），筛选结果实时更新 baseline/candidate 下拉框与数量提示；candidate 仅列出与 baseline 同模型且在 timing 或 token 输出维度可比较的条目，支持交换按钮；选择 baseline/candidate 与延迟/吞吐阈值 → 调 `/api/compare` → PASS/FAIL 结论、对比模式徽标、回归指标徽标（图标+文字，不单靠颜色）、数据属性差异卡片（模型 / Label / Mode / 来源 / 类型逐项对比，标注一致/不同，并给出 timing 与推导指标的口径差异提示）、延迟（ms）与吞吐（tok/s）对比柱状图（两个独立坐标轴图表，避免混单位）、完整指标对比表（Baseline/Candidate/Delta/Delta%/状态）、配置差异表、正确性对比卡片与双方正确性 JSON；
- **图表规范（dataviz）**：采用验证过的默认分类色板（浅色 `#257de0/#f47230/#00b894`，深色 `#338ced/#e76624/#00a888`，三系列全对通过 CVD 校验）；亮色低对比槽位通过图例文字、tooltip 与每个图表的「数据表」折叠表格提供 relief；单系列不显示图例；同一图表仅一个 y 轴；2px 折线、4px 圆角柱顶、柱间 2px 间隙、点标记表面描边；所有图表带 hover tooltip / 最近点高亮，并附可展开数据表；浅色/深色主题由 CSS 变量与 `prefers-color-scheme` 切换；
- **安全**：所有来自后端的文本（run_id、tag、错误信息、配置值）通过 `textContent` / `createTextNode` 插入 DOM，不拼接 innerHTML。

### 9.4 Legacy JSON 只读适配（P4 扩展）

`out/` 除 `bench/` 外还有 `golden/`、`paged/`、`continuous/`、`radix_ps*/`、`stage7_fi/` 下的 `golden.json`，以及 `bench/*_hf.json`。它们不是 `RunRecord` 格式，由 `tools/benchkit/adapters.py` 与 `console/catalog.py` 只读适配后合并展示，不改原始文件、不写入 `runs.sqlite3`。

```mermaid
flowchart LR
    subgraph OUT["out/"]
        BS["bench/runs.sqlite3 + runs/"]
        HF["bench/*_hf.json"]
        GJ["*/<model>/golden.json<br/>(golden/paged/continuous/naive)"]
        NPZ["logits.npz（仅 stat 大小，不加载）"]
    end
    subgraph ADP["tools/benchkit/adapters.py"]
        A1["BenchStore（现有）"]
        A2["HF bench JSON 适配"]
        A3["golden/paged/continuous 适配"]
    end
    CAT["ConsoleCatalog<br/>合并 / 稳定 id / 过滤 / mtime 缓存"]
    API["/api/runs · /api/runs/{id} · /api/compare"]
    UI["Runs / Detail / Compare<br/>来源徽标 · 条件图表 · Cases 表 · 正确性卡片"]
    BS --> A1
    HF --> A2
    GJ --> A3
    NPZ -.-> A3
    A1 --> CAT
    A2 --> CAT
    A3 --> CAT
    CAT --> API --> UI
```

**映射口径**

| 来源 | `artifact_kind` | `timing` | 指标与推导 | 正确性 |
| --- | --- | --- | --- | --- |
| `bench/runs.sqlite3` | `serving` / `offline` | `full` | 原有完整指标 | 原有 `correctness` 字段 |
| `bench/*_hf.json` | `bench-hf` | `full` | 由 `per_request` 重算 p50/p90/p99；`wall_s`、吞吐、峰值显存取 summary；`e2el/tpot` 为推导值 | 无 token ids |
| `golden`（无 timing） | `golden` | `none` | 仅 ok/failed/total；时延指标为空，不画性能图 | 20 条 `output_ids` 可逐 token 对比 |
| `paged`（`decode_ms`） | `paged` | `decode_only` | ITL 取 `decode_ms`；TTFT/TPOT/E2EL 置空；wall/吞吐推导并标注 | 有 `output_ids` |
| `continuous` / `naive` | `continuous` / `naive` | `full` | `ttft_ms/itl_ms`（或 `prefill_ms/decode_ms`）直接使用；`wall/e2e/tpot/吞吐/steady` 为推导并标注 | 有 `output_ids` |

- 稳定 id：`legacy-<kind>-<相对路径slug>`（如 `legacy-continuous-radix_ps4__Qwen__Qwen3-0.6B`）；
- 统一模型在 `RunRecord` 字段外附加 `source`、`artifact_kind`、`source_path`、`capabilities`（`timing/correctness/derived_metrics/has_server_stats/has_logits`）、`cases`、`logits`（文件路径/存在/大小）；
- 缓存：`ConsoleCatalog` 按 `(path, mtime_ns, size)` 缓存解析结果；`logits.npz` 只做 `stat`，不读取二进制内容。

**API 扩展**

- `GET /api/runs` 新增 `source`（`bench_store|legacy_json`）、`kind` 过滤，返回项带 `source/artifact_kind/capabilities/source_path`；
- `GET /api/runs/{run_id}` 支持 `legacy-...` id，返回 `cases/ capabilities/logits/config`；
- `GET /api/compare`：
  - 双方都有 timing 时执行现有延迟/吞吐/失败回归对比，并附加正确性对比；
  - 任一方无 timing（如 `golden`）时 `timing_comparable=false`，跳过性能回归，`comparison_mode=correctness_only`，结果由 token 级匹配决定；
  - `correctness` 返回 `{comparable, matched, total, mismatches:[{id, first_diff, baseline_len, candidate_len}], missing_in_baseline, missing_in_candidate}`；
  - legacy vs legacy 比较时以 `mode=legacy` 放宽不同阶段目录之间的 mode 兼容检查；同模型跨来源（`bench_store` vs legacy continuous/bench-hf）以 `mode=comparable` 允许性能对比；
  - 若双方既无共同 timing 又无可对齐的 token 输出（如 `bench_store` vs 纯 `golden`），返回 `comparison_mode=none` 并在 `incompatibilities` 说明原因、`passed=false`；
  - 前端按同样的兼容规则过滤 candidate 下拉框，确保筛选后选出的 baseline/candidate 组合都可以成功完成对比；
  - 响应新增 `timing_comparable`、`comparison_mode`、`capabilities`，以及 `dimension_diff`（`model/label/mode/source/artifact_kind` 各自的 `{baseline, candidate, same}`）。

**前端扩展**

- Runs：新增「来源 / 类型」列与徽标（`仅正确性` / `decode only` / `含推导`），筛选栏新增来源、类型（Mode 选项按数据动态生成）；
- Detail：顶部适配提示条；`golden` 隐藏时延图表仅显示提示/Cases；`paged` 展示 decode 步耗时图；有 timing 的 legacy 展示分位/散点与「推导」标注；新增 Cases 表、Logits 文件卡（路径+大小）；无请求数据时不渲染空「请求明细」；
- Compare：新增「正确性对比」卡片（匹配数、差异 case 表、缺失 case）；`timing_comparable=false` 时隐藏性能图/指标表并提示仅展示正确性；原有性能对比与配置差异保留。

### 9.5 请求 Prompt 还原（方案 A，只读）

控制台不修改 run 产物，按请求 `index` 按需还原 prompt：

- API：`GET /api/runs/{run_id}` 在每个 request 上附加 `prompt_source`（`artifact` / `derived` / `lazy` / `unavailable`）、`prompt_kind`、`prompt_preview`、`prompt_chars`、`prompt_token_count`、`prompt_reason`；`GET /api/runs/{run_id}/requests/{index}/prompt` 返回完整 `prompt` 或 `token_ids`、`source`、`reason`。
- 还原顺序：产物 request 自带 prompt → legacy `cases[index].prompt`（无 prompt 时回退 `input_ids`）→ 按 `config.bench` 重建：普通 serving 调用 `make_text_prompts`，`exact_input` 调用 `make_exact_chat_prompt(tokenizer, ..., seed+index)` 并懒加载 tokenizer（`PromptResolver` 缓存 tokenizer、失败原因与派生结果），旧 `bench_serving` 配置回退 `make_prompt(input_len)`，offline 重建 `make_token_prompts` token ids；配置不足或 tokenizer 不可用时返回 `unavailable` 与原因。
- 详情列表对 `exact_input` 标记 `lazy`，避免打开详情就触发 tokenizer 加载与全部请求重建；悬停时前端按需请求接口并缓存结果（`state.promptCache`）。offline 展示 token ids，不伪造成文本。
- 前端：`#request-modal` 展示完整请求详情，悬停 tooltip 复用 `#tooltip` 并加宽；所有服务端文本仍通过 `textContent` 插入。

### 9.6 P4 测试

| 测试文件 | 覆盖范围 |
| --- | --- |
| `tests/test_console_api.py` | `/api/health`、`/api/runs` 过滤（含 source/kind）与 limit、`/api/runs/{id}` 详情/404、`/api/compare` 阈值/不兼容/404/422、legacy JSON 列表/详情/正确性对比、空 `bench_dir` 只读、静态资源、HTML↔JS DOM id 一致性、`node --check` 语法、CLI 参数 |
| `tests/test_console_adapters.py` | golden/paged/continuous/bench-hf 适配、指标推导与占位、`capabilities`、logits 只 stat、稳定 id、缓存、非法 JSON 忽略、`compare_cases`/`compare_artifacts` 各模式 |
| `tests/test_console_prompts.py` | serving 文本/共享前缀/seed 还原、旧 bench_serving 回退、exact_input 懒加载与 tokenizer 不可用、offline token ids、legacy cases prompt/input_ids、缺失配置、前端悬停/详情资源 |

```bash
# CPU：控制台测试（含 legacy 适配器 / 假数据 API / 前端语法与 DOM id 校验）
pytest tests/test_console_adapters.py tests/test_console_api.py tests/test_console_prompts.py -q

# GPU 主机或本地：生成示例 run -> 启动控制台预览
python -m tools.benchkit.runner --profile smoke --bench-dir out/bench \
    --append-log --log-stage 6 --log-note "P4 console demo"
python -m console.server --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000/
```

## 10. 关键设计与易错点

1. **客户端/服务端指标分离**：TTFT/ITL 以客户端流式时间为准（含网络与排队），服务端只提供队列、KV、batch 等内部状态。
2. **token 计数精确**：P2 起服务端返回真实 `usage`（`prompt_tokens` / `completion_tokens`）；流式需 `stream_options.include_usage=true`，缺失时客户端回退按 content chunk 计数。
3. **固定输出长度**：默认 `ignore_eos=True`，记录 `finish_reason`，避免提前 EOS 导致不可比。
4. **输入长度精确化**：P3 起离线用 raw token ids 生成精确长度；在线默认近似文本长度（共享前缀/确定性后缀），`exact_input`/tokenizer 可构造近似精确 chat prompt，并始终以服务端返回的真实 `prompt_tokens` 为准。
5. **预热与重复**：warmup 不计入指标；正式指标建议重复 3 次取中位数并记录方差。
6. **steady-state 吞吐**：P3 已按满 batch 窗口（最后首 token → 最先末 token）单独统计，写入 MetricSummary 与 SQLite。
7. **配置与可复现**：seed、负载、模型、commit、全部开关落库；对比只允许同模型/同硬件的 run。
8. **控制台与 GPU 解耦**：控制台、SQLite、客户端测试均可在 mac 运行，不 import torch/CUDA。
9. **保持旧入口可用**：`bench_serving.py` 等继续支持 `--append-log`，底层复用新 schema/store。

## 11. 实施状态

- [x] P1 数据协议 + 落盘（`tools/benchkit/{schema,client,datasets,aggregate,store}.py`，`scripts/bench_serving.py --record`）
- [x] P2 服务端观测面（`metrics/stats.py`、Scheduler 埋点与 `stats_snapshot`、`/stats` + `/metrics`、真实 usage、`sampler.py` + `--sample-interval`）
- [x] P3 统一 runner + 负载矩阵（`profiles.py`、`server_ctl.py`、`runner.py`、`offline.py`、`compare.py`、steady-state、SQLite 迁移）
- [x] P4 Web 控制台 MVP + Legacy JSON 只读适配（`console/server.py` + `console/catalog.py` + `tools/benchkit/adapters.py` + 原生 JS/SVG 单页）
- [ ] P5 闭环收尾
