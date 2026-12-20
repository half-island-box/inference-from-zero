# Bench 闭环与 Web 控制台实施方案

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
  metrics/
    stats.py                 # 引擎侧轻量计数器/快照
  scheduler/loop.py          # 埋点：每步更新 stats（开关控制，关闭时零开销）
  server/api_server.py       # GET /stats（JSON）、GET /metrics（Prometheus 文本）

tools/benchkit/              # 压测与闭环（纯 CPU 可测；避免与已有 tools/bench.py 重名）
  schema.py                  # [P1] RunRecord / RequestRecord / MetricSummary（带 schema_version）
  client.py                  # [P1] aiohttp 异步流式客户端，SSE 解析、TTFT/ITL 采集
  datasets.py                # [P1] 合成 prompt / 请求体；后续扩展 random / shared-prefix / JSONL
  aggregate.py               # [P1] 百分位、吞吐、TPOT、goodput；P3 补 steady-state
  store.py                   # [P1] SQLite(runs.sqlite3) + artifacts 目录
  server_ctl.py              # [P2/P3] 启停 minisgl 子进程、健康检查、抓取 /stats
  sampler.py                 # [P2] 定时采样 /stats + GPU 资源
  runner.py                  # [P3] 统一入口 python -m tools.benchkit.runner
  compare.py                 # [P3] 基线对比、回归判定、退出码

console/                     # [P4] 尚未实现
  server.py                  # FastAPI：/api/runs、/api/runs/{id}、/api/compare、/api/live
  static/                    # 单页前端（ECharts 本地 vendor，无 node 构建）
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
    stdout.log               # 服务日志（runner 阶段）
```

`run_id` 形如 `20261220T120000Z-e906eef-serving-c32-in256-out32`（UTC 时间 + commit + label + 关键参数）。
SQLite 只存索引和 KPI 列，明细在 JSON/JSONL；把 `out/bench` 从 GPU 主机同步回 mac 后可直接用控制台查看。

### 3.2 依赖

- `bench` 可选依赖：`aiohttp`（压测客户端）；核心安装不变。
- 控制台复用已有的 `fastapi` / `uvicorn`。
- GPU 资源采样（`pynvml` / `nvidia-smi`）缺失时自动降级为空指标。

## 4. Web 控制台（MVP）

- 只读 SQLite/JSON，默认绑定 `127.0.0.1:8000`
- 页面：
  1. **Runs 列表**：按 model/commit/label/tag 筛选，展示核心 KPI
  2. **Run 详情**：KPI 卡片、延迟分位/分布、吞吐与并发随时间、服务端指标时序、配置快照、请求散点
  3. **Compare**：选择 A/B 两个 run，并排 delta%、双线图、回归标记、正确性结果
  4. **Live**（二期）：轮询运行中的 run，实时刷新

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

## 7. 关键设计与易错点

1. **客户端/服务端指标分离**：TTFT/ITL 以客户端流式时间为准（含网络与排队），服务端只提供队列、KV、batch 等内部状态。
2. **token 计数精确**：当前服务端 `usage` 返回 0，P2 返回真实 usage；P1 优先读 usage，缺失时流式按 content chunk 计数。
3. **固定输出长度**：默认 `ignore_eos=True`，记录 `finish_reason`，避免提前 EOS 导致不可比。
4. **输入长度精确化**：P1 沿用近似长度合成 prompt；P3 用 tokenizer 构造精确 token 数并记录服务端实际 `prompt_tokens`。
5. **预热与重复**：warmup 不计入指标；正式指标建议重复 3 次取中位数并记录方差。
6. **steady-state 吞吐**：长短请求混合时普通 wall-time 吞吐会被尾部拖低，单独按满 batch 窗口统计（P3）。
7. **配置与可复现**：seed、负载、模型、commit、全部开关落库；对比只允许同模型/同硬件的 run。
8. **控制台与 GPU 解耦**：控制台、SQLite、客户端测试均可在 mac 运行，不 import torch/CUDA。
9. **保持旧入口可用**：`bench_serving.py` 等继续支持 `--append-log`，底层复用新 schema/store。

## 8. 实施状态

- [x] P1 数据协议 + 落盘（`tools/benchkit/{schema,client,datasets,aggregate,store}.py`，`scripts/bench_serving.py --record`）
- [ ] P2 服务端观测面
- [ ] P3 统一 runner + 负载矩阵
- [ ] P4 Web 控制台 MVP
- [ ] P5 闭环收尾
