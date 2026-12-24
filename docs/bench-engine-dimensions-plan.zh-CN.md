# Bench 引擎维度与工作负载改造方案（schema v2）

本文档在现有 Bench 闭环（P1–P4）基础上，按推理引擎组成部分重新设计结果 schema、筛选维度、属性差异对比与工作负载场景。
目标：**每次实验运行都产出带完整引擎配置与工作负载描述的结果，且结果可直接被 Bench 控制台筛选、对比与归因**。

> 约定：本方案暂不要求兼容 `out/` 下已有的 v1 文件；新实验统一写入 schema v2。
> 旧文件仍可通过现有 legacy adapter 只读查看，未记录维度显示为 `unknown / null`，但不作为新实验结果来源。

## 1. 当前实现与需求差距

现有 Bench（P1–P4）能力：
- `RunRecord`（`schema_version=1`）：`meta` / 自由 dict `config` / `MetricSummary` / `RequestRecord` / `server_stats` / `correctness`；
- `MetricSummary`：TTFT/ITL/TPOT/E2EL p50/p90/p99、输出/总吞吐、请求吞吐、goodput、steady-state 吞吐、峰值显存；
- 服务端 `/stats`：运行/等待请求、KV 页使用/缓存页、前缀缓存命中率、prefill/decode tokens、步耗时、torch allocated/reserved；
- 采样器：`/stats` + GPU util/显存/功耗（pynvml 或 nvidia-smi）；
- Runner profile：`num_requests / concurrency / input_len / output_len / warmup / stream / seed / shared_prefix / exact_input / slo / sample_interval` + 矩阵展开；
- 控制台 Runs 筛选：模型、Label、Mode、来源、类型、Tag、Commit；
- Compare 差异卡片：模型、Label、Mode、来源、类型 + timing/推导指标口径提示。

按新需求的差距：

| 维度 | 当前现状 | 缺口 |
| --- | --- | --- |
| 0 工作负载形态 | 只有通用长度/并发字段，无场景语义；无 p95；前缀冷/热未建模 | 引入 `WorkloadSpec`、`scenario` 枚举、场景 profile、精确 token 长度、冷/热阶段、p95 与场景指标 |
| 1 注意力后端 | 服务器参数保留用户输入（如 `auto` / `prefill,decode`），解析后的实际后端未回传 | 启动后返回有效 backend、prefill/decode backend、page_size 等 |
| 2 显存预算 / KV Pool | 有 `memory_ratio`、`num_pages`、`page_size`、KV 页统计、torch 显存、GPU 采样 | 缺启动后显存 headroom、KV token 容量显式字段、KV 峰值利用率、GPU 总显存/峰值占用 |
| 3 并行方式 | 单卡单进程，无字段 | 新增 `ParallelismSpec`（当前 `single`，预留 TP/DP/PP） |
| 4 模型量化 | 未实现，无字段 | 新增 `ModelQuantSpec`（当前 `none`，预留 smoothquant/gptq 等） |
| 5 KV Cache 量化 | 未实现，无字段 | 新增 `KVCacheQuantSpec`（当前 `none`，预留 turboquant 等） |
| 6 KV Cache 内存管理 | 固定 paged KV 池，`cache_type` 为 `naive/radix`；控制台无筛选 | 建模为 `kv_cache.management: paged \| radix`，保留原始 `prefix_cache_type`，加入筛选与差异 |
| 7 调度器模式 | `sched_policy: prefill_first/decode_first/interleave`、chunked prefill、`max_running_req`；服务端无 `--sched-policy` 参数；无 PD | 新增 `SchedulerSpec`，暴露参数/实际值，预留 PD 分离 |
| 8 CUDA Graph | 未实现（仅有 capture buffer 预留接口） | 新增 `CudaGraphSpec` 占位（当前 `enabled=false, max_capture_batch_size=null`） |
| 指标 | 缺 p95、prompt/prefill 吞吐、KV 峰值利用率、显存 headroom、冷/热前缀 TTFT、per-request `cached_tokens` | 扩展 `MetricSummary`、`RequestRecord`、`server_stats` 与 sampler |

核心问题：当前 `config` 是自由 dict，无法保证每次实验都记录一致的引擎维度，也无法按引擎组件做可靠筛选与归因。

## 2. 设计原则

1. **强类型 spec 写入即校验**：新结果只通过 `RunSpec` 产生，字段固定、枚举明确、默认值显式；
2. **实际运行值优先**：以服务端实际解析/分配值为准（如 `auto` 解析后的 attention backend、实际 `num_pages`、启动后 headroom），profile 只是期望输入；
3. **未实现能力占位显式化**：TP/DP、量化、CUDA Graph、PD 分离等用明确默认值占位，后续实现只填真实值，不改 schema；
4. **矩阵可串联**：一次 profile/矩阵展开产生的多个 case 共享 `experiment_id`，便于画并发/长度扫描曲线；
5. **测量口径透明**：区分实测与推导指标，记录 timing 模式、是否采集 server stats/sampler。

## 3. Schema v2

### 3.1 顶层结构

```json
{
  "schema_version": 2,
  "run_id": "20261221T120000Z-abc1234-serving-c16-in1024-out256",
  "experiment_id": "exp-20261221T120000Z-matrix",
  "case_id": "c16-in1024-out256",
  "meta": {
    "created_at": "2026-12-21T12:00:00Z",
    "label": "concurrency_sweep",
    "notes": "",
    "git_commit": "abc1234",
    "tags": ["matrix"],
    "source": "bench_store",
    "source_path": null
  },
  "workload": {
    "scenario": "interactive | long_context | concurrency_sweep | prefix_cache | custom",
    "num_requests": 20,
    "concurrency": 1,
    "input_len": 1024,
    "output_len": 256,
    "shared_prefix_len": 0,
    "cache_state": "cold | warm | mixed | none",
    "arrival_pattern": "closed_loop | poisson",
    "seed": 0,
    "warmup": 1,
    "sweep_axis": {"name": "concurrency", "value": 16}
  },
  "engine": {
    "model": {
      "id": "Qwen/Qwen3-0.6B",
      "dtype": "bfloat16",
      "quantization": {"method": "none", "bits": null, "group_size": null}
    },
    "attention": {
      "backend": "torch | fi | fa | hybrid",
      "prefill_backend": "torch | fi | fa",
      "decode_backend": "torch | fi | fa",
      "page_size": 16,
      "extra": {"flashinfer_use_tensor_cores": null}
    },
    "kv_cache": {
      "management": "paged | radix",
      "prefix_cache_type": "naive | radix | none",
      "page_size": 16,
      "num_pages": 1450,
      "token_capacity": 23200,
      "num_pages_override": null,
      "memory_ratio": 0.9,
      "gpu_memory_utilization": 0.9,
      "quantization": {"method": "none", "bits": null}
    },
    "scheduler": {
      "mode": "continuous_batching | pd_disaggregated",
      "policy": "prefill_first | decode_first | interleave",
      "chunked_prefill": true,
      "max_extend_tokens": 8192,
      "max_running_req": 50,
      "pd_separation": {"enabled": false}
    },
    "parallelism": {
      "type": "single | tp | dp | tp_dp",
      "tp_size": 1,
      "dp_size": 1,
      "pp_size": 1,
      "world_size": 1
    },
    "cuda_graph": {
      "enabled": false,
      "captured_batch_sizes": [],
      "max_capture_batch_size": null
    }
  },
  "environment": {
    "gpu_model": "NVIDIA GeForce RTX 3090",
    "gpu_count": 1,
    "gpu_total_memory_gb": 24.0,
    "driver_version": "...",
    "torch_version": "...",
    "transformers_version": "..."
  },
  "summary": {},
  "requests": [],
  "server_stats": [],
  "correctness": null
}
```

### 3.2 字段来源与规则

| 分组 | 字段 | 来源 |
| --- | --- | --- |
| `engine.attention` | 有效 backend / prefill / decode / page_size | 服务端启动后解析结果（`/api/engine` 或 `/stats` 首帧） |
| `engine.kv_cache` | `management`、`prefix_cache_type`、`page_size`、`num_pages`、`token_capacity`、`num_pages_override`、`memory_ratio`、显存 headroom | 服务端实际参数与 `Engine` 初始化结果；`token_capacity = num_pages * page_size` |
| `engine.scheduler` | mode / policy / chunked_prefill / max_extend_tokens / max_running_req / PD | 服务端实际 Scheduler 配置 |
| `engine.parallelism` | type / tp_size / dp_size / pp_size / world_size | 当前固定 `single, 1, 1, 1, 1`；后续从启动参数与分布式环境读取 |
| `engine.model.quantization` | method / bits / group_size | 当前固定 `none`；后续从模型加载参数读取 |
| `engine.kv_cache.quantization` | method / bits | 当前固定 `none`；后续从 KV 池配置读取 |
| `engine.cuda_graph` | enabled / captured_batch_sizes / max_capture_batch_size | 当前固定 `false / [] / null`；后续由引擎回传实际捕获结果 |
| `workload` | scenario / 并发 / 长度 / 共享前缀 / cache_state / seed 等 | profile + CLI 覆盖；由 runner 统一写入 |
| `environment` | GPU 型号/数量/显存、驱动、torch/transformers | 服务端与 sampler；CPU 测试可填 `null`/`unknown` |

- 枚举值必须合法；未知值写入 `unknown` 并记录告警；
- 数值默认 `null` 表示“尚未实现/未采集”，不伪造成 0；
- 写入端（runner / offline / `bench_serving.py`）必须通过 `spec.py` 校验后再落库。

### 3.3 存储建议

新表 `runs` 增加可筛选的引擎维度列（例如 `scenario / concurrency / input_len / output_len / attention_backend / kv_management / scheduler_mode / scheduler_policy / parallelism_type / model_quant / kv_quant / cuda_graph_enabled / page_size / memory_ratio / num_pages / token_capacity` 等），完整 spec 存 `spec_json`。
新实验可单独使用新的 `runs.sqlite3`（或原路径重置），不复用 v1 表结构。

## 4. 引擎运行期信息采集

### 4.1 服务端

- 新增 `GET /api/engine`（或 `/stats` 中附带静态 engine 快照，启动后只发送一次）：
  - 解析后的 attention backend 与 prefill/decode 拆分（处理 `auto`、混合后端）；
  - `page_size / num_pages / cache_type / prefix_cache_type / max_running_req / max_extend_tokens / sched_policy / memory_ratio`；
  - 启动后显存：GPU 总显存、当前 used/free、KV 池字节数、headroom；
  - 占位配置：`parallelism`、模型量化、KV 量化、`cuda_graph`、`pd_separation`。
- 扩展 `/stats` 采样字段：
  - `kv_used_pages / kv_total_pages / kv_utilization`；
  - `prefill_tokens_total / prefill_time_ms_total`（用于 prefill 吞吐）；
  - `gpu_memory_total_bytes / gpu_memory_used_bytes / gpu_memory_free_bytes / gpu_memory_headroom_bytes`；
  - `prefix_cache_hit_tokens_total / prefix_cache_hit_rate`。
- 扩展请求 usage 字段：返回 `cached_prompt_tokens`（前缀缓存命中 token 数），用于按请求计算命中率与冷/热前缀指标。

### 4.2 采样器

`tools/benchkit/sampler.py` 在现有基础上增加：
- GPU 总显存、免费显存、已用显存（目前已有 used/total，需明确 free/headroom）；
- GPU 利用率、功耗（已有）、可选温度；
- 与服务端 `/stats` 样本合并为统一 `server_stats` 时间序列，供 KV 利用率/显存/队列曲线使用。

## 5. 工作负载场景设计

Profile 拆为 `workload` + `engine` 两段，内置场景模板：

| 场景 | 参数 | 关注指标 |
| --- | --- | --- |
| `interactive` | `concurrency=1`，`input_len≈1024`，`output_len=256`，重复 N 次（建议 ≥20） | TTFT p50/p95/p99、TPOT、ITL、E2EL |
| `long_context` | `input_len=[8192, 16384, 32768, 65536]`，小 `num_requests`/并发；按需调整 `max_seq_len`/`num_pages`/`max_extend_tokens` | TTFT、prompt/prefill 吞吐、KV 利用率、峰值显存/headroom |
| `concurrency_sweep` | `concurrency=[1, 2, 4, 8, 16, 32, 64, 128]`，固定 prompt/output；支持 repeats | 聚合输出吞吐、延迟退化曲线（TTFT/TPOT vs 并发）、KV 利用率、goodput |
| `prefix_cache` | 共享长前缀 `shared_prefix_len`（4K/8K 等）+ 独立 suffix；`cache_state=cold`（未命中首请求）与 `warm`（重复共享前缀）分开运行或分阶段 | 冷/热 TTFT p50/p95、TTFT 加速比、prefix cache 命中率、KV 利用率 |

规则：
- 一次 profile 展开的多个 case 共享 `experiment_id`，每个 case 记录 `case_id` 与 `sweep_axis`，供控制台画扫描曲线；
- 精确输入长度：在线用 tokenizer 构造精确 token 数的 chat prompt（或 raw token 接口）；离线用 raw token ids 生成精确 `input_len`；实际 `prompt_tokens` 仍以服务端 usage 为准；
- `prefix_cache` 场景需要区分请求阶段（`cache_phase`）与 `cached_tokens`；`warm` 运行前需确保前缀已写入缓存（例如先发一次预热/冷请求，或分开 run 并共享服务实例）；
- `interactive` / `concurrency_sweep` 默认使用 exact input 长度与 `ignore_eos=True` 固定输出长度。

## 6. 指标扩展

`MetricSummary` 在现有字段基础上增加/统一为：

- 延迟分位：TTFT / ITL / TPOT / E2EL 均提供 `p50 / p90 / p95 / p99`；
- 吞吐：
  - `output_throughput_tok_s = output_tokens / wall_time`
  - `total_throughput_tok_s = (input + output) / wall_time`
  - `prompt_throughput_tok_s = input_tokens / wall_time`（端到端视角，口径写清）
  - `prefill_throughput_tok_s = prefill_tokens_total / prefill_time_ms_total * 1000`（引擎 prefill 视角）
  - `request_throughput_rps`
  - `steady_state_output_throughput_tok_s`
- Goodput：沿用 SLO（TTFT/TPOT/E2EL）达标率与 goodput req/s；
- KV Cache：
  - `kv.token_capacity`（tokens）
  - `kv.used_tokens_peak` / `kv.utilization_peak` / `kv.utilization_avg`
  - `kv.cache_pages_peak` / `kv.prefix_cache_hit_rate`
- 显存：
  - `memory.gpu_peak_used_gb`
  - `memory.gpu_headroom_gb`（最低空闲显存 / 启动后剩余）
  - `memory.gpu_utilization_pct_peak`
  - `memory.torch_peak_allocated_gb` / `torch_peak_reserved_gb`
- 前缀缓存场景：
  - `prefix_cache.cold_ttft_p50_ms / cold_ttft_p95_ms`
  - `prefix_cache.warm_ttft_p50_ms / warm_ttft_p95_ms`
  - `prefix_cache.ttft_speedup = cold_p50 / warm_p50`
  - `prefix_cache.hit_rate`
- `RequestRecord` 增加：
  - `cached_tokens`（来自服务端 usage）
  - `cache_phase`（`cold | warm | none`）
- 明确 `derived_metrics` / `capabilities` 标注推导值与缺失值，避免与实测混淆。

## 7. 控制台筛选与 Compare 属性差异

### 7.1 Runs 筛选（按引擎组件分组）

**主筛选（引擎 / 工作负载）**
- 工作负载形态：`scenario`、`concurrency`（值或区间）、`input_len`、`output_len`、`cache_state`
- 注意力后端：`attention.backend`（torch / fi / fa / hybrid）
- KV Cache 管理：`paged` / `radix`（可同时筛选 `page_size`、`memory_ratio`、KV 量化）
- 调度器：`scheduler.mode`、`scheduler.policy`、`chunked_prefill`、`cuda_graph` 相关
- 显存 / KV Pool：`page_size`、`memory_ratio`、`num_pages`
- 并行方式：`single / tp / dp / tp_dp`
- 量化：模型量化方法、KV 量化方法
- CUDA Graph：是否开启、最大捕获 batch size

**辅助筛选（实验归类）**
- 模型、Label、Mode、来源、类型、Tag、Commit、`experiment_id`

后端 `/api/runs` 增加对应查询参数；选项由数据动态收集，支持精确值与区间限制（例如 `memory_ratio` / `concurrency`）。

### 7.2 Compare 筛选

Compare 顶部筛选行与 Runs 保持一致（同样分组），筛选后：
- Baseline / Candidate 下拉只展示筛选结果中可比较的条目（同模型，且双方有共同 timing 或可对齐 token 输出）；
- 仍保留交换按钮、阈值输入与对比模式说明。

### 7.3 Compare 属性差异卡片（按引擎组件分组）

替换当前「模型/Label/Mode/来源/类型」5 行卡片，改为分组差异表：

1. **工作负载**：scenario、concurrency、input_len、output_len、num_requests、shared_prefix_len、cache_state
2. **模型与量化**：model、dtype、模型量化 method/bits
3. **注意力**：有效 backend、prefill/decode backend、page_size
4. **KV Cache**：management（paged/radix）、prefix_cache_type、page_size、num_pages、token_capacity、memory_ratio、KV 量化 method/bits
5. **调度器**：mode、policy、chunked_prefill、max_running_req、max_extend_tokens、PD 分离
6. **并行**：type、tp_size、dp_size、pp_size
7. **CUDA Graph**：enabled、max_capture_batch_size
8. **显存预算 / 实际**：memory_ratio、headroom、GPU 峰值使用（来自 summary）
9. **实验归类**：Label、来源、类型、Tag、Commit、来源路径

每行展示 Baseline / Candidate / `✓ 一致` 或 `≠ 不同` 徽标，标题汇总差异项数量；并增加：
- **公平性提示**：工作负载（scenario/concurrency/input_len/output_len/shared_prefix_len）或模型不同时，提示“性能差异不能直接归因于引擎优化”；
- **口径提示**：`timing`、推导指标、是否采集 server_stats/sampler 不同时给出说明。

## 8. API / CLI / 落地影响

- `/api/runs`：新筛选参数（`scenario, concurrency, input_len, output_len, cache_state, attention_backend, kv_management, scheduler_mode, scheduler_policy, parallelism_type, model_quant, kv_quant, cuda_graph_enabled, page_size, memory_ratio, experiment_id ...`）；
- `/api/runs/{id}`：返回 v2 `RunSpec` 全部字段与扩展后的 `summary/requests/server_stats`；
- `/api/compare`：新增 `engine_diff`（按组件分组）或升级 `dimension_diff` 为分组结构；保留 `capabilities` / `comparison_mode` / `correctness`；
- `/api/engine`：服务端静态引擎信息（启动后一次获取，runner 也用它写入结果）；
- CLI/profile：`--scenario`、`--experiment-id`、`--sweep-axis`、`--cache-state`，以及 attention/kv/scheduler/parallelism/quant 覆盖参数；
- 旧 v1 `out/` 数据：可继续通过 legacy adapter 以只读方式查看，维度未知字段显示 `—`/`unknown`，新实验不写 v1。

## 9. 实施阶段

| 阶段 | 内容 | 预估 | 验收 |
| --- | --- | --- | --- |
| A. Schema v2 + 引擎元数据 | `spec.py`（RunSpec/WorkloadSpec/EngineSpec 等）、服务端 `/api/engine` 与 `/stats` 扩展、storage 改造、runner 写入校验 | 1–1.5 天 | CPU fake server 下每个 run 带完整 v2 spec；默认值/枚举/校验有单测 |
| B. 场景与指标 | profile `workload/engine` 拆分、四个内置场景、`experiment_id`、精确 prompt、请求 cached tokens、p95/prompt 吞吐/KV/显存 headroom/冷热 TTFT、sampler 补齐 | 1.5–2 天 | 四个场景的 mock/小模型单测通过；字段与口径文档一致 |
| C. 控制台 | 后端新筛选参数；Runs 分组筛选；Compare 分组差异卡片 + 公平性/口径提示；按 `experiment_id` 的 sweep 曲线（可选） | 1.5–2 天 | API/前端 DOM/JS 测试通过；headless 渲染验证 |
| D. 旧文件适配（可选） | 现有 legacy golden/hf JSON 映射到 v2 的只读兼容层（未知字段填 unknown） | 0.5–1 天 | 旧 `out/` 数据仍可查看，不影响新实验 |

总计约 4–6 人日（不含 GPU 实际压测时间）。

## 10. 待确认的默认决策

1. **性能对比遇到工作负载/模型不一致**：建议仍展示对比，但明确标记“非严格 A/B，不能直接归因”，不禁止对比。
2. **KV Cache 管理映射**：现有 `cache_type` 为 `naive/radix`，建议映射为 `kv_cache.management = paged | radix`，同时保留 `prefix_cache_type` 原始值。
3. **旧文件**：新控制台以 v2 为主，旧 `out/` 文件保留只读适配（字段缺失显示 `unknown/null`），不写回旧格式。

## 11. 实施状态

- [x] A. Schema v2 + 引擎运行期元数据采集
- [x] B. 工作负载场景与指标扩展
- [x] C. 控制台分组筛选与 Compare 组件差异
- [x] D. 旧文件只读适配（legacy adapter 已映射到 v2 结构，未知字段为 unknown/null）

## 12. 实施落点（已完成）

### 12.1 数据流

```mermaid
flowchart TD
    P["Profile（v2：workload / engine）<br/>内置 interactive / long_context /<br/>concurrency_sweep / prefix_cache / offline"] --> C["Profile.cases()<br/>展开矩阵 + 生成 experiment_id / case_id / sweep_axis"]
    C --> M{"mode"}
    M -->|serving| S["ServerController / 已有服务<br/>GET /api/engine + /stats + sampler"]
    M -->|offline| O["离线 LLM（raw token ids）<br/>直接读取 Engine/Scheduler 实际值"]
    S --> SPEC["WorkloadSpec + EngineSpec + EnvironmentSpec<br/>tools/benchkit/spec.py 校验"]
    O --> SPEC
    SPEC --> M2["RequestRecord(cached_tokens/cache_phase)<br/>MetricSummary v2（p95、prompt/prefill 吞吐、<br/>KV 利用率、显存 headroom、冷/热前缀）"]
    M2 --> ST["RunRecord schema_version=2<br/>RunStore（SQLite 维度列 + JSON spec）"]
    ST --> CON["ConsoleCatalog / ConsoleBackend<br/>Runs 分组筛选（工作负载 / 注意力 / KV / 调度 / 并行 / 量化 / CUDA Graph）"]
    CON --> CMP["Compare：按引擎组件展示 component_diff<br/>+ 公平性提示 + 口径提示 + 正确性对比"]
```

### 12.2 代码落点

| 模块 | 变更 |
| --- | --- |
| `tools/benchkit/spec.py` | 新增 `WorkloadSpec`、`EngineSpec`（Model/Attention/KVCache/Scheduler/Parallelism/CudaGraph 子 spec）、`build_*`、`ensure_supported_engine_features`、`build_environment_spec` |
| `tools/benchkit/schema.py` | `SCHEMA_VERSION=2`；`RequestRecord` 增加 `cached_tokens/cache_phase`；`MetricSummary` 增加 p95、`prompt_throughput_tok_s`、`prefill_throughput_tok_s`、`kv/memory/prefix_cache`；`RunRecord` 增加 `experiment_id/case_id/workload/engine/environment`；`RunMeta` 增加 `source/source_path` |
| `tools/benchkit/aggregate.py` | 分位统一 p50/p90/p95/p99；prompt 吞吐；前缀缓存冷/热 TTFT 与命中率；`enrich_summary_with_stats`（KV 利用率/容量、GPU 峰值/headroom/利用率、torch 显存、prefill 吞吐） |
| `tools/benchkit/store.py` | v2 自动补列迁移；新增工作量/引擎维度索引列；`list_runs` 支持全部新维度精确/范围筛选 |
| `tools/benchkit/profiles.py` | `workload/engine` 拆分、内置 `interactive/long_context/concurrency_sweep/prefix_cache`、`num_requests=auto` 并发联动；兼容旧 `server/offline/bench` profile 读取 |
| `tools/benchkit/runner.py` | 生成 `experiment_id/case_id/sweep_axis`；采集 `/api/engine` 运行期实际值覆盖 profile；写入 v2 spec；prefix_cache 阶段标记；CLI 新增 `--scenario/--cache-state/--arrival-pattern/--requests-per-concurrency/--sched-policy/--max-seq-len/--memory-ratio/--model-quantization/--kv-quantization/--parallelism/--experiment-id`；未实现能力显式拒绝 |
| `tools/benchkit/offline.py` | 离线 `RequestRecord` 写入 `cached_tokens`；runner 基于实际 `llm.engine/scheduler` 生成 EngineSpec |
| `scripts/bench_serving.py` | 落盘 v2（workload/engine/environment）+ `enrich_summary_with_stats` |
| `tools/benchkit/client.py` | 解析 usage `cached_prompt_tokens` / `prompt_tokens_details.cached_tokens` |
| `tools/benchkit/sampler.py` | GPU 采样增加 `gpu_mem_free_mb` |
| `tools/benchkit/adapters.py` | legacy golden/paged/continuous/bench-hf 映射出 v2 `workload/engine/environment`；`compare_artifacts` 增加 `component_diff`、`fairness_warning`、`dimension_diff` |
| `python/minisgl/attention/__init__.py` | `describe_attention_backend` 返回实际有效后端（torch/fi/fa/hybrid + prefill/decode） |
| `python/minisgl/metrics/stats.py` | 新增 `prefill_time_ms_total` 计数与 Prometheus 指标 |
| `python/minisgl/scheduler/{scheduler,prefill,utils,io}.py` | 请求 `cached_tokens` 准入记录与完成 usage 透传（4 元组）；`stats_snapshot` 输出完整 engine/environment/显存 headroom/token_capacity/有效 attention 等 |
| `python/minisgl/message/{tokenizer,frontend}.py` + `tokenizer/server.py` | `DetokenizeMsg`/`UserReply` 增加 `cached_tokens` |
| `python/minisgl/server/{args,launch,api_server}.py` | 新增 `--sched-policy`、`GET /api/engine`、usage 增加 `cached_prompt_tokens` |
| `console/catalog.py` + `console/server.py` | 合并 legacy/v2；`/api/runs` 新增全部引擎/负载筛选参数 |
| `console/static/*` | Runs/Compare 分组筛选栏；表格新增工作负载与引擎配置列；Compare 按组件分组差异卡片 + 公平性/口径提示；Compare 候选过滤兼容 v2 字段 |

### 12.3 测试命令

```bash
# CPU：schema v2 / spec / 指标 / 存储 / runner / 离线 / 服务端观测 / 控制台
pytest tests/test_bench_spec.py tests/test_bench_schema.py \
       tests/test_bench_aggregate.py tests/test_bench_store.py \
       tests/test_bench_client.py tests/test_bench_sampler.py \
       tests/test_bench_profiles.py tests/test_bench_datasets.py \
       tests/test_bench_server_ctl.py tests/test_bench_compare.py \
       tests/test_bench_offline.py tests/test_bench_runner.py \
       tests/test_bench_serving.py tests/test_metrics_stats.py \
       tests/test_scheduler_stats.py tests/test_server_stats.py \
       tests/test_console_adapters.py tests/test_console_api.py -q

# GPU 主机：新场景 profile（均兼容 --append-log）
python -m tools.benchkit.runner --profile interactive --append-log --log-stage 6
python -m tools.benchkit.runner --profile long_context --append-log --log-stage 6
python -m tools.benchkit.runner --profile concurrency_sweep --append-log --log-stage 6
python -m tools.benchkit.runner --profile prefix_cache --append-log --log-stage 6
python -m console.server --host 127.0.0.1 --port 8000
```
