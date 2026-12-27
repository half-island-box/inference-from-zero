# GPU 优化验证流程（Bench Schema v2）

本文档定义本仓库**每实现一个新优化后，在 GPU 主机上必须执行的验证流程与实验矩阵**。
目标：把「改动 → 正确性 → 性能 A/B → 瓶颈归因 → 实验归档」固化为可重复、可回溯、可门禁的标准流程。

适用范围：
- 推理引擎优化：attention 后端/kernel、调度器、chunked prefill、前缀缓存、CUDA Graph、KV Pool/显存预算、并行（TP/DP）、模型/KV 量化、PD 分离等；
- 也适用于影响性能的服务化/框架改动（HTTP 层、ZMQ、tokenizer 等）。

前置约定：
- 所有新优化必须保留**可一键关闭的开关**（CLI flag 或环境变量），并在 schema v2 `engine`（或 `workload`/`config`）中记录实际生效值，保证 Compare 的 `component_diff` 能解释差异；
- 性能数字必须绑定：日期、commit、GPU 型号、模型/dtype、固定负载、全部引擎配置；
- 所有 GPU 验证/压测命令必须兼容 `--append-log`，实验结论写入 `experiments/log.md`；
- 正确性未通过前，不进入性能验收。

---

## 1. 总体流程：四道门

```mermaid
flowchart TD
    G0["Gate 0 Preflight<br/>CPU 单测 / lint / mypy / 开关与 spec 字段检查"]
    G1["Gate 1 正确性<br/>GPU 功能测试 + 20 条固定 prompt 对齐<br/>feature on/off 输出一致 + 边界用例"]
    G2["Gate 2 性能 A/B<br/>最小场景集 + 特性场景矩阵 × 3 重复<br/>Compare 回归阈值 + 公平性检查"]
    G3["Gate 3 归因与剖析<br/>/stats 时序 + component_diff + profiler + 单 batch 微基准 + ablation"]
    G4["Gate 4 归档与验收<br/>out/bench/<exp>、experiments/log.md、报告、tag"]

    G0 --> G1 --> G2
    G2 -->|通过| G4
    G2 -->|异常/需解释收益| G3 --> G4
```

### 1.1 Gate 0：Preflight

```bash
pytest -q
black --check . && ruff check . && mypy python/minisgl
```

检查项：
1. 新优化有独立开关（如 `--cache-type`、`--attn`、`--sched-policy`、新 flag 或 `MINISGL_*` 环境变量），默认值保持上一阶段行为；
2. 开关与涉及的新引擎维度能写入 schema v2 `engine`（如 attention backend / kv_cache / scheduler / parallelism / quantization / cuda_graph），无法自动采集时至少写入 `config`；
3. 涉及新维度时，同时补充 `tools/benchkit/spec.py` 校验、存储列/筛选与测试；
4. 单元测试与 CPU 测试覆盖开关 on/off 及非法配置拒绝。

### 1.2 Gate 1：正确性（必须先全部通过）

目标是**先证明优化不改变语义**。必跑项：

1. **GPU 功能测试**：运行本特性对应测试及相邻回归：
   ```bash
   pytest tests/test_flash_attention_backend.py -m gpu -q
   pytest tests/test_continuous_generation.py -m gpu -q
   pytest -m "gpu and slow" -q
   ```
2. **黄金基线对齐**（token 级 + logits 级）：
   - 离线生成/连续批处理：与 `out/golden/Qwen__Qwen3-0.6B/golden.json` 对比，greedy 输出须逐 token 完全一致；bf16 logits `max_abs_diff < 1e-2`，fp32 调试 `< 1e-3`；
   - 服务化：与离线 `LLM.generate` 逐 prompt 对比（20 条固定 prompt 全部一致）：
     ```bash
     python -m minisgl --model Qwen/Qwen3-0.6B --device cuda:1 \
         --page-size 16 --cache-type radix --port 1919
     python scripts/compare_serving.py --base-url http://127.0.0.1:1919 \
         --offline-model Qwen/Qwen3-0.6B --device cuda:1 --max-tokens 16 \
         --limit 20 --concurrency 20 --append-log --log-stage N
     ```
3. **特性 on/off 一致性**：
   - 同一 seed、同一 prompt 分别跑开关关闭/开启，greedy 输出逐 token 一致；
   - 量化方案（模型量化 / KV 量化）按精度基准评估（perplexity/任务指标/logits 容差），不要求逐 token 完全一致，但必须与基线做定量对比。
4. **Runner 正确性门禁（推荐一次命令打通 Gate 1 + 2）**：
   - `--correctness-check golden`：离线运行固定 prompt 与 `out/golden/<model>/golden.json` 逐 token 对比（含可选 logits 容差）；
   - `--correctness-check serving-offline`：服务化前先生成离线参考输出，再与服务端 `/v1/chat/completions` 逐 prompt 对比文本；
   - `--correctness-check outputs`：保存固定 prompt 输出（`runs/<run_id>/correctness_outputs.jsonl`），用于 baseline/candidate 输出级 A/B 对比；
   - 结果写入 `RunRecord.correctness`，失败时默认跳过性能压测并退出码 1（`--force-bench` 可强制执行性能），compare 会自动比对双方输出；
   ```bash
   python -m tools.benchkit.runner --profile offline \
       --correctness-check golden \
       --correctness-golden-path out/golden/Qwen__Qwen3-0.6B/golden.json \
       --append-log --log-stage N
   python -m tools.benchkit.runner --profile interactive \
       --correctness-check serving-offline --base-url http://127.0.0.1:1919 \
       --append-log --log-stage N
   ```
5. **边界与不变量**：
   - EOS / `ignore_eos`、`max_tokens=0`、超长 prompt、chunk 边界；
   - `page_size` ∈ {1, 4, 16, 32, 64, 128}、batch 大小变化、abort/cancel、连续动态到达；
   - `--attn` 混合后端（`fi,fa`）与 `auto` 回退路径；
   - 空闲时 `free_pages + used_pages == num_pages`、page_size>1 时空闲槽位页对齐（`MINISGL_CHECK_INTEGRITY`）。

### 1.3 Gate 2：性能 A/B

#### 1.3.1 环境控制

- 独占 GPU，记录并固定：GPU 型号/数量、驱动、torch/transformers 版本、模型/dtype、`git_commit`（schema v2 `environment`/`meta` 自动记录）；
- 预热：profile 中 `warmup >= 1`（历史 `--warmup` 默认 1）；压测客户端 warmup 不计入指标；
- 重复：`--repeats 3`；同一 case 的重复共享 `case_id`，runner 自动写入 `out/bench/aggregates/<experiment_id>/<case_id>.json`，输出 median/mean/min/max/std/cv，Compare/实验级对比使用中位数 summary，并在 cv 超过 10% 时给出 `variance_warnings`；
- 每个实验独立 `bench-dir` 或独立 `experiment_id`，避免混入历史数据；
- 禁止在压测期间运行其他 GPU 任务；必要时记录功耗/温度（sampler 已采集 `gpu_power_w`、`gpu_util_percent`、`gpu_mem_*`）。

#### 1.3.2 最小必跑集

每个优化至少覆盖：

- `interactive`：c=1，input≈1024，output=256，看单请求 TTFT / TPOT / ITL；
- `concurrency_sweep`：并发 1→128，看聚合吞吐、延迟退化曲线、KV 利用率；
- `offline` 或 `tools/bench.py --load all`：排除服务化/HTTP 开销，看引擎自身表现；
- 再按优化类型补跑下表场景。

#### 1.3.3 按优化类型的实验矩阵

| 优化类型 | 必跑 profile / 场景 | 核心指标 | 额外检查 |
| --- | --- | --- | --- |
| 注意力后端/kernel（torch/fi/fa/混合） | `interactive`、`long_context`、`concurrency_sweep` | TTFT、TPOT/ITL p50/p95/p99、prefill 吞吐、输出吞吐 | logits/token 对齐；`page_size` 切换；`auto` 回退 |
| 调度器（continuous batching、chunked prefill、overlap） | `concurrency_sweep`、`long_context`、`interactive` | 聚合吞吐、延迟退化曲线、TTFT/ITL p95/p99、goodput | 队列 `num_waiting_reqs`、step 耗时、KV 利用率 |
| 前缀缓存（naive → radix） | `prefix_cache`（cold/warm）、共享前缀流量 `concurrency_sweep` | cold vs warm TTFT p50/p95、TTFT 加速比、缓存命中率 | 冷启动不退化；KV 页/显存占用 |
| CUDA Graph / capture batch | `interactive`、`smoke`/小 batch、低并发 `concurrency_sweep` | ITL/TPOT p50/p95、decode 步耗时、吞吐 | 大 batch 回退路径正确；记录 `max_capture_batch_size` |
| 显存预算 / KV Pool / page_size | `long_context`（8K/16K/32K/64K）、高并发 `concurrency_sweep` | KV 利用率峰值/均值、token capacity、GPU 峰值/headroom、TTFT/吞吐 | OOM/准入行为、page_size 对齐、完整性检查 |
| 并行（TP/DP/PP） | `interactive`、`concurrency_sweep`、`long_context` | 每 GPU 吞吐、扩展效率、TPOT/TTFT、通信开销 | 输出相对单卡在容差内一致；`tp/dp/pp/world_size` 写入 engine spec |
| 模型量化 / KV Cache 量化 | `interactive`、`concurrency_sweep`、`long_context` | 吞吐、显存 headroom、KV 容量、延迟 | 精度基准（perplexity/任务指标/logits 容差）；方法/位宽写入 spec |
| PD 分离 | `concurrency_sweep`、`long_context`、混合流量 | prefill/decode 各自的 TTFT/ITL、goodput、负载均衡 | 池利用率、取消/失败处理、输出一致性 |

> 说明：当前 `long_context` 默认扫描 8K/16K/32K/64K，若目标模型上下文长度或显存不足，可在 profile/CLI 调整 `input_len` 与 `max_seq_len`/`num_pages`，但必须在实验记录中注明。

##### 1.3.4 标准命令模板

```bash
# 统一 bench store（baseline/candidate 用不同 experiment_id 区分）
EXP=out/bench

# 1) baseline（feature off；--optimization-* 写入优化模块元数据，供控制台配对筛选）
python -m tools.benchkit.runner --profile prefix_cache \
    --bench-dir $EXP --experiment-id exp-base --run-label base --cache-type naive \
    --repeats 3 --tag baseline \
    --optimization-module prefix_cache --optimization-variant off \
    --optimization-pair-id prefix-cache-pair --optimization-switch cache_type=naive \
    --append-log --log-stage 5 --log-note "baseline: naive prefix cache"

# 2) candidate（feature on；按 case_id 自动匹配 baseline 实验，支持 matrix 多 case）
python -m tools.benchkit.runner --profile prefix_cache \
    --bench-dir $EXP --experiment-id exp-cand --run-label cand --cache-type radix \
    --repeats 3 --tag candidate --baseline-experiment exp-base \
    --optimization-module prefix_cache --optimization-variant on \
    --optimization-pair-id prefix-cache-pair --optimization-switch cache_type=radix \
    --append-log --log-stage 5 --log-note "candidate: radix prefix cache"

# 也可以用 --baseline-experiment latest[:profile] 选择最近一次同 profile 实验
```

四个内置场景 profile 的通用压测命令：

```bash
python -m tools.benchkit.runner --profile interactive    --bench-dir $EXP --append-log --log-stage N
python -m tools.benchkit.runner --profile long_context   --bench-dir $EXP --append-log --log-stage N
python -m tools.benchkit.runner --profile concurrency_sweep --bench-dir $EXP --append-log --log-stage N
python -m tools.benchkit.runner --profile prefix_cache   --bench-dir $EXP --append-log --log-stage N
```

独立对比：

```bash
# 单 run 对比（兼容旧用法）
python -m tools.benchkit.compare --bench-dir $EXP \
    --baseline <BASE_RUN_ID> --candidate <CAND_RUN_ID>
# 实验级对比（按 case_id 自动配对全部 case，按重复中位数判定）
python -m tools.benchkit.compare --bench-dir out/bench \
    --baseline-experiment exp-base --candidate-experiment exp-cand \
    --append-log --log-stage N
python -m tools.benchkit.compare --bench-dir out/bench --list-experiments
```

> 实验级对比会在 `out/bench/experiments/<experiment_id>.json` 写 manifest，按 `case_id` 对齐并检查 workload/model 公平性；缺失 case 会列出并判 FAIL。单 run `--baseline latest` 仍按配置签名匹配，feature 开关变化时请用 `--baseline-experiment`。

#### 1.3.5 回归判据（当前 Compare 默认门禁）

- **正确性**：Gate 1 全部通过；不通过不进入性能验收；
- **延迟**：TTFT / ITL / TPOT / E2EL 的 p50/p95/p99 恶化 > `--latency-threshold`（默认 10%）判回归；kernel/底层优化建议收紧到 3–5%；
- **吞吐**：output / total / prompt / 稳态吞吐、goodput（`request_goodput_rps`）下降 > `--throughput-threshold`（默认 10%）判回归；
- **失败**：任何 `failed > 0` 退出码 1；
- **公平性**：`fairness_warning` 必须为空（模型、scenario、并发、输入/输出长度、共享前缀、cache_state 一致），否则该对比不能作为性能归因；
- **资源**：GPU headroom 不得降到危险水位；KV 利用率/缓存页变化必须能解释；
- **方差**：3 次重复结果波动应在可接受范围，结论取中位数/稳定值。

### 1.4 Gate 3：归因与剖析

当收益低于预期、p99 退化或需要解释收益来源时：

1. 查看 `/stats` / `/metrics` 时间序列：
   `num_waiting_reqs`、`last_step_ms`、`prefill_tokens_total / prefill_time_ms_total`、`kv_used_pages`、`gpu_memory_headroom_bytes`、`prefix_cache_hit_rate`；
2. 用 Compare 的「引擎组件配置差异」（`component_diff`）确认差异只在目标维度（避免把 page_size/memory_ratio/调度策略变化误归因）；
3. 单 batch 固定形状微基准（对齐 SGLang `bench_one_batch`）：
   ```bash
   python -m tools.benchkit.one_batch --model Qwen/Qwen3-0.6B --device cuda:1 \
       --attn fi --page-size 16 --batch-sizes 1,4,16,32 \
       --input-len 1024 --output-len 32 --warmup 1 --repeat 3 \
       --bench-dir out/bench --append-log --log-stage N
   # 或者直接使用内置 profile（batch 1/4/16/32, input 1024, output 32）
   python -m tools.benchkit.runner --profile one_batch --append-log --log-stage N
   ```
   生成 `one_batch` scenario 的 RunRecord（`summary.one_batch` 含 prefill/decode 单步 median/p95 与吞吐），控制台可查看/对比；
4. Profiler 钩子：
   ```bash
   # 单 batch 直接导出 torch profiler chrome trace（prefill 或 decode 单步）
   python -m tools.benchkit.one_batch --batch-sizes 1 --input-len 1024 --output-len 32 \
       --profile-trace-dir out/profiles --profile-step prefill --append-log --log-stage N
   # 服务化：runner 自动对首个 case 调用 /start_profile、/stop_profile，trace 路径写入 run.config.profile_trace
   python -m tools.benchkit.runner --profile interactive \
       --profile-trace-dir out/profiles --append-log --log-stage N
   # 也可手动调用服务端接口
   curl -X POST http://127.0.0.1:1919/start_profile -H 'Content-Type: application/json' \
       -d '{"trace_dir":"out/profiles"}'
   curl -X POST http://127.0.0.1:1919/stop_profile
   curl -s http://127.0.0.1:1919/stats   # 查看 profile_active / profile_trace_path
   ```
   也可用 `nsys profile --trace=cuda,nvtx python -m tools.benchkit.one_batch ...` 做外部 kernel 归因；
5. 做 ablation：一次只改一个开关（backend、page_size、cache_type、graph、chunk size、max_running_req 等），量化每个因素的贡献。

### 1.5 Gate 4：归档与验收

- 每个优化一个实验目录/`experiment_id`，保留 baseline/candidate 全部 run 的 SQLite 索引与 `runs/<run_id>/`（config/metrics/requests/server_stats）；
- 通过 `--append-log --log-stage N` 写入 `experiments/log.md`，包含：日期、commit、GPU 型号/驱动/torch、模型与 dtype、负载、关键配置、指标（TTFT/ITL p50/p99、p95、吞吐、goodput、KV/显存）、结论/下一步；
- 在控制台 Compare 保留一份 baseline/candidate 对比视图（含组件差异与公平性提示）；
- 达标后提交代码并打 tag；若优化无效或只在特定场景有效，也要记录结论与数据。

---

## 2. 与 SGLang benchmark 的对应关系

| SGLang 实践 | 本仓库对应 | 状态 / 计划 |
| --- | --- | --- |
| `bench_serving`（OpenAI 压测、TTFT/TPOT/ITL、goodput） | `tools/benchkit/runner.py` + `scripts/bench_serving.py` + schema v2 | 已具备；新增 p95、冷热前缀、KV/显存 headroom |
| 数据集 random / generated-shared-prefix | `datasets.py`（text/token/exact）、`prefix_cache` 场景 | 已有共享前缀；`random-range-ratio`/mooncake 等后续可扩展 |
| `bench_offline_throughput` | `--profile offline`、`tools/bench.py --load all` | 已具备 |
| `bench_one_batch`（单 batch 固定形状延迟） | `tools/benchkit/one_batch.py`、`--profile one_batch` | 已具备：prefill/decode 单步 median/p95 与吞吐，写入 schema v2 |
| profiler（nsys / torch profiler） | `/start_profile`/`/stop_profile`、runner `--profile-trace-dir`、one_batch `--profile-trace-dir` | 已具备：scheduler 导出 chrome trace，控制台/run config 记录路径 |
| CI 性能回归与报告 | `tools/benchkit.compare` 阈值 + 退出码 + 控制台 Compare | 已具备：重复聚合(Aggregate) + 实验级 baseline 匹配 + 正确性输出对比 |

---

## 3. 工具补齐状态（原缺口已闭合）

1. **重复聚合**：`repeats.py` + `runner --repeats N` 自动生成 `aggregates/<experiment_id>/<case_id>.json`（median/mean/min/max/std/cv），compare 使用中位数 summary 并输出 `variance_warnings`；控制台显示重复徽标与实验 case 聚合。
2. **实验级 baseline 匹配**：`experiments.py` 写 `experiments/<experiment_id>.json` manifest；`runner --baseline-experiment <id|latest[:profile]>` 与 `compare --baseline-experiment/--candidate-experiment` 按 `case_id` 自动配对全部 case，检查公平性、缺失 case 与重复方差；控制台 Compare 支持“单 Run / 实验聚合”两种模式。
3. **正确性门禁集成**：`correctness.py` + `runner --correctness-check {golden,serving-offline,outputs}` 写入 `RunRecord.correctness` 与 `runs/<id>/correctness_outputs.jsonl`；失败默认跳过性能并退出 1；Compare 自动按输出做 token/text 级正确性对比；`scripts/compare_serving.py` 复用同一实现。
4. **单 batch 微基准 + profiler 钩子**：`one_batch.py`（CLI / `one_batch` profile）固定形状测量 prefill/decode 单步；one_batch 与服务端均支持 torch profiler chrome trace（`/start_profile`、`/stop_profile`、`start_profile()/stop_profile()`），trace 路径写入 run config 与 stats。

对应测试：

```bash
pytest tests/test_bench_repeats.py tests/test_bench_experiments.py \
       tests/test_bench_correctness.py tests/test_bench_one_batch.py \
       tests/test_scheduler_profiler.py tests/test_console_experiments.py -q
```

---

## 4. 附录：单次优化验收 Checklist

```text
[ ] Gate 0：CPU 测试 / lint / mypy 通过；feature flag 与 engine spec 字段已登记
[ ] Gate 1：特性 GPU 测试通过；`--correctness-check golden/serving-offline/outputs` 全部 PASS；边界用例通过
[ ] Gate 2：基线/候选同 GPU、同模型、同 workload；warmup ≥1；repeats=3（聚合 cv/方差 warnings 可接受）
[ ] Gate 2：最小集（interactive + concurrency_sweep + offline/对应场景）已跑完
[ ] Gate 2：`--baseline-experiment` 实验级对比退出码 0；无 fairness_warning；p50/p95/p99、吞吐、goodput、显存/KV 均达标
[ ] Gate 3：异常项已通过 /stats、component_diff、profiler trace/one_batch 微基准、ablation 解释
[ ] Gate 4：run/Aggregate/experiment manifest 落库、experiments/log.md 已记录、控制台对比已保存；commit/tag 完成
```
