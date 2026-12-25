# 实验日志

每次实验追加一条记录。所有性能数字必须绑定：日期、commit、GPU 型号、模型、dtype、固定负载、配置开关。

`python tools/bench.py ... --append-log --log-stage N`（N 为 0–12 任一阶段编号）会自动生成本模板中的大部分字段并插入对应阶段小节；阶段 1 的 `scripts/generate_naive.py` 也支持同样的 `--append-log`。「结论 / 下一步」用 `--log-note` 填写，也可事后手改。

## 六阶段指标总览（阶段 1–6）

> 阶段 0 是 HF 黄金基线（short_32：TTFT p50 68.62 ms、ITL p50 34.96 ms、28.89 tok/s），不计入下表。各阶段负载与硬件并不统一——阶段 1 为 A10 + torch 2.3.1，阶段 0/2–5 为 RTX 3090 + torch 2.11，阶段 6 未记录 GPU 型号（torch 2.14.1+cu126）——因此**跨阶段只看趋势，同阶段内的 on/off 对比才是严格结论**。

| 阶段 | 代表实验 | 负载（请求数 × 输入/输出） | TTFT p50 (ms) | ITL p50 / p99 (ms) | 吞吐 (tok/s) | 峰值显存 (GB) | 同负载对比 / 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | naive 生成（无 KV Cache） | 20 × – / 32 | —（prefill 27.51） | 21.66（单步 decode 均值） / — | — | 1.25 | 每步重算全序列；L=2048 时单步 decode 76.47 ms |
| 2 | paged KV + 批量前向，batch=8 | 8 × 256 / 32 | — | 78.85（decode 均值） / — | — | 0.00\* | batch 1→8：decode 43.77→78.85 ms（1.80×），prefill 52.02→94.77 ms |
| 3 | 连续批处理，串行对照 | 200 × ≤256 / 32 | 41.54 | 40.21 / 54.08 | 23.71 | 0.00\* | 串行基线，wall 269.98 s |
| 3 | 连续批处理，并发 | 200 × ≤256 / 32 | 15071.76 | 291.05 / 378.64 | 166.64 | 0.00\* | wall 38.41 s，相对串行 **7.03×**；TTFT 含排队时间 |
| 3 | 连续批处理，1000 请求并发（3 次） | 1000 × ≤128 / 16 | 43787.99–47702.35 | 281.72–308.72 / 332.76–384.82 | 160.09–175.08 | 0.00\* | wall 91.39–99.95 s，吞吐稳定 |
| 4 | chunked prefill，chunk=512 | 16 × ≤4096 / 32 | 4397.99 | 111.83 / 147.14 | 48.70 | 4.21 | chunk 基准，wall 10.51 s |
| 4 | chunked prefill，chunk=2048 | 同上 | 2086.32 | 82.10 / 252.49 | 63.18 | 4.68 | wall 8.10 s（1.30×） |
| 4 | chunked prefill，chunk=8192 | 同上 | 1218.54 | 87.76 / 667.87 | 68.49 | 6.56 | wall 7.48 s（1.41×），p99 抖动与显存上升 |
| 4 | 32k 长 prompt + 8 并发 decode，chunk=2048 | 9 × 32768+64 / 8 | 7744.26 | 97.67 / 348.75 | 8.49 | 15.41 | wall 8.48 s；分块避免 32k prefill OOM |
| 5 | 4k 共享前缀，naive | 8 × 4160 / 16 | 1263.95 | 75.88 / 1578.22 | 38.56 | 23.17 | 对照组，wall 3.32 s |
| 5 | 4k 共享前缀，radix | 8 × 4160 / 16 | 672.92 | 75.34 / 141.79 | 68.29 | 23.17 | wall 1.87 s（1.78×）；TTFT 1.88×↓、吞吐 1.77×↑、ITL p99 11.1×↓ |
| 5 | 小显存淘汰（num_pages=256） | 200 × ≤512 / 32 | 22822.15 | 114.47 / 136.62 | 133.65 | 2.81 | 显存压力下触发 LRU 淘汰，输出与完整性检查通过 |
| 6 | OpenAI 服务并发（stream） | 20 × ≈256 / 32 | 290.3 | 107.3 / 150.3 | 171.6 | — | wall 3.73 s，ok=20/20；与阶段 3 的 200 请求负载不同，不可直接比较 |

\* 阶段 2/3 的峰值显存原记录为 `0.00`，疑似统计未生效，不代表真实占用；阶段 6 压测未记录峰值显存。

**阶段 6 正确性**：服务端与离线 `LLM.generate` 对比仅 **16/20 文本一致**，mismatch = prompt #0、#7、#8、#17，尚未达到「20 条全部一致」的验收标准；性能数字可用，但正确性验收未通过。

### 趋势结论

- **阶段 1 → 2（KV Cache）**：阶段 1 每步重算全序列，L=2048 时单步 decode 76.47 ms；阶段 2 引入 KV Cache 后，L=128–1024 的单步 decode 稳定在 41–45 ms。两阶段硬件不同，绝对值不可直接比较。
- **阶段 3（连续批处理）**：200 请求并发相对串行 7.03×，1000 请求吞吐稳定在 160–175 tok/s；并发 TTFT 包含排队时间，不能与单请求基线直接对比。
- **阶段 4（chunked prefill）**：chunk 512→2048→8192，TTFT p50 4.40→2.09→1.22 s、吞吐 48.70→63.18→68.49 tok/s，代价是 ITL p99（147→668 ms）与峰值显存（4.21→6.56 GB）上升；32k prompt 必须依赖分块。
- **阶段 5（前缀缓存）**：4k 共享前缀下 radix 相对 naive 的 TTFT 降低 1.88×、吞吐提升 1.77×；ITL p50 几乎不变（75.88→75.34 ms，decode 本身没有变化），但 ITL p99 从 1578 ms 降到 142 ms；小显存下能通过淘汰维持运行。
- **阶段 6（服务化）**：20 并发流式请求吞吐 171.6 tok/s、makespan 3.73 s，TTFT p50 290 ms；但服务端与离线仅 16/20 一致（#0/#7/#8/#17），正确性验收未通过。优先排查方向：服务端与离线的 batch 组合不同带来的 bf16 数值差异、detokenize 尾部字符处理、采样参数是否完全一致。

## 记录模板

```markdown
### YYYY-MM-DD — <实验名> （阶段 N）

- commit:
- GPU / 驱动 / torch / transformers:
- 模型 / dtype:
- 配置:
- 负载:
- 结果: TTFT p50/p95 = … ms；ITL p50/p95/p99 = … ms；吞吐 = … tok/s；峰值显存 = … GB
- 结论 / 下一步:
```

## 阶段 0：环境与黄金基线

### 2026-11-24 — bench: short_32, medium_512x8, long_8k, long_32k, shared_prefix_4k, burst_32, mixed_lengths （阶段 0）

- commit: 6ee3af2 (dirty)
- GPU / 驱动 / torch / transformers: 3090 / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- 配置: backend=hf, seed=0, warmup=1
- 负载: short_32, medium_512x8, long_8k, long_32k, shared_prefix_4k, burst_32, mixed_lengths

| 负载 | 请求数 | 输入长度 | 输出长度 | TTFT p50 (ms) | ITL p50 (ms) | ITL p95 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short_32 | 1 | 32 | 32 | 68.62 | 34.96 | 37.17 | 38.25 | 28.89 | 0.00 |
| medium_512x8 | 8 | 512 | 64 | 77.25 | 33.59 | 37.06 | 42.70 | 29.14 | 0.00 |
| long_8k | 1 | 8192 | 32 | 594.61 | 33.17 | 37.10 | 37.19 | 19.78 | 0.00 |
| long_32k | 1 | 32768 | 16 | 5213.70 | 39.03 | 49.41 | 49.98 | 2.76 | 0.00 |
| shared_prefix_4k | 2 | 4352 | 32 | 286.00 | 34.44 | 36.69 | 37.74 | 24.21 | 0.00 |
| burst_32 | 32 | 128 | 32 | 70.48 | 33.66 | 37.28 | 42.59 | 29.06 | 0.00 |
| mixed_lengths | 8 | 32–4096 | 16–128 | 79.34 | 33.85 | 37.79 | 45.67 | 28.30 | 0.00 |

## 阶段 1：最小生成器

### 2026-11-19 — 代码与 CPU 测试完成（待 GPU 验收）

- commit: 阶段 1 提交（见 `git log`）
- GPU / 驱动 / torch / transformers: 待填
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bf16（CPU 单测使用 tiny Llama/Qwen3，fp32）
- 配置: 纯 PyTorch，`F.scaled_dot_product_attention` + causal mask，无 KV Cache；q/k/v 与 gate/up 仅在加载时融合
- 已完成:
  - `core.py` / `layers/` / `models/` / `engine/`
  - `scripts/generate_naive.py`：输出可与 `tools/compare.py` 直接对比的 JSON/NPZ
- CPU 结果: `pytest tests/test_model.py tests/test_naive_generate.py -q` 全部通过；tiny Llama/Qwen3 前向与 HF fp32 对齐；greedy 输出逐 token 一致
- 待办（GPU）:
  1. `python scripts/generate_naive.py --model Qwen/Qwen3-0.6B --model-source modelscope`
  2. `python tools/compare.py ...`（20 条 prompt 逐 token + logits 容差）
  3. `pytest tests/test_naive_generation.py -m "gpu and slow"`
  4. 跑 `--bench-lengths` 填下表
- 结论: 待 GPU 数字确认后进入阶段 2

### 2026-11-20 — naive 生成（无 KV Cache） （阶段 1）

- commit: 7ed6b5d (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA A10 / driver 550.54.15 / torch 2.3.1+cu121 / transformers 4.55.4
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- 配置: max_tokens=32, ignore_eos=False, seed=0, 20 条固定 prompt（raw token ids）
- 结果: prefill 均值 = 27.51 ms；单步 decode 均值 = 21.66 ms；峰值显存 = 1.25 GB

- 结论 / 下一步: 阶段 1 生成验收

### 2026-11-20 — naive decode 长度扩展 （阶段 1）

- commit: 7ed6b5d (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA A10 / driver 550.54.15 / torch 2.3.1+cu121 / transformers 4.55.4
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- 配置: 无 KV Cache，每步重算全序列；bench_repeats=3
- 负载: prompt 长度 128, 256, 512, 1024, 2048

| prompt 长度 | prefill 耗时 (ms) | 单步 decode（长度 L+1）(ms) |
| --- | --- | --- |
| 128 | 139.41 | 21.64 |
| 256 | 21.96 | 21.11 |
| 512 | 22.17 | 21.57 |
| 1024 | 35.34 | 37.08 |
| 2048 | 74.88 | 76.47 |

## 阶段 2：KV Cache 与批量前向

### 2026-11-24 — paged decode 随 batch size 扩展 （阶段 2）

- commit: 6ee3af2 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache: page_size=16, max_running_req=8
- warmup: 1 次/配置（不计时）
- 配置: 固定 prompt 长度 256，max_tokens=32；greedy，ignore_eos=True

| batch size | prefill (ms) | decode 均值 (ms) | 峰值显存 (GB) |
| --- | --- | --- | --- |
| 1 | 52.02 | 43.77 | 0.00 |
| 2 | 53.26 | 47.62 | 0.00 |
| 4 | 60.86 | 58.53 | 0.00 |
| 8 | 94.77 | 78.85 | 0.00 |

- 结论 / 下一步: 阶段 2 batch 扩展

### 2026-11-24 — paged decode 随序列长度扩展 （阶段 2）

- commit: 6ee3af2 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache: page_size=16, max_running_req=8
- warmup: 1 次/配置（不计时）
- 配置: batch size=1，max_tokens=32；greedy，ignore_eos=True

| prompt 长度 | prefill (ms) | decode 均值 (ms) | 峰值显存 (GB) |
| --- | --- | --- | --- |
| 128 | 42.17 | 45.19 | 0.00 |
| 256 | 43.20 | 41.27 | 0.00 |
| 512 | 69.03 | 40.97 | 0.00 |
| 1024 | 77.34 | 41.24 | 0.00 |

- 结论 / 下一步: 阶段 2 序列长度扩展

### 2026-11-24 — paged KV Cache 批量生成 （阶段 2）

- commit: 6ee3af2 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache: page_size=16, max_running_req=8
- warmup: 1 次/配置（不计时）
- 配置: max_tokens=32, ignore_eos=False, batch≤8, 20 条固定 prompt（3 个 batch）
- 结果: prefill 均值 = 69.07 ms；单步 decode 均值 = 68.37 ms；峰值显存 = 0.00 GB

- 结论 / 下一步: 阶段 2 批量生成验收

## 阶段 3：连续批处理调度器

### 2026-11-24 — 连续批处理并发压测 （阶段 3）

- commit: 6ee3af2 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=1526, max_running_req=50, max_extend_tokens=8192, cache=naive
- warmup: 1 次（不计时）
- 配置: 200 条请求，输入长度 1/4..256，输出 32；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 200 | 38.41 | 15071.76 | 29185.40 | 291.05 | 378.64 | 166.64 | 0.00 |
| 串行 | 200 | 269.98 | 41.54 | 49.04 | 40.21 | 54.08 | 23.71 | 0.00 |
- 相对串行加速: 7.03×

- 结论 / 下一步: 阶段 3 连续批处理并发 vs 串行

### 2026-11-24 — 连续批处理并发压测 （阶段 3）

- commit: 6ee3af2 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=1526, max_running_req=50, max_extend_tokens=8192, cache=naive
- warmup: 1 次（不计时）
- 配置: 1000 条请求，输入长度 1/4..128，输出 16；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 1000 | 96.91 | 46539.50 | 87936.83 | 282.36 | 384.82 | 165.09 | 0.00 |

- 结论 / 下一步: 阶段 3 1000 请求压测

### 2026-11-24 — 连续批处理并发压测 （阶段 3）

- commit: 6ee3af2 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=1526, max_running_req=50, max_extend_tokens=8192, cache=naive
- warmup: 1 次（不计时）
- 配置: 1000 条请求，输入长度 1/4..128，输出 16；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 1000 | 91.39 | 43787.99 | 82715.00 | 281.72 | 332.76 | 175.08 | 0.00 |

- 结论 / 下一步: 阶段 3 1000 请求压测

### 2026-11-24 — 连续批处理并发压测 （阶段 3）

- commit: 6ee3af2 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=1526, max_running_req=50, max_extend_tokens=8192, cache=naive
- warmup: 1 次（不计时）
- 配置: 1000 条请求，输入长度 1/4..128，输出 16；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 1000 | 99.95 | 47702.35 | 90576.74 | 308.72 | 351.57 | 160.09 | 0.00 |

- 结论 / 下一步: 阶段 3 1000 请求压测

## 阶段 4：分块预填充

### 2026-11-24 — 连续批处理并发压测 （阶段 4）

- commit: a12d9a6 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:4) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=1526, max_running_req=50, max_extend_tokens=512, sched_policy=interleave, cache=naive
- warmup: 1 次（不计时）
- 配置: 16 条请求，输入长度 1/4..4096，输出 32；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 16 | 10.51 | 4397.99 | 8245.84 | 111.83 | 147.14 | 48.70 | 4.21 |

- 结论 / 下一步: 阶段 4 chunk=512 长 prompt + 并发 decode

### 2026-11-24 — 连续批处理并发压测 （阶段 4）

- commit: a12d9a6 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:4) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=1526, max_running_req=50, max_extend_tokens=2048, sched_policy=interleave, cache=naive
- warmup: 1 次（不计时）
- 配置: 16 条请求，输入长度 1/4..4096，输出 32；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 16 | 8.10 | 2086.32 | 5826.04 | 82.10 | 252.49 | 63.18 | 4.68 |

- 结论 / 下一步: 阶段 4 chunk=2048 长 prompt + 并发 decode

### 2026-11-24 — 连续批处理并发压测 （阶段 4）

- commit: a12d9a6 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:4) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=1526, max_running_req=50, max_extend_tokens=8192, sched_policy=interleave, cache=naive
- warmup: 1 次（不计时）
- 配置: 16 条请求，输入长度 1/4..4096，输出 32；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 16 | 7.48 | 1218.54 | 4732.11 | 87.76 | 667.87 | 68.49 | 6.56 |

- 结论 / 下一步: 阶段 4 chunk=8192 长 prompt + 并发 decode

### 2026-11-24 — 连续批处理并发压测 （阶段 4）

- commit: fd96108 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:4) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=7376, max_running_req=9, max_extend_tokens=2048, sched_policy=interleave, cache=naive
- warmup: 1 次（不计时）
- 配置: 9 条请求，输入长度 首条 32768 + 64，输出 8；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 9 | 8.48 | 7744.26 | 7744.33 | 97.67 | 348.75 | 8.49 | 15.41 |

- 结论 / 下一步: 阶段 4 32k prompt + 8 并发 decode

## 阶段 5：前缀缓存

### 2026-11-25 — naive cache（阶段 5）

- commit: 4a5e1b7 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=11606, max_running_req=16, max_extend_tokens=2048, sched_policy=prefill_first, cache=naive
- warmup: 1 次（不计时）
- 配置: 8 条请求，输入长度 共享前缀 4096 + 64，输出 16；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 8 | 3.32 | 1263.95 | 2030.31 | 75.88 | 1578.22 | 38.56 | 23.17 |

- 结论 / 下一步: 阶段 5 4k 共享前缀 cache=naive

### 2026-11-25 — 4k 共享前缀 radix cache（阶段 5）

- commit: 4a5e1b7 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=11606, max_running_req=16, max_extend_tokens=2048, sched_policy=prefill_first, cache=radix
- warmup: 1 次（不计时）
- 配置: 8 条请求，输入长度 共享前缀 4096 + 64，输出 16；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 8 | 1.87 | 672.92 | 674.41 | 75.34 | 141.79 | 68.29 | 23.17 |

- 结论 / 下一步: 阶段 5 4k 共享前缀 cache=radix

### 2026-11-25 —  小显存触发淘汰（阶段 5）

- commit: 4a5e1b7 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=256, max_running_req=16, max_extend_tokens=8192, sched_policy=prefill_first, cache=radix
- warmup: 1 次（不计时）
- 配置: 200 条请求，输入长度 1/4..512，输出 32；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 200 | 47.89 | 22822.15 | 41828.34 | 114.47 | 136.62 | 133.65 | 2.81 |

- 结论 / 下一步: 阶段 5 小显存压力淘汰

## 阶段 6：服务化

### 2026-12-02 — 服务化压测 （阶段 6）

- commit: `d4393ff (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.14.1+cu126 / transformers 4.57.3
- 配置: url=http://127.0.0.1:1919 reqs=20 concurrency=20 input≈256 output=32 stream=True
- 结果: ok=20 failed=0 TTFT p50=290.3ms p99=301.7ms ITL p50=107.3ms p99=150.3ms 吞吐=171.6 tok/s makespan=3.73s

- 结论 / 下一步: 阶段 6 服务化基线

### 2026-12-02 — 服务端 / 离线一致性 （阶段 6）

- commit: `d4393ff (dirty)`
- 环境: cuda:2 (cuda:2) / driver 570.153.02 / torch 2.14.1+cu126 / transformers 4.57.3
- 配置: url=http://127.0.0.1:1919 model=Qwen/Qwen3-0.6B max_tokens=16
- 结果: 16/20 文本完全一致，mismatch=[0, 7, 8, 17]

- 结论 / 下一步: 阶段 6 服务端一致性

### 2026-12-20 — 服务化压测 （阶段 6）

- commit: `2b23301 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 配置: url=http://127.0.0.1:1919 reqs=20 concurrency=20 input≈256 output=32 stream=True
- 结果: ok=20 failed=0 TTFT p50=2831.1ms p99=2832.1ms ITL p50=125.4ms p99=304.4ms 吞吐=91.5 tok/s makespan=6.99s
- run_id: `20261220T122550Z-2b23301-serving-c20-in256-out32`

- 结论 / 下一步: P2 server stats

### 2026-12-20 — Bench Runner smoke （阶段 6）

- commit: `e5d9ea7 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261220T133911Z-e5d9ea7-smoke-c2-in64-out8-n4-sp0-seed0`
- 配置: mode=serving profile=smoke reqs=4 concurrency=2 input=64 output=8 warmup=1 slo={'ttft': 500.0, 'tpot': 50.0, 'e2el': 2000.0}
- 结果: ok=4 failed=0 TTFT p50=276.7ms p99=320.2ms ITL p50=37.9ms p99=90.1ms TPOT p50=43.5ms E2EL p50=624.3ms 吞吐=33.1 tok/s steady=n/a tok/s peak_mem=21.13 GB
- goodput: slo_attainment=1.000 good_requests=4

- 结论 / 下一步: P3 smoke

## 阶段 7：高性能注意力后端

### 2026-12-04 — 连续批处理生成 （阶段 7）

- commit: b4dc919 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=128, num_pages=1450, max_running_req=16, max_extend_tokens=8192, sched_policy=prefill_first, cache=naive, attn=fi
- warmup: 1 次（不计时）
- 配置: max_tokens=32, ignore_eos=False, 20 条固定 prompt
- 结果: wall = 12.93 s；TTFT 均值 = 2416.95 ms；ITL 均值 = 308.34 ms；峰值显存 = 22.81 GB

- 结论 / 下一步: 待填

### 2026-12-04 — 连续批处理生成 （阶段 7）

- commit: bbddd59 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=128, num_pages=1450, max_running_req=16, max_extend_tokens=8192, sched_policy=prefill_first, cache=naive, attn=fi
- warmup: 1 次（不计时）
- 配置: max_tokens=32, ignore_eos=False, 20 条固定 prompt
- 结果: wall = 3.34 s；TTFT 均值 = 420.47 ms；ITL 均值 = 53.77 ms；峰值显存 = 22.81 GB

- 结论 / 下一步: 阶段 7 FlashInfer 生成 page_size=128

### 2026-12-04 — 连续批处理并发压测 （阶段 7）

- commit: bbddd59 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=128, num_pages=256, max_running_req=16, max_extend_tokens=8192, sched_policy=prefill_first, cache=naive, attn=torch
- warmup: 1 次（不计时）
- 配置: 32 条请求，输入长度 512，输出 32；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 32 | 8.86 | 2367.91 | 4416.41 | 120.05 | 247.39 | 115.52 | 7.53 |
| 串行 | 32 | 42.84 | 42.09 | 59.15 | 38.40 | 60.50 | 23.90 | 5.18 |
- 相对串行加速: 4.83×

- 结论 / 下一步: 阶段 7 torch 参考基线

### 2026-12-04 — 连续批处理并发压测 （阶段 7）

- commit: bbddd59 (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=128, num_pages=256, max_running_req=16, max_extend_tokens=8192, sched_policy=prefill_first, cache=naive, attn=fi
- warmup: 1 次（不计时）
- 配置: 32 条请求，输入长度 512，输出 32；greedy，ignore_eos=True

| 模式 | 请求数 | wall (s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | ITL p99 (ms) | tok/s | 峰值显存 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 并发 | 32 | 2.98 | 1079.99 | 1848.18 | 36.14 | 117.84 | 343.28 | 7.67 |
| 串行 | 32 | 34.41 | 38.22 | 39.72 | 33.27 | 36.46 | 29.76 | 5.32 |
- 相对串行加速: 11.54×

- 结论 / 下一步: 阶段 7 FlashInfer

## 阶段 8：CUDA Graph

（代码与 CPU 测试完成，待在 GPU 上执行验证并补充数据）

### 2026-12-24 — 连续批处理生成 （阶段 8）

- commit: caef6cb (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=512, max_running_req=16, max_extend_tokens=8192, sched_policy=prefill_first, cache=naive, attn=fi, cuda_graph={'enabled': False, 'captured_batch_sizes': [], 'max_capture_batch_size': None}
- warmup: 1 次（不计时）
- 配置: max_tokens=32, ignore_eos=False, 20 条固定 prompt
- 结果: wall = 3.01 s；TTFT 均值 = 398.64 ms；ITL 均值 = 50.12 ms；峰值显存 = 2.44 GB

- 结论 / 下一步: 阶段 8 graph off 基线

### 2026-12-24 — 连续批处理生成 （阶段 8）

- commit: caef6cb (dirty)
- GPU / 驱动 / torch / transformers: NVIDIA GeForce RTX 3090 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 模型 / dtype: `Qwen/Qwen3-0.6B` / bfloat16（modelscope）
- KV cache / 调度: page_size=16, num_pages=512, max_running_req=16, max_extend_tokens=8192, sched_policy=prefill_first, cache=naive, attn=fi, cuda_graph={'enabled': True, 'captured_batch_sizes': [1, 2, 4, 8, 16, 24, 32], 'max_capture_batch_size': 32}
- warmup: 1 次（不计时）
- 配置: max_tokens=32, ignore_eos=False, 20 条固定 prompt
- 结果: wall = 0.53 s；TTFT 均值 = 113.06 ms；ITL 均值 = 7.63 ms；峰值显存 = 2.47 GB

- 结论 / 下一步: 阶段 8 graph on

### 2026-12-24 — 服务端 / 离线一致性 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda:1 (cuda:1) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- 配置: url=http://127.0.0.1:1919 model=Qwen/Qwen3-0.6B max_tokens=16
- 结果: 16/20 文本完全一致，mismatch=['p00', 'p03', 'p07', 'p08']

- 结论 / 下一步: 阶段 8 服务端一致性

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T120907Z-5f4b9d3-graph-off-c1-in1024-out256-n1-sp0-seed0-r0`
- experiment_id: `exp-stage8-off-b1` case_id: `c1-in1024-out256-n1`
- 配置: mode=offline scenario=custom profile=offline reqs=1 concurrency=1 input=1024 output=256 warmup=1 slo=None
- 结果: ok=1 failed=0 TTFT p50=49.6ms p95=49.6ms p99=49.6ms ITL p50=33.0ms p99=42.2ms TPOT p50=33.6ms E2EL p50=8605.6ms 输出吞吐=29.7 tok/s prompt吞吐=119.0 tok/s steady=29.80 tok/s peak_mem=2.46 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.984375}
- repeats: 1/3

- 结论 / 下一步: 阶段 8 离线 batch=1 graph off

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T120924Z-5f4b9d3-graph-off-c1-in1024-out256-n1-sp0-seed0-r1`
- experiment_id: `exp-stage8-off-b1` case_id: `c1-in1024-out256-n1`
- 配置: mode=offline scenario=custom profile=offline reqs=1 concurrency=1 input=1024 output=256 warmup=1 slo=None
- 结果: ok=1 failed=0 TTFT p50=36.0ms p95=36.0ms p99=36.0ms ITL p50=33.2ms p99=35.2ms TPOT p50=33.3ms E2EL p50=8528.2ms 输出吞吐=30.0 tok/s prompt吞吐=120.1 tok/s steady=30.03 tok/s peak_mem=2.46 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.984375}
- repeats: 2/3

- 结论 / 下一步: 阶段 8 离线 batch=1 graph off

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T120942Z-5f4b9d3-graph-off-c1-in1024-out256-n1-sp0-seed0-r2`
- experiment_id: `exp-stage8-off-b1` case_id: `c1-in1024-out256-n1`
- 配置: mode=offline scenario=custom profile=offline reqs=1 concurrency=1 input=1024 output=256 warmup=1 slo=None
- 结果: ok=1 failed=0 TTFT p50=35.7ms p95=35.7ms p99=35.7ms ITL p50=33.0ms p99=34.9ms TPOT p50=33.1ms E2EL p50=8485.9ms 输出吞吐=30.2 tok/s prompt吞吐=120.7 tok/s steady=30.18 tok/s peak_mem=2.46 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.984375}
- repeats: 3/3

- 结论 / 下一步: 阶段 8 离线 batch=1 graph off

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121040Z-5f4b9d3-graph-on-c1-in1024-out256-n1-sp0-seed0-r0`
- experiment_id: `exp-stage8-on-b1` case_id: `c1-in1024-out256-n1`
- 配置: mode=offline scenario=custom profile=offline reqs=1 concurrency=1 input=1024 output=256 warmup=1 slo=None
- 结果: ok=1 failed=0 TTFT p50=41.0ms p95=41.0ms p99=41.0ms ITL p50=5.1ms p99=5.6ms TPOT p50=5.1ms E2EL p50=1351.8ms 输出吞吐=189.4 tok/s prompt吞吐=757.5 tok/s steady=194.54 tok/s peak_mem=2.49 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.984375}
- repeats: 1/3

- 结论 / 下一步: 阶段 8 离线 batch=1 graph on

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121043Z-5f4b9d3-graph-on-c1-in1024-out256-n1-sp0-seed0-r1`
- experiment_id: `exp-stage8-on-b1` case_id: `c1-in1024-out256-n1`
- 配置: mode=offline scenario=custom profile=offline reqs=1 concurrency=1 input=1024 output=256 warmup=1 slo=None
- 结果: ok=1 failed=0 TTFT p50=41.9ms p95=41.9ms p99=41.9ms ITL p50=5.1ms p99=5.3ms TPOT p50=5.1ms E2EL p50=1336.6ms 输出吞吐=191.5 tok/s prompt吞吐=766.1 tok/s steady=196.94 tok/s peak_mem=2.49 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.984375}
- repeats: 2/3

- 结论 / 下一步: 阶段 8 离线 batch=1 graph on

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121046Z-5f4b9d3-graph-on-c1-in1024-out256-n1-sp0-seed0-r2`
- experiment_id: `exp-stage8-on-b1` case_id: `c1-in1024-out256-n1`
- 配置: mode=offline scenario=custom profile=offline reqs=1 concurrency=1 input=1024 output=256 warmup=1 slo=None
- 结果: ok=1 failed=0 TTFT p50=50.2ms p95=50.2ms p99=50.2ms ITL p50=5.1ms p99=5.5ms TPOT p50=5.1ms E2EL p50=1353.7ms 输出吞吐=189.1 tok/s prompt吞吐=756.5 tok/s steady=195.63 tok/s peak_mem=2.49 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.984375}
- repeats: 3/3

- 结论 / 下一步: 阶段 8 离线 batch=1 graph on

### 2026-12-24 — Experiment Compare offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- baseline_experiment_id: `exp-stage8-off-b1`
- candidate_experiment_id: `exp-stage8-on-b1`
- matched_cases: 1
- status: FAIL
  - c1-in1024-out256-n1: FAIL repeats=(3 vs 3)

- 结论 / 下一步: 阶段 8 离线 batch=1 graph on

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121130Z-5f4b9d3-graph-off-c1-in512-out32-n32-sp0-seed0-r0`
- experiment_id: `exp-stage8-off-b32` case_id: `c1-in512-out32-n32`
- 配置: mode=offline scenario=custom profile=offline reqs=32 concurrency=1 input=512 output=32 warmup=1 slo=None
- 结果: ok=32 failed=0 TTFT p50=373.0ms p95=583.9ms p99=584.1ms ITL p50=45.2ms p99=438.3ms TPOT p50=56.1ms E2EL p50=2039.3ms 输出吞吐=501.8 tok/s prompt吞吐=8028.9 tok/s steady=682.21 tok/s peak_mem=5.39 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.0302734375}
- repeats: 1/3

- 结论 / 下一步: 阶段 8 离线 batch=32 graph off

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121133Z-5f4b9d3-graph-off-c1-in512-out32-n32-sp0-seed0-r1`
- experiment_id: `exp-stage8-off-b32` case_id: `c1-in512-out32-n32`
- 配置: mode=offline scenario=custom profile=offline reqs=32 concurrency=1 input=512 output=32 warmup=1 slo=None
- 结果: ok=32 failed=0 TTFT p50=57.7ms p95=58.7ms p99=58.9ms ITL p50=43.8ms p99=52.5ms TPOT p50=44.2ms E2EL p50=1428.0ms 输出吞吐=716.5 tok/s prompt吞吐=11463.9 tok/s steady=723.94 tok/s peak_mem=5.39 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.96875}
- repeats: 2/3

- 结论 / 下一步: 阶段 8 离线 batch=32 graph off

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121136Z-5f4b9d3-graph-off-c1-in512-out32-n32-sp0-seed0-r2`
- experiment_id: `exp-stage8-off-b32` case_id: `c1-in512-out32-n32`
- 配置: mode=offline scenario=custom profile=offline reqs=32 concurrency=1 input=512 output=32 warmup=1 slo=None
- 结果: ok=32 failed=0 TTFT p50=55.2ms p95=56.0ms p99=56.1ms ITL p50=43.2ms p99=52.9ms TPOT p50=43.6ms E2EL p50=1407.8ms 输出吞吐=726.9 tok/s prompt吞吐=11630.2 tok/s steady=733.38 tok/s peak_mem=5.39 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.96875}
- repeats: 3/3

- 结论 / 下一步: 阶段 8 离线 batch=32 graph off

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121205Z-5f4b9d3-graph-on-c1-in512-out32-n32-sp0-seed0-r0`
- experiment_id: `exp-stage8-on-b32` case_id: `c1-in512-out32-n32`
- 配置: mode=offline scenario=custom profile=offline reqs=32 concurrency=1 input=512 output=32 warmup=1 slo=None
- 结果: ok=32 failed=0 TTFT p50=371.7ms p95=582.3ms p99=582.5ms ITL p50=11.6ms p99=374.2ms TPOT p50=20.9ms E2EL p50=946.2ms 输出吞吐=1081.0 tok/s prompt吞吐=17295.4 tok/s steady=2734.38 tok/s peak_mem=5.41 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.0302734375}
- repeats: 1/3

- 结论 / 下一步: 阶段 8 离线 batch=32 graph on

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121206Z-5f4b9d3-graph-on-c1-in512-out32-n32-sp0-seed0-r1`
- experiment_id: `exp-stage8-on-b32` case_id: `c1-in512-out32-n32`
- 配置: mode=offline scenario=custom profile=offline reqs=32 concurrency=1 input=512 output=32 warmup=1 slo=None
- 结果: ok=32 failed=0 TTFT p50=61.0ms p95=61.9ms p99=62.0ms ITL p50=11.7ms p99=22.4ms TPOT p50=12.0ms E2EL p50=433.9ms 输出吞吐=2354.4 tok/s prompt吞吐=37670.6 tok/s steady=2660.27 tok/s peak_mem=5.41 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.96875}
- repeats: 2/3

- 结论 / 下一步: 阶段 8 离线 batch=32 graph on

### 2026-12-24 — Bench Runner offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121207Z-5f4b9d3-graph-on-c1-in512-out32-n32-sp0-seed0-r2`
- experiment_id: `exp-stage8-on-b32` case_id: `c1-in512-out32-n32`
- 配置: mode=offline scenario=custom profile=offline reqs=32 concurrency=1 input=512 output=32 warmup=1 slo=None
- 结果: ok=32 failed=0 TTFT p50=48.8ms p95=49.6ms p99=49.7ms ITL p50=11.5ms p99=18.9ms TPOT p50=11.9ms E2EL p50=416.2ms 输出吞吐=2454.7 tok/s prompt吞吐=39274.8 tok/s steady=2699.55 tok/s peak_mem=5.41 GB
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.96875}
- repeats: 3/3

- 结论 / 下一步: 阶段 8 离线 batch=32 graph on

### 2026-12-24 — Experiment Compare offline （阶段 8）

- commit: `5f4b9d3 (dirty)`
- baseline_experiment_id: `exp-stage8-off-b32`
- candidate_experiment_id: `exp-stage8-on-b32`
- matched_cases: 1
- status: PASS
  - c1-in512-out32-n32: PASS repeats=(3 vs 3)

- 结论 / 下一步: 阶段 8 离线 batch=32 graph on

### 2026-12-24 — Bench Runner interactive （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121547Z-5f4b9d3-graph-off-c1-in1024-out256-n20-sp0-seed0-r0`
- experiment_id: `exp-stage8-srv-off` case_id: `c1-in1024-out256-n20`
- 配置: mode=serving scenario=interactive profile=interactive reqs=20 concurrency=1 input=1024 output=256 warmup=1 slo={'ttft': 1000.0, 'tpot': 50.0, 'e2el': 20000.0}
- 结果: ok=20 failed=0 TTFT p50=66.5ms p95=75.6ms p99=77.8ms ITL p50=32.9ms p99=41.6ms TPOT p50=33.5ms E2EL p50=8599.6ms 输出吞吐=29.7 tok/s prompt吞吐=118.9 tok/s steady=n/a tok/s peak_mem=2.55 GB
- goodput: slo_attainment=1.000 good_requests=20
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.046875}
- repeats: 1/3

- 结论 / 下一步: 阶段 8 服务化 interactive graph off

### 2026-12-24 — One Batch b1 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121647Z-5f4b9d3-one-batch-b1-in1024-out32` experiment_id: `exp-stage8-ob-off` case_id: `b1-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=0 cuda_graph_bs=None
- 形状: batch=1 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=48.281 p95=48.632 prefill_tok_s=21209.4 decode_step_ms=39.192 p95=41.363 decode_tok_s=25.5

- 结论 / 下一步: 阶段 8 one_batch graph off

### 2026-12-24 — One Batch b2 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121653Z-5f4b9d3-one-batch-b2-in1024-out32` experiment_id: `exp-stage8-ob-off` case_id: `b2-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=0 cuda_graph_bs=None
- 形状: batch=2 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=87.734 p95=104.796 prefill_tok_s=23343.3 decode_step_ms=40.337 p95=44.213 decode_tok_s=49.6

- 结论 / 下一步: 阶段 8 one_batch graph off

### 2026-12-24 — One Batch b4 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121658Z-5f4b9d3-one-batch-b4-in1024-out32` experiment_id: `exp-stage8-ob-off` case_id: `b4-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=0 cuda_graph_bs=None
- 形状: batch=4 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=185.604 p95=189.681 prefill_tok_s=22068.5 decode_step_ms=35.337 p95=44.068 decode_tok_s=113.2

- 结论 / 下一步: 阶段 8 one_batch graph off

### 2026-12-24 — One Batch b8 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121704Z-5f4b9d3-one-batch-b8-in1024-out32` experiment_id: `exp-stage8-ob-off` case_id: `b8-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=0 cuda_graph_bs=None
- 形状: batch=8 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=338.697 p95=355.721 prefill_tok_s=24186.8 decode_step_ms=35.742 p95=37.303 decode_tok_s=223.8

- 结论 / 下一步: 阶段 8 one_batch graph off

### 2026-12-24 — One Batch b16 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121711Z-5f4b9d3-one-batch-b16-in1024-out32` experiment_id: `exp-stage8-ob-off` case_id: `b16-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=0 cuda_graph_bs=None
- 形状: batch=16 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=662.910 p95=687.143 prefill_tok_s=24715.3 decode_step_ms=36.675 p95=38.066 decode_tok_s=436.3

- 结论 / 下一步: 阶段 8 one_batch graph off

### 2026-12-24 — One Batch b32 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121722Z-5f4b9d3-one-batch-b32-in1024-out32` experiment_id: `exp-stage8-ob-off` case_id: `b32-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=0 cuda_graph_bs=None
- 形状: batch=32 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=1355.996 p95=1360.168 prefill_tok_s=24165.3 decode_step_ms=38.470 p95=39.641 decode_tok_s=831.8

- 结论 / 下一步: 阶段 8 one_batch graph off

### 2026-12-24 — One Batch b1 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121739Z-5f4b9d3-one-batch-b1-in1024-out32` experiment_id: `exp-stage8-ob-on` case_id: `b1-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=32 cuda_graph_bs=None
- 形状: batch=1 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=47.250 p95=49.622 prefill_tok_s=21671.8 decode_step_ms=5.221 p95=5.956 decode_tok_s=191.5

- 结论 / 下一步: 阶段 8 one_batch graph on

### 2026-12-24 — One Batch b2 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121740Z-5f4b9d3-one-batch-b2-in1024-out32` experiment_id: `exp-stage8-ob-on` case_id: `b2-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=32 cuda_graph_bs=None
- 形状: batch=2 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=99.926 p95=105.053 prefill_tok_s=20495.2 decode_step_ms=5.849 p95=6.909 decode_tok_s=341.9

- 结论 / 下一步: 阶段 8 one_batch graph on

### 2026-12-24 — One Batch b4 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121741Z-5f4b9d3-one-batch-b4-in1024-out32` experiment_id: `exp-stage8-ob-on` case_id: `b4-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=32 cuda_graph_bs=None
- 形状: batch=4 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=188.137 p95=189.824 prefill_tok_s=21771.3 decode_step_ms=6.516 p95=7.481 decode_tok_s=613.9

- 结论 / 下一步: 阶段 8 one_batch graph on

### 2026-12-24 — One Batch b8 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121744Z-5f4b9d3-one-batch-b8-in1024-out32` experiment_id: `exp-stage8-ob-on` case_id: `b8-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=32 cuda_graph_bs=None
- 形状: batch=8 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=363.513 p95=366.036 prefill_tok_s=22535.6 decode_step_ms=7.621 p95=8.422 decode_tok_s=1049.8

- 结论 / 下一步: 阶段 8 one_batch graph on

### 2026-12-24 — One Batch b16 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121748Z-5f4b9d3-one-batch-b16-in1024-out32` experiment_id: `exp-stage8-ob-on` case_id: `b16-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=32 cuda_graph_bs=None
- 形状: batch=16 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=690.503 p95=694.969 prefill_tok_s=23727.6 decode_step_ms=9.923 p95=10.661 decode_tok_s=1612.5

- 结论 / 下一步: 阶段 8 one_batch graph on

### 2026-12-24 — One Batch b32 （阶段 8）

- commit: `5f4b9d3 (dirty)`
- run_id: `20261224T121756Z-5f4b9d3-one-batch-b32-in1024-out32` experiment_id: `exp-stage8-ob-on` case_id: `b32-in1024-out32`
- 配置: model=Qwen/Qwen3-0.6B device=cuda:1 dtype=bfloat16 attn=fi page_size=16 cache=naive cuda_graph_max_bs=32 cuda_graph_bs=None
- 形状: batch=32 input_len=1024 output_len=32 repeats=3 warmup=1
- 结果: prefill_ms=1346.733 p95=1355.950 prefill_tok_s=24331.5 decode_step_ms=15.385 p95=16.265 decode_tok_s=2080.0

- 结论 / 下一步: 阶段 8 one_batch graph on

### 2026-12-24 — Bench Runner interactive （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T121918Z-5f4b9d3-graph-off-c1-in1024-out256-n20-sp0-seed0-r1`
- experiment_id: `exp-stage8-srv-off` case_id: `c1-in1024-out256-n20`
- 配置: mode=serving scenario=interactive profile=interactive reqs=20 concurrency=1 input=1024 output=256 warmup=1 slo={'ttft': 1000.0, 'tpot': 50.0, 'e2el': 20000.0}
- 结果: ok=20 failed=0 TTFT p50=64.5ms p95=122.3ms p99=129.0ms ITL p50=34.4ms p99=66.8ms TPOT p50=34.7ms E2EL p50=8910.0ms 输出吞吐=25.4 tok/s prompt吞吐=101.5 tok/s steady=n/a tok/s peak_mem=2.55 GB
- goodput: slo_attainment=0.800 good_requests=16
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.06419836956521739}
- repeats: 2/3

- 结论 / 下一步: 阶段 8 服务化 interactive graph off

### 2026-12-24 — Bench Runner interactive （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T122345Z-5f4b9d3-interactive-c1-in1024-out256-n20-sp0-seed0`
- experiment_id: `exp-20261224T121809Z-interactive` case_id: `c1-in1024-out256-n20`
- 配置: mode=serving scenario=interactive profile=interactive reqs=20 concurrency=1 input=1024 output=256 warmup=1 slo={'ttft': 1000.0, 'tpot': 50.0, 'e2el': 20000.0}
- 结果: ok=20 failed=0 TTFT p50=123.5ms p95=130.1ms p99=143.7ms ITL p50=58.4ms p99=83.9ms TPOT p50=60.2ms E2EL p50=15491.4ms 输出吞吐=16.6 tok/s prompt吞吐=66.5 tok/s steady=n/a tok/s peak_mem=2.55 GB
- goodput: slo_attainment=0.000 good_requests=0
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.08506944444444445}

- 结论 / 下一步: 阶段 8 profiler trace

### 2026-12-24 — Bench Runner interactive （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T123254Z-5f4b9d3-graph-on-c1-in1024-out256-n20-sp0-seed0-r0`
- experiment_id: `exp-stage8-srv-on` case_id: `c1-in1024-out256-n20`
- 配置: mode=serving scenario=interactive profile=interactive reqs=20 concurrency=1 input=1024 output=256 warmup=1 slo={'ttft': 1000.0, 'tpot': 50.0, 'e2el': 20000.0}
- 结果: ok=20 failed=0 TTFT p50=68.7ms p95=75.9ms p99=79.8ms ITL p50=5.2ms p99=6.3ms TPOT p50=5.2ms E2EL p50=1391.7ms 输出吞吐=182.7 tok/s prompt吞吐=730.8 tok/s steady=n/a tok/s peak_mem=2.61 GB
- goodput: slo_attainment=1.000 good_requests=20
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.046875}
- repeats: 1/3

- 结论 / 下一步: 阶段 8 服务化 interactive graph on

### 2026-12-24 — Bench Runner interactive （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T123324Z-5f4b9d3-graph-on-c1-in1024-out256-n20-sp0-seed0-r1`
- experiment_id: `exp-stage8-srv-on` case_id: `c1-in1024-out256-n20`
- 配置: mode=serving scenario=interactive profile=interactive reqs=20 concurrency=1 input=1024 output=256 warmup=1 slo={'ttft': 1000.0, 'tpot': 50.0, 'e2el': 20000.0}
- 结果: ok=20 failed=0 TTFT p50=61.7ms p95=69.5ms p99=70.4ms ITL p50=5.2ms p99=6.4ms TPOT p50=5.2ms E2EL p50=1388.5ms 输出吞吐=184.1 tok/s prompt吞吐=736.3 tok/s steady=n/a tok/s peak_mem=2.61 GB
- goodput: slo_attainment=1.000 good_requests=20
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.046875}
- repeats: 2/3

- 结论 / 下一步: 阶段 8 服务化 interactive graph on

### 2026-12-24 — Bench Runner interactive （阶段 8）

- commit: `5f4b9d3 (dirty)`
- 环境: cuda (cuda) / driver 570.153.02 / torch 2.11.0+cu128 / transformers 4.57.3
- run_id: `20261224T123353Z-5f4b9d3-graph-on-c1-in1024-out256-n20-sp0-seed0-r2`
- experiment_id: `exp-stage8-srv-on` case_id: `c1-in1024-out256-n20`
- 配置: mode=serving scenario=interactive profile=interactive reqs=20 concurrency=1 input=1024 output=256 warmup=1 slo={'ttft': 1000.0, 'tpot': 50.0, 'e2el': 20000.0}
- 结果: ok=20 failed=0 TTFT p50=58.7ms p95=61.9ms p99=71.7ms ITL p50=5.0ms p99=6.2ms TPOT p50=5.0ms E2EL p50=1335.0ms 输出吞吐=190.1 tok/s prompt吞吐=760.4 tok/s steady=n/a tok/s peak_mem=2.61 GB
- goodput: slo_attainment=1.000 good_requests=20
- prefix_cache: {'cold_ttft_p50_ms': None, 'cold_ttft_p95_ms': None, 'warm_ttft_p50_ms': None, 'warm_ttft_p95_ms': None, 'ttft_speedup': None, 'hit_rate': 0.046875}
- repeats: 3/3

- 结论 / 下一步: 阶段 8 服务化 interactive graph on

### 2026-12-24 — Experiment Compare interactive （阶段 8）

- commit: `5f4b9d3 (dirty)`
- baseline_experiment_id: `exp-stage8-srv-off`
- candidate_experiment_id: `exp-stage8-srv-on`
- matched_cases: 1
- status: PASS
  - c1-in1024-out256-n20: PASS repeats=(2 vs 3)

- 结论 / 下一步: 阶段 8 服务化 interactive graph on

## 阶段 9：重叠调度

（代码与 CPU 测试完成，待在 GPU 上执行验证并补充数据）

## 阶段 10：张量并行

（待开始）

## 阶段 11：MoE 与自定义 Kernel

（待开始）

## 阶段 12：剖析与验收

（待开始）
