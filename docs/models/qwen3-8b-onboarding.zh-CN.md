# 接入 Qwen3-8B（单卡 RTX 4090）方案

本文档是基于 `docs/models/dense-model-onboarding.zh-CN.md` 的具体落地计划，目标是在单张 **RTX 4090（24 GiB）** 上接入 `Qwen/Qwen3-8B`（BF16），并作为后续多卡 TP（`Qwen3-14B` / `Qwen3-32B`）的 **TP=1 单卡对照组基线**。

---

## 1. 可行性与兼容性结论

基于当前仓库代码，接入 `Qwen/Qwen3-8B` **不需要改动模型结构代码**：

- **架构匹配**：`Qwen3ForCausalLM` 已在 `python/minisgl/models/__init__.py` 注册，模型结构与 `Qwen3-0.6B` 完全同构（`python/minisgl/models/qwen3.py`）；
- **RoPE 匹配**：使用标准默认 RoPE，满足 `python/minisgl/layers/rotary.py` 中 `rope_type == "default"` 与 `rotary_dim == head_dim`；
- **Weight 加载匹配**：`python/minisgl/models/weight.py` 支持多 shard safetensors 流式加载、`q/k/v` 与 `gate/up` 自动融合；
- **Embedding 绑定**：`Qwen3-8B` 为 `tie_word_embeddings=false`，`load_model_weights` 已兼容 tied/untied 两种情况；
- **后续 TP 友好**：`num_kv_heads=8`，后续推进到 TP=2 / TP=4 / TP=8 时均可整除，无需处理 KV head 复制。

---

## 2. 单卡显存与容量测算（RTX 4090 / 24 GiB / BF16）

`Qwen3-8B` 关键参数：36 层，`hidden_size=4096`，`num_kv_heads=8`，`head_dim=128`，`vocab_size=151936`。

| 项目 | 计算公式 / 说明 | 占用估算 |
| :--- | :--- | :--- |
| **模型权重（BF16）** | ~8.19B × 2 B | **~15.3 GiB** |
| **加载后剩余显存 `free_bytes`** | ~23.6 GiB 可用 − 15.3 GiB | **~8.3 GiB** |
| **单 token KV Cache** | `2 × 36 × 8 × 128 × 2 B` | **144 KiB / token** |
| **单页 KV Cache（`page_size=16`）** | `16 × 144 KiB` | **2.25 MiB / page** |
| **Prefill logits 峰值** | `max_extend_tokens × 151936 × 2 B` | `8192` → **~2.3 GiB**<br>`2048` → **~0.6 GiB** |
| **CUDA Graph 静态 buffer** | `bs × 151936 × 4 B` (fp32) + 图显存池 | `max_bs=32` 约 **~0.3–0.8 GiB** |

### 关键风险：`memory_ratio=0.9` 极易 OOM

`Engine.num_pages_for()`（`python/minisgl/llm/llm.py`）使用**权重加载后**的 `free_bytes × memory_ratio` 分配 KV 池：
- 跑 `Qwen3-0.6B` 时剩余 ~22 GiB，留 10% 仍有 > 2.2 GiB headroom；
- 跑 `Qwen3-8B` 时剩余仅 ~8.3 GiB，按 `0.9` 分完 KV 池（~7.5 GiB）后只剩 **~0.8 GiB**，不足以容纳 `max_extend_tokens=8192` 的 prefill logits、MLP 激活、CUDA Graph 和 attention workspace。

### 推荐单卡起步参数

| 参数 | 推荐值 | 说明 |
| :--- | :--- | :--- |
| `--dtype` | `bfloat16` | 与 HF/ModelScope 默认权重一致 |
| `--memory-ratio` | `0.55`（起步 `0.5` 更稳） | KV 池 ~4.1–4.5 GiB ≈ **29k–32k tokens**，保留 ~3.5–4.0 GiB headroom |
| `--max-extend-length` | `2048`（或 `4096`） | 控制 prefill logits/激活峰值，超长 prompt 自动走 chunked prefill |
| `--page-size` | `16` | 兼容 `fi` / `fa` 和 Radix Cache |
| `--max-running-requests` | `32` | 控制并发与页表大小 |
| `--cuda-graph-max-bs` | `32`（排障时可先设 `0`） | 避免过度占用 capture 显存池 |

---

## 3. 代码与配置改动清单

保持对现有 `Qwen3-0.6B` 默认行为与单测的**零破坏**：

| 文件 | 改动内容 | 原因 |
| :--- | :--- | :--- |
| `python/minisgl/llm/llm.py` | 在测量 `free_bytes` 前显式调用 `torch.cuda.empty_cache()`（仅 CUDA） | 减少权重加载时 merge 临时张量带来的 allocator 碎片 |
| `python/minisgl/llm/llm.py` | 确认 `load_model_weights` 后不残留临时权重 `dict` 引用 | 权重已占 15.3 GiB，避免额外引用影响释放 |
| `console/prompts.py` | 在 `_MODEL_VOCAB_SIZES` 显式补充 `"Qwen/Qwen3-8B": 151936` | 方便控制台还原 prompt 时精确匹配 vocab size |
| `tools/benchkit/profiles.py` | **不改动**现有默认 `Qwen3-0.6B` 配置 | 保护 `tests/test_bench_profiles.py` 等回归单测；通过 CLI `--model` 覆盖或新增独立 profile |
| `scripts/`、`tools/` | 保持默认 `--model Qwen/Qwen3-0.6B` 不变 | 命令执行时显式传 `--model Qwen/Qwen3-8B` |

---

## 4. 分步实施与验证命令

### 步骤 0：准备模型与环境
- 确认单张 RTX 4090 空闲（可用显存 ≥ 23 GiB），磁盘剩余空间 ≥ 20 GB（`MINISGL_MODEL_DIR` 默认 `~/data`）；
- 下载 `Qwen/Qwen3-8B`（`model_source=modelscope`），检查 `config.json` 确认：
  - `architectures: ["Qwen3ForCausalLM"]`
  - `rope_scaling: null`
  - `tie_word_embeddings: false`
  - `torch_dtype: "bfloat16"`

### 步骤 1：生成 HF Golden 基线（Gate 1 前置）

```bash
python tools/reference_hf.py \
    --model Qwen/Qwen3-8B \
    --dtype bfloat16 \
    --device cuda:0 \
    --check-determinism
```

产物：
- `out/golden/Qwen__Qwen3-8B/golden.json`
- `out/golden/Qwen__Qwen3-8B/logits.npz`

### 步骤 2：离线引擎正确性对齐

1. **Naive 前向对齐**（确认权重加载、key 融合、QK Norm、RoPE、LMHead）：
   ```bash
   python scripts/generate_naive.py --model Qwen/Qwen3-8B --device cuda:0
   python tools/compare.py \
       --baseline out/golden/Qwen__Qwen3-8B/golden.json \
       --actual   out/naive/Qwen__Qwen3-8B/golden.json
   ```

2. **Paged + Continuous + Radix**（先关闭 CUDA Graph）：
   ```bash
   python scripts/generate_continuous.py --model Qwen/Qwen3-8B --device cuda:0 \
       --page-size 16 --memory-ratio 0.55 --max-extend-length 2048
   python tools/compare.py \
       --baseline out/golden/Qwen__Qwen3-8B/golden.json \
       --actual   out/continuous/Qwen__Qwen3-8B/golden.json
   ```

3. **黄金单测回归**：
   ```bash
   GOLDEN_MODEL=Qwen/Qwen3-8B pytest tests/test_reference.py -m gpu -q
   ```

**通过标准：**
- Greedy 输出逐 token 完全一致；
- bf16 logits `max_abs_diff < 1e-2`（如因 36 层累积误差略高，记录具体数值与分布并排查）。

### 步骤 3：服务化验证与 CUDA Graph 开启

1. 启动服务：
   ```bash
   python -m minisgl --model Qwen/Qwen3-8B --device cuda:0 \
       --attn fi --page-size 16 --cache-type radix \
       --memory-ratio 0.55 --max-extend-length 2048 \
       --max-running-requests 32 --cuda-graph-max-bs 32 \
       --port 1919
   ```

2. 服务端 vs 离线逐 prompt 对比：
   ```bash
   python scripts/compare_serving.py \
       --base-url http://127.0.0.1:1919 \
       --offline-model Qwen/Qwen3-8B --device cuda:0 \
       --max-tokens 16 --limit 20 --concurrency 20 \
       --append-log --log-stage 8
   ```

3. 检查 `/stats` 与启动日志：
   - 稳态 `gpu_memory_headroom_bytes` 建议 **≥ 1.5–2.0 GiB**；
   - 记录 `Capturing CUDA graphs` 前后的显存差值与 `kv_total_pages`。

### 步骤 4：性能基线压测与归档（Gate 2 & 4）

使用独立 `experiment_id` 采集单卡基线：

- **`interactive`**（c=1, input≈1024, output=256）：记录单请求 TTFT / TPOT / ITL；
- **`one_batch`**（batch 1/4/8/16, input=1024, output=32）：记录单步 prefill/decode 耗时；
- **`concurrency_sweep`**（建议先扫 `1, 2, 4, 8, 16, 32`）：避免直接打到 128 触发排队/OOM；
- **`prefix_cache`**（cold vs warm）：验证 Radix Cache 命中率与 TTFT 加速比；
- **可选 `long_context`**：受 24 GiB 单卡限制，先测 `4K / 8K / 16K`；`32K` 以上需调高 `memory_ratio` 并压低 `max_running_requests=1~2` 与 `max_extend_length=2048`。

---

## 5. 故障预案

| 现象 | 可能原因 | 处理方式 |
| :--- | :--- | :--- |
| 启动期 `Capturing CUDA graphs` OOM | `memory_ratio` 过高或 `cuda_graph_max_bs` 过大 | 降 `--memory-ratio` 到 `0.5`，或设 `--cuda-graph-max-bs 16` / `0` |
| 长 prompt prefill OOM | `max_extend_tokens` 过高导致 logits/MLP 峰值爆显存 | 降 `--max-extend-length` 到 `2048` 或 `1024` |
| `dtype mismatch` | checkpoint 张量非 `bfloat16` | 用 `--dtype` 对齐实际精度（禁止静默 cast） |
| `incomplete merge groups` | safetensors key 命名不一致 | 核对 `python/minisgl/models/weight.py` 中 `_MERGE_GROUPS` |
| `concurrency=32` 时 TTFT 飙升 | KV cache 不足导致请求堆积在 waiting 队列 | 查看 `/stats` 中 `num_waiting_reqs` 与 `kv_used_pages`，适度降低 `max_extend_length`、微调 `memory_ratio` 至 `0.6` |

---

## 6. 与后续多卡 TP 的衔接

1. **正确性对照**：TP=2 跑 `Qwen3-8B` 时直接复用 `out/golden/Qwen__Qwen3-8B/golden.json`；
2. **性能对照**：本方案采集的单卡 run 作为 **TP=1 基线**，后续计算 2×4090 TP=2 的通信开销与扩展效率；
3. **显存经验复用**：allocator 碎片清理与 `memory_ratio` 安全水位经验可直接推广到 `Qwen3-14B`（2×4090）和 `Qwen3-32B`（4×4090）。
