# Dense 模型通用接入流程

本文档基于仓库当前实现，整理将一个 HuggingFace / ModelScope **Dense 因果语言模型** 接入 `inference-from-zero`（`minisgl`）的标准流程。

适用范围：单卡 Dense 自回归模型（`Qwen3ForCausalLM`、`LlamaForCausalLM` 及后续新增的同构/近同构 Dense 架构）。  
不适用：MoE 模型（需额外实现路由与专家层）、量化权重（AWQ/GPTQ/FP8 等，当前仅支持未量化浮点权重）。

---

## 1. 当前引擎能力边界速查

接入前先对照目标模型的 `config.json` 与 safetensors 权重，确认是否落在当前能力边界内：

| 维度 | 当前实现 | 代码位置 |
| :--- | :--- | :--- |
| 已注册架构 | `LlamaForCausalLM`（`llama`）、`Qwen3ForCausalLM`（`qwen3`） | `python/minisgl/models/__init__.py` |
| 模型基类约束 | 继承 `BaseLLMModel`，`load_state_dict(..., strict=True)` 严格校验 key/shape/dtype | `python/minisgl/models/base.py` |
| 注意力 | GQA / MHA（要求 `num_qo_heads % num_kv_heads == 0`），可选 QK RMSNorm，可选 `attention_bias` | `python/minisgl/models/utils.py`、`python/minisgl/layers/attention.py` |
| RoPE | HF `rotate_half` 约定；**要求 `rotary_dim == head_dim`**，且仅支持 `rope_type == "default"`（不支持 `llama3`/`yarn` 等 scaling） | `python/minisgl/layers/rotary.py` |
| MLP 与激活 | `GatedMLP`（融合 `gate_up_proj` + `down_proj`），支持 `silu`、`gelu` | `python/minisgl/models/utils.py`、`python/minisgl/layers/activation.py` |
| 归一化 | `RMSNorm`（fp32 计算方差与 rsqrt，再转回输入 dtype） | `python/minisgl/layers/norm.py` |
| Embedding / LMHead | 支持 `tie_word_embeddings=True/False`；tied 时自动过滤 checkpoint 中重复的 `lm_head.*` | `python/minisgl/models/__init__.py`、`python/minisgl/models/weight.py` |
| 权重融合 | 自动合并 `q/k/v -> qkv_proj`、`gate/up -> gate_up_proj`，并跳过 `.rotary_emb.` / `.inv_freq` | `python/minisgl/models/weight.py` |
| 精度与加载 | 按 safetensors shard 流式读取到目标设备；dtype 不匹配直接报错，禁止静默 cast | `python/minisgl/models/__init__.py`、`python/minisgl/models/weight.py` |
| 并行与量化 | 当前仅单卡、无 TP（`Linear` 为普通 `F.linear`）、无量化 | `python/minisgl/layers/linear.py` |
| 模型源 | 默认 `modelscope`（缓存目录 `MINISGL_MODEL_DIR`，默认 `~/data`），可选 `huggingface` | `python/minisgl/models/weight.py` |

---

## 2. 总体接入流程

```mermaid
flowchart TD
    S0["Step 0: 兼容性评估与显存测算<br/>检查 config.json / safetensors / 单卡显存"]
    S1["Step 1: 模型代码与权重映射<br/>同构模型零改代码；新架构注册并对齐 key"]
    S2["Step 2: 工具链与元信息适配<br/>console vocab、bench profile/CLI、empty_cache"]
    S3["Step 3: 生成 HF Golden 基线<br/>tools/reference_hf.py"]
    S4["Step 4: 分层正确性对齐<br/>Naive → Paged/Continuous → Serving"]
    S5["Step 5: 显存调优与性能基线归档<br/>对齐 gpu-validation-workflow 四道门"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5
```

---

## 3. 分步操作指南

### Step 0：兼容性评估与显存测算

1. **下载或检查目标模型元数据**（优先确认 `config.json`）：
   - `architectures`：是否已在 `_ARCH_REGISTRY` 中；
   - `model_type`：是否已在 `_MODEL_TYPE_DEFAULTS` 中；
   - `rope_scaling`：若不为 `null`，检查 `rope_type` 是否为 `"default"`；
   - `head_dim` 与 `hidden_size // num_attention_heads`：确认 `rotary_dim == head_dim`；
   - `num_attention_heads` 与 `num_key_value_heads`：确认整除关系；
   - `hidden_act`：是否为 `silu` 或 `gelu`；
   - `tie_word_embeddings`：`true` / `false`；
   - `attention_bias`：`true` / `false`（注意当前 `RopeAttn.o_proj` 和 `GatedMLP` 均固定 `has_bias=False`）；
   - `torch_dtype`：与运行时 `--dtype`（默认 `bfloat16`）一致，避免 `dtype mismatch`。

2. **单卡显存估算**（BF16 下每参数 2 字节）：
   - **权重显存**：`params × 2 bytes`
   - **加载后剩余显存**：`VRAM_usable - weights_bytes`
   - **单 token KV Cache 字节数**（与 `Engine.num_pages_for` 一致）：
     ```text
     kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * dtype_itemsize
     ```
   - **单页 KV Cache 字节数**：`kv_bytes_per_token * page_size`
   - **Prefill logits 峰值（近似）**：`max_extend_tokens * vocab_size * dtype_itemsize`
   - **安全预算原则**：
     - 小模型（剩余显存远大于激活与 CUDA Graph）：默认 `--memory-ratio 0.9` 可行；
     - 大模型（权重占单卡显存 > 50%）：**必须下调 `--memory-ratio`（如 `0.5~0.65`）并限制 `--max-extend-length`（如 `2048`）**，确保 KV 池分配后仍为 prefill 激活、logits、CUDA Graph 和 attention workspace 留出足够 headroom（建议稳态 ≥ 1.5–2.0 GiB）。

3. **后续多卡 TP 前瞻检查**：
   - 检查 `num_kv_heads` 与 `num_qo_heads` 是否能被目标 TP 度数（2 / 4 / 8）整除；
   - `intermediate_size` 尽量能被目标 TP 度数整除。

### Step 1：模型代码与权重映射

- **情况 A：同构模型（如 Qwen3 系列 0.6B/4B/8B/14B/32B、Llama-3-8B）**
  - **无需改动模型代码**，直接进入 Step 2。

- **情况 B：需要新增 Dense 架构**
  1. 在 `python/minisgl/models/` 下新增 `<arch>.py`，复用 `Embedding`、`LMHead`、`RMSNorm`、`RopeAttn`、`GatedMLP`，实现 `forward(input_ids, positions, logits_to_keep)`，继承 `BaseLLMModel`；
  2. 在 `python/minisgl/models/__init__.py` 的 `_ARCH_REGISTRY` 与 `_MODEL_TYPE_DEFAULTS` 注册新架构；
  3. 若 checkpoint 的层命名、投影拆分或 norm 命名不同，在 `python/minisgl/models/weight.py` 中补充 `_rewrite_key` / `_merge_target` / `_skip`；
  4. 若需要新的模型超参，在 `python/minisgl/models/config.py` 的 `ModelConfig.from_hf` 中提取；
  5. 若涉及新的算子（如 `rope_scaling`、新激活函数、不同 norm、MLP bias），在 `python/minisgl/layers/` 中按最小侵入原则扩展，保持默认分支与现有模型行为一致。

### Step 2：工具链与元信息适配

- **`console/prompts.py`**：在 `_MODEL_VOCAB_SIZES` 中显式补充新模型的 `vocab_size`（方便控制台还原 prompt）；
- **`python/minisgl/llm/llm.py`**：对于权重占显存比例较大的模型，建议在计算 `free_bytes` 前确认 GPU allocator 碎片已清理（`torch.cuda.empty_cache()`）；
- **`tools/benchkit/profiles.py` 与默认参数**：不要直接修改现有 `Qwen3-0.6B` 默认值，以免影响现有回归测试（如 `tests/test_bench_profiles.py`、`tests/test_bench_runner.py`）；推荐通过 CLI `--model` 显式传入或新增独立 profile；
- **新增 CPU 单测**（若改动了模型/config/weight 代码）：覆盖架构注册、key 转换、merge group、shape/dtype 严格校验及非法配置拒绝。

### Step 3：生成 HF Golden 基线

在 GPU 主机上用 HuggingFace 作为参考实现生成固定 prompt 的 golden：

```bash
python tools/reference_hf.py \
    --model <MODEL_ID_OR_PATH> \
    --dtype bfloat16 \
    --device cuda:0 \
    --check-determinism
```

产物位于：
- `out/golden/<model-slug>/golden.json`（`<model-slug>` 为 `/` 替换为 `__`）
- `out/golden/<model-slug>/logits.npz`

> 可先用 `--limit 4` 快速冒烟，再全量生成用于 Gate 1 验收。

### Step 4：分层正确性对齐

遵循「由简到繁、先关优化再开优化」的顺序验证：

1. **Naive 路径对齐**（验证权重加载、key 融合、RoPE、Norm、LMHead）：
   ```bash
   python scripts/generate_naive.py --model <MODEL_ID> --device cuda:0
   python tools/compare.py \
       --baseline out/golden/<model-slug>/golden.json \
       --actual   out/naive/<model-slug>/golden.json
   ```

2. **Paged + Continuous + Radix**（先关闭 CUDA Graph，验证 KV Pool 与调度器）：
   ```bash
   python scripts/generate_continuous.py --model <MODEL_ID> --device cuda:0 \
       --page-size 16 --memory-ratio <RATIO> --max-extend-length <EXTEND_LEN>
   python tools/compare.py \
       --baseline out/golden/<model-slug>/golden.json \
       --actual   out/continuous/<model-slug>/golden.json
   ```

3. **黄金单测回归**：
   ```bash
   GOLDEN_MODEL=<MODEL_ID> pytest tests/test_reference.py -m gpu -q
   ```

4. **服务化 + 离线逐 prompt 对齐**：
   ```bash
   python -m minisgl --model <MODEL_ID> --device cuda:0 \
       --attn fi --page-size 16 --cache-type radix \
       --memory-ratio <RATIO> --max-extend-length <EXTEND_LEN> \
       --max-running-requests <MAX_BS> --cuda-graph-max-bs <CG_MAX_BS> \
       --port 1919

   python scripts/compare_serving.py \
       --base-url http://127.0.0.1:1919 \
       --offline-model <MODEL_ID> --device cuda:0 \
       --max-tokens 16 --limit 20 --concurrency 20 \
       --append-log --log-stage <STAGE>
   ```

**通过标准**（详见 `docs/gpu-validation-workflow.zh-CN.md`）：
- Greedy 输出逐 token 完全一致；
- bf16 logits `max_abs_diff < 1e-2`（fp32 调试 `< 1e-3`）。

### Step 5：显存调优与性能基线归档

对齐 `docs/gpu-validation-workflow.zh-CN.md` 的 Gate 2–4：

1. 使用独立 `experiment_id` 跑最小必跑集：
   - `interactive`（单请求 TTFT / TPOT / ITL）
   - `one_batch`（单步 prefill / decode 微基准）
   - `concurrency_sweep`（根据单卡 KV 容量选择并发档位）
   - `prefix_cache`（cold vs warm Radix Cache 命中与加速比）
   - `long_context`（按单卡 KV 容量裁剪最大输入长度）
2. 检查 `/stats` 中的 `gpu_memory_headroom_bytes`、`kv_used_pages`、`num_waiting_reqs`；
3. 使用 `--append-log --log-stage <STAGE>` 将实验记录写入 `experiments/log.md`；
4. 记录日期、commit、GPU 型号、模型/dtype、全部引擎参数，作为后续优化或并行（TP/DP/PP）的基线。

---

## 4. 常见问题排查

| 现象 | 常见原因 | 处理方法 |
| :--- | :--- | :--- |
| `unsupported architecture` | `architectures` / `model_type` 未注册 | 检查 `config.json` 并在 `models/__init__.py` 注册 |
| `stage 2 only supports default RoPE` | 模型启用了 `llama3` / `yarn` 等 RoPE scaling | 在 `layers/rotary.py` 实现对应 scaling 逻辑 |
| `partial rotary is not supported` | `rotary_dim != head_dim` | 扩展 `layers/rotary.py` 支持部分旋转 |
| `unsupported activation` | `hidden_act` 不在 `silu`/`gelu` | 在 `layers/activation.py` 和 `models/utils.py` 补充激活函数 |
| `dtype mismatch for ...` | checkpoint dtype 与 `--dtype` 不一致 | 显式传入匹配的 `--dtype`，禁止静默 cast |
| `incomplete merge groups` | checkpoint 权重命名与 `_MERGE_GROUPS` 不匹配 | 核对 safetensors key 并更新 `models/weight.py` |
| 启动或 CUDA Graph 捕获 OOM | `memory_ratio` 过高或 `cuda_graph_max_bs` 过大 | 下调 `--memory-ratio`、缩小 `--cuda-graph-max-bs` 或设 `0` |
| 长 prompt prefill OOM | `max_extend_tokens` 导致 logits/MLP 激活峰值过高 | 下调 `--max-extend-length`（走 chunked prefill） |
