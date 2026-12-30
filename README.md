# inference-from-zero

从零复现 [mini-sglang](https://github.com/sgl-project/mini-sglang) 推理引擎的学习工程。

规格来源是 [reproduction-roadmap.zh-CN.md](reproduction-roadmap.zh-CN.md)：13 个阶段（0–12），每个阶段都要求系统可运行、有验收标准、有性能数字、有回退开关。参考实现位于本机 `/Users/bj/Coding/github/mini-sglang`，只用于卡住后对照，不直接搬运。

## 当前进度

| 阶段 | 状态 | 产物 |
| --- | --- | --- |
| 0 环境与黄金基线 | 脚手架完成，待在 GPU 上生成基线 | `tools/` + `tests/` + `experiments/log.md` |
| 1 最小生成器 | 代码与 CPU 测试完成，待在 GPU 上验收 | `python/minisgl/` + `scripts/generate_naive.py` |
| 2 KV Cache / 批量前向 | 代码与 CPU 测试完成，待在 GPU 上验收 | `kvcache/` + `attention/` + `scheduler/` + `scripts/generate_paged.py` |
| 3 连续批处理 | 代码与 CPU 测试完成，待在 GPU 上验收 | `scheduler/` + `engine/engine.py` + `llm/` + `scripts/generate_continuous.py` |
| 4 分块预填充 | 代码与 CPU 测试完成，待在 GPU 上验收 | `scheduler/prefill.py` + `--max-prefill-length` + `--sched-policy` |
| 5 前缀缓存 | 代码与 CPU 测试完成，待在 GPU 上验收 | `kvcache/radix_cache.py` + `--cache-type radix` |
| 6 服务化 | 代码与 CPU 测试完成，待在 GPU 上验收 | `message/` + `tokenizer/` + `server/` + `scheduler/io.py` + `python -m minisgl` |
| 7 高性能注意力后端 | 代码与 CPU 测试完成，待在 GPU 上验收 | `attention/fi.py` + `attention/fa.py` + `HybridBackend` + `--attn` |
| 8 CUDA Graph | 代码与 CPU 测试完成，待在 GPU 上验收 | `engine/graph.py` + dummy 请求/页 + `--cuda-graph-max-bs` / `--cuda-graph-bs` |
| 9 重叠调度 | 代码与 CPU 测试完成，待在 GPU 上验收 | `scheduler/scheduler.py` 双 stream 流水线 + `--disable-overlap-scheduling` / `MINISGL_DISABLE_OVERLAP_SCHEDULING` |
| Bench 闭环 P1 | 数据协议 + 结构化落盘 + 异步客户端（CPU 测试完成） | `tools/benchkit/` + `scripts/bench_serving.py --record` |
| Bench 闭环 P2 | 服务端 `/stats` + `/metrics`、真实 usage、压测采样（CPU 测试完成） | `python/minisgl/metrics/` + `tools/benchkit/sampler.py` |
| Bench 闭环 P3 | 统一 runner / profile 矩阵 / 基线与回归 / 离线适配 / 稳态吞吐（CPU 测试完成） | `tools/benchkit/{profiles,server_ctl,runner,compare,offline}.py` |
| Bench 闭环 P4 | Web 控制台 MVP：Runs / Detail / Compare（CPU 测试完成） | `console/server.py` + `console/static/` |
| Bench schema v2 | 引擎维度 / 工作负载 spec、四场景 profile、新指标、分组筛选与组件差异（CPU 测试完成） | `tools/benchkit/spec.py` + `python/minisgl` 观测扩展 + `console/` |

## 环境要求

- Linux + NVIDIA GPU（`sgl_kernel` / `flashinfer` / `tvm-ffi` 都依赖 CUDA），macOS 只能写代码和跑 CPU 测试；
- Python 3.10–3.12，推荐 `uv`；
- 首个模型：`Qwen/Qwen3-0.6B`（bf16）。

在 GPU 主机上：

```bash
uv venv --python=3.12
source .venv/bin/activate
uv pip install -e ".[dev]" --torch-backend=cu128
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

`--torch-backend=cu128` 让 uv 从 PyTorch 的 cu128 索引安装 torch。服务器驱动是 CUDA 12.8，
直接装 PyPI 默认 wheel（新版 CUDA 编译）会报 “The NVIDIA driver on your system is too old”。
想固化到 shell 里、之后不再带 flag：

```bash
echo 'export UV_TORCH_BACKEND=cu128' >> ~/.bashrc && source ~/.bashrc
```

已装坏的环境可以就地重装：

```bash
uv pip install --reinstall torch --torch-backend=cu128
```

模型默认从 ModelScope 下载（`uv pip install -e ".[dev]"` 已包含 `modelscope`）；如需改用 HuggingFace，加 `--model-source huggingface`。两者都默认下载到 `~/data`，可用环境变量 `MINISGL_MODEL_DIR` 覆盖。

## 阶段 0：黄金基线

### 1. 生成基线

```bash
python tools/reference_hf.py --model Qwen/Qwen3-0.6B
```

默认写到 `out/golden/Qwen__Qwen3-0.6B/`：

- `golden.json`：20 条固定 prompt 的 raw `input_ids`、greedy `output_ids`、停止原因、模型/驱动版本；
- `logits.npz`：每条 prompt 最后一个位置的 logits（float32）。

验证可复现性（同一条命令跑两次必须逐 token 一致）：

```bash
python tools/reference_hf.py --model Qwen/Qwen3-0.6B --check-determinism
```

### 2. 与基线对比

```bash
python tools/compare.py \
    --baseline out/golden/Qwen__Qwen3-0.6B/golden.json \
    --actual   out/run/golden.json
```

- token 级：greedy 输出必须**逐 token 完全一致**；
- logits 级：bf16 默认容差 `1e-2`，fp32 调试时用 `--tolerance 1e-3`；
- 退出码 0 = PASS，1 = FAIL。

### 3. 基线性能数字

```bash
python tools/bench.py --model Qwen/Qwen3-0.6B --load short_32
python tools/bench.py --model Qwen/Qwen3-0.6B --load all
python tools/bench.py --list
# 任意阶段（0–12）收尾时，把本轮结果追加到 experiments/log.md 对应阶段小节
python tools/bench.py --model Qwen/Qwen3-0.6B --load all --append-log --log-stage 0
python tools/bench.py --model Qwen/Qwen3-0.6B --load all --append-log --log-stage 2
```

阶段 0 的 bench 是**串行 batch=1 基线**，输出 TTFT / ITL p50·p95·p99 / output tok/s / 峰值显存，结果写入 `out/bench/<load>_hf.json`。后续阶段实现引擎后，同一组负载直接对比。

固定负载定义在 `tools/workloads.py`：短 prompt、512×8 并发、8k/32k 长上下文、4k 共享前缀、32 请求突发、混合长度。

### 4. 记录

每次实验把日期、commit、配置、数字写入 [experiments/log.md](experiments/log.md)。性能数字必须绑定固定的模型、dtype、负载和 GPU。

`--append-log --log-stage N`（N 为 0–12 中任一阶段编号）会自动收集日期、`git` commit（工作区脏时标注 `dirty`）、GPU 型号/驱动、torch / transformers 版本与该轮所有负载的指标，插入日志中 `## 阶段 N` 小节的末尾；该小节不存在时在文末新建。`--log-note` 可填写「结论 / 下一步」，不填则留 `待填`。

## 阶段 1：最小生成器

纯 PyTorch 实现模型前向，**没有 KV Cache**：prefill 后每生成一个 token 都重算整段序列，因此 decode 会随长度明显变慢（阶段 2 的动机）。

```bash
# CPU 单测：层/权重映射/前向对齐 HF，以及生成语义
pytest tests/test_model.py tests/test_naive_generate.py -q

# GPU：生成阶段 1 输出并与黄金基线逐 token / logits 对比
python scripts/generate_naive.py --model Qwen/Qwen3-0.6B --model-source modelscope
python tools/compare.py --baseline out/golden/Qwen__Qwen3-0.6B/golden.json \
                        --actual   out/naive/Qwen__Qwen3-0.6B/golden.json

# GPU：端到端验收
pytest tests/test_naive_generation.py -m "gpu and slow"

# 序列长度增长时单步 decode 的耗时（并写入 log.md 阶段 1 表格）
python scripts/generate_naive.py --model Qwen/Qwen3-0.6B \
    --bench-lengths 128,256,512,1024,2048 --append-log --log-stage 1
```

`scripts/generate_naive.py` 输出的 `golden.json` 与 `logits.npz` 和阶段 0 基线格式一致，可直接用 `tools/compare.py` 回归。

`--append-log` 同样适用于生成模式（不传 `--bench-lengths`），此时记录 20 条 prompt 的 prefill/decode 均值和峰值显存；`--log-stage` 默认 1，`--log-note` 填写「结论 / 下一步」。

## 阶段 2：KV Cache、批量前向与 Paged Attention

阶段 2 先把 `layers/` / `models/` 从 `BaseOP` 迁移到 `torch.nn.Module`，再实现：

- `core.Req` / `Batch` / `Context` 状态机与全局 batch 上下文；
- `kvcache/`：`(2, layers, pages + 1, page_size, kv_heads, head_dim)` 的 KV 池与占位前缀缓存；
- `scheduler/`：请求槽位、页分配器（page_size 1/4/16）、batch 组装与静态调度循环；
- `attention/`：可插拔 backend 接口与参考实现（gather KV + SDPA，支持 extend prefill 的 causal 偏移）。

生成脚本与阶段 0/1 输出格式一致，可直接对比：

```bash
# CPU：迁移回归、页分配、attention 语义、批量生成一致性
pytest tests/test_module_migration.py tests/test_kvcache_alloc.py \
       tests/test_paged_engine.py tests/test_torch_attn.py -q

# GPU：paged 批量生成 + 黄金基线对比
python scripts/generate_paged.py --model Qwen/Qwen3-0.6B --model-source modelscope \
    --page-size 16 --warmup 1
python tools/compare.py --baseline out/golden/Qwen__Qwen3-0.6B/golden.json \
                        --actual   out/paged/Qwen__Qwen3-0.6B/golden.json
pytest tests/test_paged_generation.py -m "gpu and slow"

# 不同 batch size / 序列长度的 decode 延迟与显存，写入 log.md 阶段 2
python scripts/generate_paged.py --model Qwen/Qwen3-0.6B \
    --bench-batch-sizes 1,2,4,8 --warmup 1 --append-log --log-stage 2
python scripts/generate_paged.py --model Qwen/Qwen3-0.6B \
    --bench-seq-lens 128,256,512,1024 --warmup 1 --append-log --log-stage 2
```

`--page-size` 切换 1/4/16 时输出必须逐 token 一致；`--num-pages 0`（默认）会按负载与空闲显存自动估算页数。

`--warmup N`（默认 1）会在每个配置计时前用同形状请求预热 N 次，避免首个 batch 的 CUDA kernel 懒加载 / allocator 初始化开销（约 90–120 ms）进入 prefill 数字；`--warmup 0` 可复现未预热结果。

## 阶段 3：连续批处理与每请求采样

阶段 3 在阶段 2 的 paged KV 之上加入真正的连续批处理：

- `Scheduler` 每个 iteration 重新决定本轮跑哪些请求：prefill 有 pending 就优先组 prefill batch，否则跑所有 running 请求的 decode batch；
- `PrefillManager` 做 FCFS 准入，同时预留输入与未来输出，扣除 in-flight decode 的 `inflight_tokens`；
- `DecodeManager` 维护 running 集合，decode batch 按 `uid` 排序；
- `Engine` 负责模型、KV 池、页表与 `forward_batch`；`Sampler` 支持每请求 temperature / top_k / top_p，全 greedy 时走 argmax 快路径；
- `LLM` 提供离线 `generate()`，支持请求动态加入、中止与 1000 请求压测。

```bash
# CPU：采样器 + 连续批处理（50 混合请求、动态加入、中止、容量准入）
pytest tests/test_sampler.py tests/test_continuous_scheduler.py -q

# GPU：连续批处理生成 + 黄金基线对比
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B \
    --model-source modelscope --page-size 16 --warmup 1
python tools/compare.py --baseline out/golden/Qwen__Qwen3-0.6B/golden.json \
                        --actual   out/continuous/Qwen__Qwen3-0.6B/golden.json
pytest tests/test_continuous_generation.py -m "gpu and slow"

# 50 并发混合长度 + 串行基线，写入 log.md 阶段 3
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B \
    --page-size 16 --max-running-req 50 --bench-num-requests 200 \
    --bench-input-len 256 --bench-output-len 32 --bench-mixed \
    --bench-serial --warmup 1 --append-log --log-stage 3
```

`--bench-serial` 会额外逐条运行同一组请求，日志中自动给出相对串行加速比；`--bench-num-requests 1000` 用于连续压测与完整性检查。

## 阶段 4：分块预填充与调度策略

阶段 4 把长 prompt 拆成多个 chunk 分轮计算：

- `PrefillAdder` 按 `chunk = min(token_budget, remain_len)` 切块；没算完的请求生成 `ChunkedReq`，下一轮复用同一个 `table_idx` / `cached_len` / cache handle 继续；
- `--max-prefill-length`（别名 `--max-extend-tokens`）控制每次 iteration 的 prefill token 预算；
- `--sched-policy prefill_first|decode_first|interleave`：`interleave` 在 prefill 与 decode 同时可运行时交替调度，让 decode 插在两个 chunk 之间；
- chunked 请求不采样、不写回 token_pool、不进 DecodeManager，也不提前插入前缀缓存；中止时正常释放已分配的页与槽位。

```bash
# CPU：分块语义（预算 / 页边界 / 中止 / 交错 / 活锁）
pytest tests/test_chunked_prefill.py -q

# GPU：分块预填充生成 + 黄金基线对比
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B \
    --model-source modelscope --page-size 16 --max-prefill-length 2048 --warmup 1
python tools/compare.py --baseline out/golden/Qwen__Qwen3-0.6B/golden.json \
                        --actual   out/continuous/Qwen__Qwen3-0.6B/golden.json

# chunk size 消融，写入 log.md 阶段 4
for chunk in 512 2048 8192; do
  python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B \
      --page-size 16 --max-running-req 50 --max-prefill-length $chunk \
      --sched-policy interleave --bench-num-requests 16 \
      --bench-input-len 4096 --bench-output-len 32 --bench-mixed \
      --warmup 1 --append-log --log-stage 4
done
```

`--bench-long-input-len 32768 --bench-num-requests 9 --bench-input-len 64` 用来构造「1 条 32k prompt + 8 条短请求并发」，验证分块后不 OOM 且 decode 能插入 chunk 之间。

## 阶段 5：前缀缓存（Naive → Radix）

阶段 5 不改变 KV 池与页表抽象，只替换前缀缓存实现：

- `kvcache/radix_cache.py`：按页对齐的 radix 树，节点保存 token key 与物理 KV 槽位；匹配时按页比较、必要时分裂节点，插入长度向下对齐到 `page_size`；
- `lock/unlock` 维护 `ref_count`：被请求占用的节点计入 `protected`，无引用叶子按时间戳 LRU 淘汰，`evict` 以整节点归还页起点；
- `CacheManager.cache_req` 在 prefill 结束 / 请求结束时插入前缀，释放被其他请求抢先缓存的重复页与请求尾部；
- `--cache-type naive|radix` 一键对照：naive 永远不命中、不淘汰，radix 才做跨请求复用。

```bash
# CPU：radix 树单测（匹配 / 分裂 / 锁 / 淘汰）+ cache on/off 一致性
pytest tests/test_radix_cache.py -q

# GPU：page_size 1/4/8 下 radix 与阶段 0 黄金基线逐 token 一致
for ps in 1 4 8; do
  python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B \
      --page-size $ps --cache-type radix --warmup 1 \
      --output out/radix_ps$ps/Qwen__Qwen3-0.6B
  python tools/compare.py --baseline out/golden/Qwen__Qwen3-0.6B/golden.json \
                          --actual out/radix_ps$ps/Qwen__Qwen3-0.6B/golden.json
done

# GPU：4k 共享前缀 cache on/off 的 TTFT 对比，写入 log.md 阶段 5
for cache in naive radix; do
  python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B \
      --page-size 16 --max-prefill-length 2048 --cache-type $cache \
      --bench-num-requests 8 --bench-shared-prefix 4096 --bench-input-len 64 \
      --bench-output-len 16 --warmup 1 --append-log --log-stage 5 \
      --log-note "阶段 5 4k 共享前缀 cache=$cache"
done
```

`--bench-shared-prefix N` 让所有 bench 请求共享 N 个 token 的前缀；配合 `--max-prefill-length` 小于前缀长度，可确保请求逐个准入，从而观察到第二个及后续请求的 TTFT 下降。

## 阶段 6：服务化（消息、ZMQ、Tokenizer/Detokenizer、API Server）

阶段 6 把单进程引擎拆成 API / Tokenizer / Scheduler 三个进程，进程间用 ZMQ（`ipc://`）传控制消息，msgpack 序列化：

- `message/`：`TokenizeMsg` / `UserMsg` / `DetokenizeMsg` / `AbortMsg` / `ExitMsg` 等 dataclass，tensor 只允许一维 CPU 张量；
- `utils/mp.py`：PUSH/PULL 与 PUB/SUB 封装（含 asyncio 版本），地址由 PID 派生，避免多实例冲突；
- `tokenizer/`：raw prompt / chat template 编码，增量 detokenize 处理不完整 UTF-8 与半个单词；
- `scheduler/io.py`：调度器常驻循环，空闲时阻塞收消息，每个 token 通过 `result_sink` 回送 detokenizer；
- `server/`：`python -m minisgl` 启动全部子进程，FastAPI 提供 `/v1/chat/completions`、`/generate`、`/v1/models`，支持 SSE 流式、中止与 `--shell`。

```bash
# CPU：消息序列化 / 增量 detokenize / ZMQ / frontend · tokenizer worker 联调
pytest tests/test_message.py tests/test_tokenize.py tests/test_detokenize.py \
       tests/test_zmq_ipc.py tests/test_frontend.py tests/test_tokenizer_worker.py \
       tests/test_scheduler_result_hook.py tests/test_server_args.py \
       tests/test_bench_serving.py -q

# GPU：启动服务（另开终端）
python -m minisgl --model Qwen/Qwen3-0.6B --device cuda:1 \
    --page-size 16 --cache-type radix --max-running-requests 50 --port 1919

# 流式 / 非流式
curl -s -N http://127.0.0.1:1919/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":32,"stream":true}'
curl -s http://127.0.0.1:1919/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":32}'

# 20 并发压测；与离线 LLM.generate 逐 prompt 对比；写入 log.md 阶段 6
python scripts/bench_serving.py --base-url http://127.0.0.1:1919 \
    --num-requests 20 --concurrency 20 --input-len 256 --output-len 32 \
    --append-log --log-stage 6
python scripts/compare_serving.py --base-url http://127.0.0.1:1919 \
    --offline-model Qwen/Qwen3-0.6B --device cuda:1 --max-tokens 16 \
    --limit 20 --concurrency 20 --append-log --log-stage 6
```

`--num-tokenizer N` 启动 N 个独立 tokenizer 进程（默认 0 表示与 detokenizer 共用进程）；`--shell` 进入带历史与 `/reset` 的交互模式。Ctrl+C 会通过 `ExitMsg` 让所有子进程优雅退出。

## 阶段 7：高性能注意力后端（FlashInfer）

阶段 7 把 attention 抽象成可插拔后端，并接入 FlashInfer：

- `attention/base.py`：`BaseAttnBackend` / `BaseAttnMetadata` / `HybridBackend`（按 prefill / decode 分派）；
- `attention/__init__.py`：`torch` / `fi` 注册表；`--attn auto` 在 CUDA + flashinfer 可用且 `page_size ∈ {1,16,32,64,128}` 时选 `fi`，否则回退 `torch`；
- `attention/fi.py`：FlashInfer 的 paged prefill / decode `plan + run`，按页大小把 token 级页表换算成页号 / 页数 indptr / `last_page_len`；
- `attention/utils.py`：`BaseCaptureData`，为阶段 8 CUDA Graph 预留静态 buffer；
- `env.py`：`MINISGL_FLASHINFER_USE_TENSOR_CORES` 覆盖 tensor core 策略（默认 GQA≥4 时启用）。

FlashInfer 支持 `page_size = 1/16/32/64/128`，其它页大小会显式报错。FlashAttention（`fa.py`，基于 `sgl_kernel.flash_attn`，`--attn fa`）已接入，可单独使用或与 FI 混合；TensorRT-LLM 后端尚未接入。

```bash
# CPU：注册表 / auto 回退 / HybridBackend 分派 / capture buffer
pytest tests/test_attention_registry.py -q

# GPU：安装 flashinfer，并与 torch 参考后端在多种 page_size 下对齐
uv pip install -e ".[flashinfer]" --torch-backend=cu128
pytest tests/test_flashinfer_backend.py -m gpu -q

# GPU：生成与压测（--attn torch|fi|fa|auto|prefill,decode）
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B --page-size 128 \
    --attn fi --bench-num-requests 32 --bench-input-len 512 \
    --bench-output-len 32 --append-log --log-stage 7
python -m minisgl --model Qwen/Qwen3-0.6B --device cuda:1 --page-size 128 \
    --attn auto --cache-type radix --max-running-requests 50 --port 1919
```

## 阶段 8：CUDA Graph

阶段 8 为 decode 捕获静态计算图，通过 replay 消除逐 kernel 的 CPU launch 开销：

- `engine/graph.py`：`GraphRunner` / `GraphCaptureBuffer`，按 `[1, 2, 4] + range(8, max_bs+1, 8)` 分桶（或 `--cuda-graph-bs` 显式指定），capture 时 warmup、共享 memory pool，replay 前把真实 batch 拷入静态 buffer；
- `engine/engine.py`：dummy 请求（`table_idx=max_running_req`，page_table 最后一行指向 dummy page）、初始化 `GraphRunner`、`forward_batch` 走 graph replay、`cuda_graph_info()` 供观测；
- `attention/{fi,fa}.py`：实现 `init_capture_graph` / `prepare_for_capture` / `prepare_for_replay` 与 `supports_cuda_graph`；`torch` 参考后端不捕获，开启 graph 时明确报错；
- `scheduler/scheduler.py` / `scheduler/batch.py`：decode 组 batch 先 `pad_batch` 填充 dummy 请求，再只为真实请求分配页；metadata / 输出处理仍只针对真实请求；
- `server/args.py` / `scripts/generate_continuous.py` / `tools/benchkit`：`--cuda-graph-max-bs`（默认 `0` 关闭，保持阶段 7 行为）与 `--cuda-graph-bs`（逗号分隔，优先于 max-bs）；`/stats`、`/api/engine` 与 schema v2 `engine.cuda_graph` 记录实际捕获桶。

```bash
# CPU：分桶 / 静态缓冲 / pad / replay / 调度接线 / 参数与 bench 接线
pytest tests/test_cuda_graph.py -q

# GPU：CUDA Graph on/off 在 bs 1..8 逐 token 一致（fi / fa）
CUDA_VISIBLE_DEVICES=1 pytest tests/test_cuda_graph_gpu.py -m gpu -q

# GPU：生成 / 压测（需要 --attn fi 或 fa；KV 池显式限页）
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B --device cuda:1 \
    --page-size 16 --num-pages 512 --attn fi --cuda-graph-max-bs 32 \
    --bench-num-requests 32 --bench-input-len 512 --bench-output-len 32 \
    --append-log --log-stage 8
python -m minisgl --model Qwen/Qwen3-0.6B --device cuda:1 --page-size 16 \
    --num-pages 512 --attn fi --cuda-graph-max-bs 32 --cache-type radix \
    --max-running-requests 50 --port 1919
curl -s http://127.0.0.1:1919/api/engine   # 查看 engine.cuda_graph
```

完整 GPU 验证 / A/B / 剖析命令与架构图见 [reproduction-roadmap.zh-CN.md](reproduction-roadmap.zh-CN.md) 阶段 8。

## 阶段 9：重叠调度（Overlap Scheduling）

阶段 9 用 scheduler stream 与 engine stream 重叠"下一轮 CPU 调度/元数据准备"和"上一轮 GPU 执行"，默认开启：

- `scheduler/scheduler.py`：`ForwardInput` / `ForwardData`、`_prepare_batch`（pad → 分配页 → positions/input/write tuple → 冻结 `continues` 快照 → metadata）、`_forward`（`engine_stream.wait_stream(scheduler_stream)`、engine stream 上 gather `input_ids`、forward、写回 `token_pool`、重记 copy_done event）、`_process_last_data`（`lazy_free_region`、EOS/abort 在途请求的 deferred free）、`overlap_loop` / `normal_loop`；
- `engine/engine.py`：新增 `Engine.stream`，forward / 采样 / CUDA Graph capture+replay 都在该 stream 上；
- `scheduler/io.py`：`serve_forever` 为重叠调度注入带超时的 `receive_messages`，空闲时阻塞收消息并定期广播 stats；
- 开关：`--disable-overlap-scheduling`、`MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 或 `LLM(disable_overlap_scheduling=True)`，关闭后退回单 stream 同步路径（与阶段 8 一致）；`/stats`、`/api/engine` 与 schema v2 的 `engine.scheduler.overlap_scheduling` 记录实际生效值。

```bash
# CPU：流水线冻结 / on-off 一致 / EOS / abort 回收 / lazy free / 开关与 bench 接线
pytest tests/test_overlap_scheduler.py -q

# GPU：overlap on/off 逐 token 一致（torch / fi / fa，含 CUDA Graph）
CUDA_VISIBLE_DEVICES=7 pytest tests/test_overlap_scheduler_gpu.py -m gpu -q

# GPU：生成 / 压测（默认开启重叠；--disable-overlap-scheduling 关闭）
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B --device cuda:7 \
    --page-size 16 --num-pages 512 --attn fi --cuda-graph-max-bs 32 \
    --disable-overlap-scheduling --output out/stage9_off/Qwen__Qwen3-0.6B \
    --append-log --log-stage 9 --log-note "阶段 9 overlap off 基线"
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B --device cuda:7 \
    --page-size 16 --num-pages 512 --attn fi --cuda-graph-max-bs 32 \
    --output out/stage9_on/Qwen__Qwen3-0.6B \
    --append-log --log-stage 9 --log-note "阶段 9 overlap on"
```

完整 GPU 验证 / A/B / 剖析命令与架构图见 [reproduction-roadmap.zh-CN.md](reproduction-roadmap.zh-CN.md) 阶段 9。

## Bench 闭环（P1–P4）

方案文档：[docs/bench-console-plan.zh-CN.md](docs/bench-console-plan.zh-CN.md)。P1 提供压测结果的数据协议、异步流式客户端与结构化落盘：

- `tools/benchkit/schema.py`：`RunRecord` / `RequestRecord` / `MetricSummary`（`schema_version=1`）；
- `tools/benchkit/datasets.py`：合成 prompt 与请求体；
- `tools/benchkit/client.py`：aiohttp 异步流式客户端，采集 TTFT / ITL / TPOT / E2EL、支持并发限制与 warmup；
- `tools/benchkit/aggregate.py`：百分位、吞吐、TPOT、goodput（`--slo ttft=500,tpot=50,e2el=3000`）；
- `tools/benchkit/store.py`：SQLite 索引 `out/bench/runs.sqlite3` + `out/bench/runs/<run_id>/*.json(l)`；
- `scripts/bench_serving.py`：`--record` 落盘，保留 `--append-log` 写 `experiments/log.md`。

P2 服务端观测面：

- `python/minisgl/metrics/stats.py`：`SchedulerStats` 计数器/快照与 `render_prometheus`；
- Scheduler 埋点：请求计数、prefill/decode 步耗时与 token 数、KV 页/前缀命中率、`stats_snapshot()`；
- `ServerArgs`：`zmq_stats_addr`、`--stats-interval`（默认 `0.2s`，`<=0` 关闭）；调度器 PUB 广播，API 进程 `FrontendManager` SUB 订阅；
- API：`GET /stats`（JSON）、`GET /metrics`（Prometheus 文本），`/v1/chat/completions` 返回真实 usage（流式支持 `stream_options.include_usage`）；
- `tools/benchkit/sampler.py`：`--sample-interval` 期间定时拉取 `/stats` 与 GPU 资源（pynvml / nvidia-smi 回退），写入 `server_stats.jsonl` 并计算 `peak_memory_gb`。

P3 统一闭环：

- `tools/benchkit/profiles.py`：内置 `smoke` / `matrix` / `offline` 与 JSON profile，bench list 字段展开负载矩阵；
- `tools/benchkit/server_ctl.py`：`python -m minisgl` 子进程启停、日志落盘、`GET /v1` 健康检查；
- `tools/benchkit/runner.py`：一条命令完成「启停/连接服务 → 预热+压测 → 采样落库 → 基线对比 → 退出码 / `--append-log`」；
- `tools/benchkit/offline.py`：离线引擎基准适配（直接驱动 `LLM.scheduler`，精确 raw token 长度，同一 `RunRecord` schema）；
- `tools/benchkit/compare.py`：延迟/吞吐/失败回归阈值、兼容性校验、`latest` 基线匹配与独立对比 CLI；
- `tools/benchkit/aggregate.py`：steady-state 解码吞吐与 goodput 写入 summary 与 SQLite（旧库自动补列）。

P4 Web 控制台：

- `console/server.py`：只读 FastAPI 后端（`/api/health`、`/api/runs`、`/api/runs/{run_id}`、`/api/runs/{run_id}/requests/{index}/prompt`、`/api/compare`）与静态前端服务，默认绑定 `127.0.0.1:8000`；
- `console/static/`：原生 JS + SVG 单页（Runs 列表过滤与分页 / Run 详情 KPI 与图表 / Compare 对比视图，Compare 同样支持模型/Label/Mode/来源/类型/Tag/Commit 筛选，仅展示可比较的 candidate，并展示两份数据的模型/Label/Mode/来源/类型差异与统计口径差异），零外部依赖、浅色与深色主题；
  - Runs 支持服务端分页（`page` + `per_page`，响应头 `X-Total-Count`）与删除按钮（仅 `bench_store` 记录，`DELETE /api/runs/{run_id}` 同时清理产物目录、experiment manifest 与 case aggregate；legacy JSON 只读返回 403）；
  - Run 详情展示正确性输出明细（`correctness_outputs`）与 profiler trace 下载（`/api/runs/{run_id}/profile_trace`）；实验聚合对比支持“单 Run / 实验聚合”切换与可点击 repeat run 链接；one_batch 指标有专用 KPI/图表；
  - 请求明细支持悬停查看 prompt 预览、点击行打开完整请求详情（完整 prompt / token ids、指标与 ITL 逐步耗时）；方案 A 只读还原不落库：bench_store 按 `config.bench` 确定性重建（`exact_input` 悬停/点击时懒加载 tokenizer），legacy 产物优先读 `cases[index].prompt`，offline 返回 token ids，无法还原时展示原因；
  - 优化模块元数据：runner 支持 `--optimization-module` / `--optimization-variant` / `--optimization-pair-id`（别名 `--ablation-id`）/ `--optimization-switch KEY=VALUE`，写入 `RunRecord.optimization` 与 SQLite 列；控制台 Runs/Compare 新增“优化模块 / 优化变体 / 配对组”筛选，Runs 页提供“优化 on/off 配对”面板（`/api/optimization_pairs`），按 module/pair_id/case 自动分组并一键对比 off vs on；旧 run 无显式元数据时会从 `label`（如 `overlap-off`/`graph-on`）、`experiment_id`（如 `exp-stage9-cs-off`）及引擎维度只读推断并标记“旧数据推断”，无需迁移旧 SQLite；
- Legacy JSON 只读适配：`tools/benchkit/adapters.py` + `console/catalog.py` 自动识别 `out/bench/*_hf.json` 与 `out/*/model/golden.json`（golden 仅正确性、paged decode_only、continuous 全 timing 推导标注），支持来源/类型过滤、Cases 明细与 token 级正确性对比；`logits.npz` 仅显示文件大小不加载。
- Schema v2（`tools/benchkit/spec.py`）：RunRecord 记录工作量形态（scenario/并发/长度/共享前缀/cache_state）、注意力后端、KV Cache 管理与容量、显存预算/headroom、调度器模式/策略、并行方式、模型/KV 量化、CUDA Graph、实验 `experiment_id/case_id/sweep_axis`；内置 `interactive / long_context / concurrency_sweep / prefix_cache` profile；服务端新增 `/api/engine`、`/stats` 扩展、`--sched-policy`、请求级 `cached_prompt_tokens`；指标新增 p95、prompt/prefill 吞吐、KV 峰值利用率、显存 headroom、冷/热前缀 TTFT。控制台 Runs/Compare 按引擎组件分组筛选与差异展示，并在工作负载/模型不一致时给出公平性提示。详见 [docs/bench-engine-dimensions-plan.zh-CN.md](docs/bench-engine-dimensions-plan.zh-CN.md)。
- GPU 验证工具补齐（详见 [docs/gpu-validation-workflow.zh-CN.md](docs/gpu-validation-workflow.zh-CN.md)）：
  - 重复聚合 `tools/benchkit/repeats.py`：`--repeats N` 共享 `case_id`、写 `aggregates/<experiment_id>/<case_id>.json`（median/mean/min/max/std/cv），Compare 使用中位数并提示方差；
  - 实验级对比 `tools/benchkit/experiments.py`：manifest `experiments/<exp>.json`、`--baseline-experiment <id|latest[:profile]>` 按 `case_id` 自动配对、`compare --list-experiments`，控制台 Compare 支持实验聚合模式（`/api/experiments`、`/api/compare_experiments`）；
  - 正确性门禁 `tools/benchkit/correctness.py`：runner `--correctness-check {golden,serving-offline,outputs}` 写入 `RunRecord.correctness` 与 `correctness_outputs.jsonl`，失败默认跳过性能并退出 1，Compare 自动做输出级比对；
  - 单 batch 微基准 `tools/benchkit/one_batch.py`（及 `--profile one_batch`）与 profiler 钩子：`/start_profile`、`/stop_profile`、runner/one_batch `--profile-trace-dir` 导出 chrome trace。

```bash
uv pip install -e ".[dev]" --torch-backend=cu128   # 已包含 aiohttp

# 压测 + 采样落盘 + 写 log.md 阶段 6
python scripts/bench_serving.py --base-url http://127.0.0.1:1919 \
    --num-requests 20 --concurrency 20 --input-len 256 --output-len 32 \
    --slo ttft=500,tpot=50,e2el=3000 --record --sample-interval 0.2 \
    --append-log --log-stage 6

# 查看服务端实时观测面
curl -s http://127.0.0.1:1919/stats
curl -s http://127.0.0.1:1919/metrics

# P3：一条命令拉起服务 + 压测 + 落库 + 基线对比 + 写 log.md
python -m tools.benchkit.runner --profile smoke --bench-dir out/bench \
    --baseline latest --append-log --log-stage 6 --log-note "P3 smoke"
python -m tools.benchkit.runner --profile matrix --bench-dir out/bench
python -m tools.benchkit.runner --profile offline --mode offline
python -m tools.benchkit.runner --profile interactive --append-log --log-stage 6
python -m tools.benchkit.runner --profile long_context --append-log --log-stage 6
python -m tools.benchkit.runner --profile concurrency_sweep --append-log --log-stage 6
python -m tools.benchkit.runner --profile prefix_cache --append-log --log-stage 6
python -m tools.benchkit.compare --bench-dir out/bench --baseline latest --candidate <run_id>

# 重复聚合 / 实验级 baseline / 正确性门禁 / 单 batch 微基准 / profiler
python -m tools.benchkit.runner --profile interactive --experiment-id exp-base \
    --repeats 3 --optimization-module overlap_scheduling --optimization-variant off \
    --optimization-pair-id overlap-pair --optimization-switch disable_overlap_scheduling=true \
    --append-log --log-stage 6
python -m tools.benchkit.runner --profile interactive --experiment-id exp-cand \
    --baseline-experiment exp-base --repeats 3 --optimization-module overlap_scheduling \
    --optimization-variant on --optimization-pair-id overlap-pair \
    --optimization-switch disable_overlap_scheduling=false \
    --append-log --log-stage 6
python -m tools.benchkit.runner --profile offline --correctness-check golden \
    --correctness-golden-path out/golden/Qwen__Qwen3-0.6B/golden.json \
    --append-log --log-stage 6
python -m tools.benchkit.runner --profile interactive --correctness-check serving-offline \
    --base-url http://127.0.0.1:1919 --append-log --log-stage 6
python -m tools.benchkit.runner --profile interactive --profile-trace-dir out/profiles \
    --append-log --log-stage 6
python -m tools.benchkit.one_batch --model Qwen/Qwen3-0.6B --device cuda:1 \
    --attn fi --batch-sizes 1,4,16,32 --input-len 1024 --output-len 32 \
    --repeat 3 --profile-trace-dir out/profiles --append-log --log-stage 6
python -m tools.benchkit.compare --bench-dir out/bench \
    --baseline-experiment exp-base --candidate-experiment exp-cand --append-log --log-stage 6

# CPU 单测（假 SSE 服务端 / 假后端 / 小模型）
pytest tests/test_bench_schema.py tests/test_bench_aggregate.py \
       tests/test_bench_store.py tests/test_bench_client.py \
       tests/test_bench_serving.py tests/test_bench_sampler.py \
       tests/test_metrics_stats.py tests/test_scheduler_stats.py \
       tests/test_server_stats.py tests/test_bench_profiles.py \
       tests/test_bench_datasets.py tests/test_bench_server_ctl.py \
       tests/test_bench_compare.py tests/test_bench_offline.py \
       tests/test_bench_runner.py tests/test_bench_spec.py \
       tests/test_bench_repeats.py tests/test_bench_experiments.py \
       tests/test_bench_correctness.py tests/test_bench_one_batch.py \
       tests/test_scheduler_profiler.py tests/test_console_experiments.py \
       tests/test_bench_optimization.py tests/test_console_optimization.py \
       tests/test_console_pagination_delete.py \
       tests/test_console_api.py tests/test_console_adapters.py \
       tests/test_console_prompts.py -q
```

## 采样语义（后续所有阶段复用）

- 每条请求最多生成 `max_tokens` 个 token；
- 生成的 token 等于 `eos_token_id` 时**不输出该 token**并停止（`stop_reason="eos"`）；
- `ignore_eos=True` 时忽略 EOS，生成满 `max_tokens`（benchmark 使用此模式保证长度固定）；
- prompt 统一使用 raw token ids，`add_special_tokens=False`；阶段 6 起 `/v1/chat/completions` 的 `messages` 会套 chat template，`prompt` / `/generate` 仍是 raw prompt。

## 目录结构

```
python/minisgl/          # 自己的引擎实现
  core.py                # SamplingParams、Req / Batch / Context
  layers/                # nn.Module：RMSNorm、Linear、RoPE、Attention、Embedding
  models/                # 配置、Llama/Qwen3、safetensors 权重加载
  kvcache/               # KV 池（MHA）、前缀缓存接口、naive / radix 前缀缓存
  attention/             # attention backend 接口、torch 参考实现与 FlashInfer
  scheduler/             # 连续批处理：prefill/decode 管理、页分配、主循环、ZMQ I/O
  engine/                # Engine（forward_batch）、采样器、naive 生成循环
  llm/                   # 离线 LLM.generate() 接口
  message/               # 进程间消息 dataclass + msgpack 序列化
  tokenizer/             # tokenize / 增量 detokenize worker
  server/                # CLI、进程启动、FastAPI 前端
  metrics/               # 调度器运行时统计 / Prometheus 导出
  utils/                 # 日志、Tokenizer 加载、ZMQ 封装
  env.py                 # MINISGL_* 环境变量开关
scripts/
  generate_naive.py      # 阶段 1 生成/对比/序列长度 benchmark
  generate_paged.py      # 阶段 2 paged 批量生成/对比/batch·长度 benchmark
  generate_continuous.py # 阶段 3–5 连续批处理 / 分块预填充 / 前缀缓存生成与压测
  bench_serving.py       # 阶段 6 服务端并发压测（TTFT / ITL / 吞吐）
  compare_serving.py     # 阶段 6 服务端与离线 LLM.generate 一致性对比
docs/
  bench-console-plan.zh-CN.md # Bench 闭环与 Web 控制台方案
tools/
  benchkit/              # Bench 闭环：schema / spec / client / datasets / aggregate / store / sampler / profiles / server_ctl / runner / compare / offline / adapters
  reference_hf.py        # 黄金基线：greedy 生成 + logits
  compare.py             # 与基线对比（token 精确 / logits 容差）
  bench.py               # TTFT / ITL / 吞吐 / 峰值显存
  workloads.py           # 20 条固定 prompt + 7 组固定负载
  hf_runtime.py          # 共用的 HF 加载与 greedy 解码
  memory.py              # CUDA 显存统计（显式绑定 --device，避免读到 0 号卡）
tests/
  test_reference.py      # GPU 端到端回归（gpu + slow）
  test_hf_runtime.py     # CPU 小模型解码语义测试
  test_compare.py        # 对比工具单测
  test_workloads.py      # 负载定义单测
  test_model.py          # 层/模型前向对齐 HF、权重映射（CPU）
  test_naive_generate.py # naive 生成语义（CPU）
  test_naive_generation.py # 阶段 1 GPU 验收
  test_module_migration.py # nn.Module 迁移与严格加载（CPU）
  test_kvcache_alloc.py  # 页分配、跨页与完整性（CPU）
  test_torch_attn.py     # extend prefill 的 causal 偏移（CPU）
  test_attention_registry.py # attention 注册表 / auto 回退 / 混合后端（CPU）
  test_flashinfer_backend.py # FlashInfer 与 torch 后端对齐（GPU）
  test_paged_engine.py   # 批量生成与阶段 1 一致（CPU）
  test_paged_generation.py # 阶段 2 GPU 验收
  test_generate_paged_log.py # 阶段 2 日志格式（CPU）
  test_sampler.py        # 每请求采样参数（CPU）
  test_continuous_scheduler.py # 连续批处理语义（CPU）
  test_continuous_generation.py # 阶段 3 GPU 验收
  test_chunked_prefill.py # 分块预填充语义（CPU）
  test_radix_cache.py    # 前缀缓存匹配/分裂/淘汰与 cache on/off（CPU）
  test_message.py        # 阶段 6 消息序列化往返（CPU）
  test_tokenize.py       # raw prompt / chat template 编码（CPU）
  test_detokenize.py     # 增量 detokenize 与不完整 UTF-8（CPU）
  test_zmq_ipc.py        # ZMQ PUSH/PULL、PUB/SUB（CPU）
  test_frontend.py       # API 前端与假后端联调（CPU）
  test_tokenizer_worker.py # tokenizer worker 主循环（CPU）
  test_scheduler_result_hook.py # result_sink / retain_states / 消息入口（CPU）
  test_server_args.py    # 服务端参数与 ZMQ 地址归属（CPU）
  test_bench_serving.py  # 压测脚本工具函数与 --record 端到端（CPU）
  test_bench_schema.py   # Bench RunRecord 序列化协议（CPU）
  test_bench_aggregate.py # Bench 百分位/吞吐/TPOT/goodput（CPU）
  test_bench_store.py    # Bench SQLite + 产物落盘（CPU）
  test_bench_client.py   # Bench 异步流式客户端（CPU 假 SSE 服务）
  test_bench_sampler.py  # P2 压测采样器与峰值显存（CPU）
  test_metrics_stats.py  # P2 调度器统计快照 / Prometheus 导出（CPU）
  test_scheduler_stats.py # P2 Scheduler 埋点 / 前缀命中 / usage 回调（CPU）
  test_server_stats.py   # P2 /stats /metrics / 流与非流式 usage（CPU）
  test_bench_profiles.py # P3/P4 profile 加载与矩阵/场景展开（CPU）
  test_bench_spec.py     # Schema v2 工作负载/引擎组件 spec 校验（CPU）
  test_bench_datasets.py # P3 文本/共享前缀/token/tokenizer 精确 prompt（CPU）
  test_bench_server_ctl.py # P3 服务子进程启停与健康检查（CPU）
  test_bench_compare.py  # P3 基线对比与回归退出码（CPU）
  test_bench_offline.py  # P3 离线引擎基准适配（CPU 小模型）
  test_bench_runner.py   # P3 统一 runner 端到端（CPU 假服务/子进程）
  test_console_api.py    # P4 控制台 API / 静态资源 / 前端 DOM 与语法（CPU）
  test_console_prompts.py # 控制台请求 prompt 还原（方案 A）与悬停/详情交互资源（CPU）
  test_console_adapters.py # P4 legacy JSON 只读适配与正确性对比（CPU）
console/
  server.py              # P4 只读 FastAPI 后端（v2 维度筛选 + 组件差异）
  catalog.py             # P4 统一 Catalog（bench store + legacy JSON）
  static/                # P4 单页前端（index.html / app.js / styles.css）
  fake_openai_server.py  # 测试用假 OpenAI 兼容服务
  test_model_dir.py      # 模型下载目录解析（CPU）
  test_memory.py         # 显存统计绑定设备（CPU）
experiments/log.md       # 实验记录
```

## 测试

```bash
pytest                       # CPU 测试可直接跑；GPU 测试在无卡机器上自动跳过
pytest -m "gpu and slow"     # 在 GPU 主机上跑端到端回归
pytest tests/test_compare.py::test_token_mismatch_fails
```

CPU 测试不下载权重，使用随机初始化的小 Llama / Qwen3 验证缓存、页分配与停止语义。

## 与参考实现的关系

- 参考仓库：`/Users/bj/Coding/github/mini-sglang`（upstream `sgl-project/mini-sglang`）。
- 阅读顺序：`core` → `layers` → `models` → `kvcache` → `attention` → `scheduler` → `engine` → `message/tokenizer/server` → `distributed` → `kernel`。
- 每个阶段先自己写，卡住后只对照接口和关键函数；每个优化都要能单独关闭并量化。
