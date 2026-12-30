# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 开发规范
1. 每个阶段的代码完成后，将该阶段对应的架构图补充在reproduction-roadmap.zh-CN.md对应的位置里，并补充对应的测试命令
2. 不要写太多繁杂注释，注释统一用中文，只在关键作用的代码进行注释
3. 用户没有明确声明，不要自作主张进行改动和开发
4. 涉及到hugging face的地方，统一替换成等效的modelscope代码
5. 每实现一个新优化，必须按 [docs/gpu-validation-workflow.zh-CN.md](docs/gpu-validation-workflow.zh-CN.md) 执行 GPU 验证流程：Gate 0 预检 → Gate 1 正确性（GPU 测试、固定 prompt 对齐、开关 on/off 一致）→ Gate 2 性能 A/B（同环境同负载、重复实验、Compare 回归阈值与公平性检查）→ Gate 3 归因剖析 → Gate 4 归档记录；优化必须保留可关闭的开关，相关 GPU 验证/压测命令写到对应的执行方案处, 验证命令尽量整理成一次性的nohup串行执行顺序

## 项目定位

本仓库是**从零复现 mini-sglang 推理引擎**的工程，按 [reproduction-roadmap.zh-CN.md](reproduction-roadmap.zh-CN.md) 分 13 个阶段（阶段 0–12）推进。路线图是唯一的规格来源：每个阶段的目标、要实现的模块、验收标准、常见坑都在里面，动手前先读对应阶段。

- **参考实现（只读）**：`/Users/bj/Coding/github/ai_infra/mini-sglang`（upstream `sgl-project/mini-sglang`，当前 `9a91cfa`）。其中 `docs/features.zh-CN.md`、`docs/structures.zh-CN.md`、`docs/reproduction-roadmap.zh-CN.md` 是本地未提交的中文文档。
- **当前状态**：阶段 0 脚手架完成；阶段 1 最小生成器、阶段 2（`nn.Module`、KV Cache、批量前向、Paged Attention）、阶段 3（连续批处理、每请求采样、离线 LLM）、阶段 4（chunked prefill、`--sched-policy`）、阶段 5（radix 前缀缓存、`--cache-type`）、阶段 6（消息、ZMQ 多进程、Tokenizer/Detokenizer、OpenAI 兼容 API、shell）的代码与 CPU 测试完成。阶段 7 已接入 FlashInfer（`attention/fi.py`、支持 `page_size ∈ {1,16,32,64,128}`、`--attn fi|auto|prefill,decode`、`MINISGL_FLASHINFER_USE_TENSOR_CORES`）与 FlashAttention（`attention/fa.py`，基于 `sgl_kernel.flash_attn`、`--attn fa`、可与 FI 混用）；TensorRT-LLM 后端待补。阶段 8 已实现 CUDA Graph 代码与 CPU 测试：`engine/graph.py`（`GraphRunner` / `GraphCaptureBuffer`、decode 分桶 `pad_batch`、capture/replay）、`Engine` 的 dummy 请求与 dummy page、`fi` / `fa` / hybrid 后端静态 metadata 捕获与 replay 契约、Scheduler 先 `pad_batch` 再分配页、`--cuda-graph-max-bs` / `--cuda-graph-bs` 开关（默认 0 关闭；`torch` 参考后端开启时明确报错），`/stats`、`/api/engine` 与 bench schema v2 记录实际捕获桶；阶段 1–8 的 GPU 验收仍需在 GPU 主机上运行黄金基线对比、压测与 `tests/test_cuda_graph_gpu.py`。阶段 9 已实现重叠调度代码与 CPU 测试：`Scheduler` 增加 `ForwardInput` / `ForwardData`、`_prepare_batch` 冻结每轮输入与 `continues` 快照、`_forward` 在 engine stream 上 gather/forward/写回 token 并重记 copy_done event、`_process_last_data` 结果处理（`lazy_free_region`、EOS/中止在途 batch 的 deferred free）、`overlap_loop` / `normal_loop`、双 stream（`Engine.stream` + scheduler stream，CUDA Graph capture/replay 与 forward 同引擎流）；`serve_forever` 注入 `receive_messages` 驱动 overlap 循环；开关 `MINISGL_DISABLE_OVERLAP_SCHEDULING` / `--disable-overlap-scheduling` / LLM `disable_overlap_scheduling`（默认开启），`engine.scheduler.overlap_scheduling` 写入 `/stats`、`/api/engine` 与 bench schema v2；阶段 9 的 GPU 验收还需运行 `tests/test_overlap_scheduler_gpu.py` 与 roadmap 阶段 9 的 A/B 压测。Bench 闭环 P1–P3 已完成：P1 为 `tools/benchkit/` 数据协议、异步客户端、聚合指标、SQLite 落盘与 `scripts/bench_serving.py --record`；P2 为 `python/minisgl/metrics/` 统计埋点、`/stats` + `/metrics`、真实 usage（流式 `stream_options.include_usage`）与 `tools/benchkit/sampler.py` 压测采样；P3 为统一 runner/profile 矩阵/服务启停/基线对比/离线适配/稳态吞吐；P4 为 Web 控制台（`console/`：Runs 分页/删除、Detail、Compare，Compare 支持与 Runs 相同的筛选、可比较 candidate 过滤、数据属性/口径差异与实验聚合对比，Detail 展示 correctness outputs 与 profiler trace 下载；含 `out/**/golden.json` 与 `out/bench/*_hf.json` 只读适配与正确性对比；删除仅支持 bench_store 记录并同步清理 manifest/aggregate）。Bench schema v2 已完成：`tools/benchkit/spec.py` 强类型 workload/engine spec、四场景 profile、服务端 `/api/engine` 与扩展 `/stats`、请求级 cached tokens、p95/prompt/prefill/KV/显存 headroom/冷热前缀指标、控制台按引擎组件分组筛选与 Compare 组件差异/公平性提示；新增优化模块元数据（`optimization.module/variant/pair_id/switch`、runner `--optimization-*` 参数、控制台优化模块/变体/配对组筛选与 `/api/optimization_pairs` on/off 一键配对对比）；旧 run 通过 label/experiment_id/引擎维度只读推断优化元数据并标记“旧数据推断”，兼容旧 SQLite。控制台请求明细支持悬停查看 prompt 预览、点击行打开完整请求详情（方案 A 只读还原：bench 配置确定性重建、exact_input 懒加载 tokenizer、legacy cases prompt、offline token ids，不落库，`/api/runs/{run_id}/requests/{index}/prompt` 按需返回完整 prompt，无法还原时展示原因）。GPU 验证工具补齐已完成：重复聚合（aggregates + 方差提示）、实验 manifest/实验级 baseline 匹配、runner 正确性门禁（golden / serving-offline / outputs）、单 batch 微基准 `one_batch` 与 scheduler `/start_profile`/`/stop_profile` profiler 钩子，控制台支持实验聚合对比。方案见 `docs/bench-console-plan.zh-CN.md`、`docs/bench-engine-dimensions-plan.zh-CN.md` 与 `docs/gpu-validation-workflow.zh-CN.md`。
- 代码应写在**本仓库**；参考仓库只用于卡住后对照接口和关键函数，不要整段搬运。先自己写，再 diff。

## 运行环境

- 运行时**必须** Linux + NVIDIA GPU：`sgl_kernel`、`flashinfer`、`tvm-ffi` JIT 都依赖 CUDA，macOS/Windows 原生不行。参考仓库根目录有 `Dockerfile`。
- 实验服务器驱动为 CUDA 12.8，安装时必须带 `--torch-backend=cu128`（或 `export UV_TORCH_BACKEND=cu128`），否则 uv 会装 PyPI 上由更新 CUDA 编译的 torch，运行时报 “NVIDIA driver too old”。
- 本工作区是 macOS：可以写代码、跑纯 CPU 逻辑和 lint，但任何 `import torch` + CUDA kernel 的验证都要在 GPU 机器/容器上执行。
- Python 3.10–3.12，包管理用 `uv`。
- 首个目标模型：`Qwen/Qwen3-0.6B`（bf16，GQA + QK Norm）。默认从 ModelScope 下载；如需改用 HuggingFace，加 `--model-source huggingface`。两者统一下载到 `~/data`（`MINISGL_MODEL_DIR` 可覆盖）。
- 阶段 6 之前 prompt 一律用 **raw token ids**，不套 chat template；chat template 留到服务化阶段单独验证。

## 目录结构（路线图 §0.3）

```
python/minisgl/          # 自己的实现，模块划分与参考实现一致
  core.py                # SamplingParams、Req / Batch / Context
  layers/                # nn.Module：RMSNorm、Linear、RoPE、Attention、Embedding
  models/                # 配置、Llama/Qwen3、safetensors 权重加载
  kvcache/               # KV 池、前缀缓存接口、naive / radix 前缀缓存
  attention/             # attention backend 接口、torch 参考实现与 FlashInfer
  scheduler/             # 连续批处理：prefill/decode 管理、页分配、主循环、ZMQ I/O
  engine/                # Engine、采样器、CUDA Graph、naive 生成循环
  llm/                   # 离线 LLM.generate()
  message/               # 进程间消息 dataclass + msgpack 序列化
  tokenizer/             # tokenize / 增量 detokenize worker
  server/                # CLI（args）、多进程启动（launch）、FastAPI（api_server）
  metrics/               # P2：调度器统计 / 快照 / Prometheus 导出
  utils/                 # 日志、Tokenizer 加载、ZMQ 封装
  env.py                 # MINISGL_* 环境变量开关
scripts/generate_naive.py # 阶段 1：生成 / 对比 / 长度基准
scripts/generate_paged.py # 阶段 2：paged 批量生成 / 对比 / batch·长度基准
scripts/generate_continuous.py # 阶段 3–5：连续批处理 / 分块预填充 / 前缀缓存生成与压测
scripts/bench_serving.py # 阶段 6：服务端并发压测（TTFT / ITL / 吞吐，支持 --record / --append-log）
scripts/compare_serving.py # 阶段 6：服务端与离线 LLM.generate 输出一致性对比
tools/benchkit/            # Bench 闭环：schema / spec / client / datasets / aggregate / store / sampler / profiles / server_ctl / runner / compare / offline / adapters / repeats / experiments / correctness / one_batch
tools/reference_hf.py    # 黄金基线：HF greedy 生成 + logits
tools/compare.py         # 与黄金输出对比（token 精确 / logits 容差）
tools/bench.py           # TTFT / ITL / 吞吐 / 峰值显存
tools/workloads.py       # 20 条固定 prompt + 固定测试负载
tools/hf_runtime.py      # 共用的 HF 加载与 greedy 解码（含 EOS 语义）
tests/test_reference.py  # 端到端正确性（gpu + slow）
tests/test_hf_runtime.py # 小模型 CPU 解码语义测试
tests/test_compare.py    # 对比工具单测
tests/test_workloads.py  # 负载定义单测
tests/test_model.py      # 前向对齐 HF、权重映射（CPU）
tests/test_naive_generate.py # 阶段 1 生成语义（CPU）
tests/test_naive_generation.py # 阶段 1 GPU 验收
tests/test_module_migration.py # 阶段 2 nn.Module 迁移与严格加载（CPU）
tests/test_kvcache_alloc.py    # 阶段 2 页分配（CPU）
tests/test_torch_attn.py       # 阶段 2 extend prefill 语义（CPU）
tests/test_attention_registry.py # 阶段 7 注册表 / auto 回退 / 混合后端（CPU）
tests/test_flashinfer_backend.py # 阶段 7 FlashInfer 与 torch 后端对齐（GPU）
tests/test_flash_attention_backend.py # 阶段 7 FlashAttention 与 torch 后端对齐（GPU）
tests/test_cuda_graph.py       # 阶段 8 CUDA Graph 分桶 / 缓冲 / pad / replay / 参数与调度接线（CPU）
tests/test_cuda_graph_gpu.py   # 阶段 8 CUDA Graph on/off 逐 token 一致性（GPU）
tests/test_overlap_scheduler.py     # 阶段 9 重叠调度流水线 / on-off / EOS / abort / 开关接线（CPU）
tests/test_overlap_scheduler_gpu.py # 阶段 9 重叠调度 on/off 逐 token 一致（GPU，含 CUDA Graph / fi / fa）
tests/test_paged_engine.py     # 阶段 2 批量生成一致性（CPU）
tests/test_paged_generation.py # 阶段 2 GPU 验收
tests/test_generate_paged_log.py # 阶段 2 日志格式（CPU）
tests/test_sampler.py          # 阶段 3 每请求采样（CPU）
tests/test_continuous_scheduler.py # 阶段 3 连续批处理语义（CPU）
tests/test_continuous_generation.py # 阶段 3/4 GPU 验收
tests/test_chunked_prefill.py  # 阶段 4 分块预填充语义（CPU）
tests/test_radix_cache.py      # 阶段 5 前缀缓存语义与 cache on/off（CPU）
tests/test_message.py          # 阶段 6 消息序列化往返（CPU）
tests/test_tokenize.py         # 阶段 6 raw prompt / chat template（CPU）
tests/test_detokenize.py       # 阶段 6 增量 detokenize（CPU）
tests/test_zmq_ipc.py          # 阶段 6 ZMQ PUSH/PULL 与 PUB/SUB（CPU）
tests/test_frontend.py         # 阶段 6 API 前端与假后端联调（CPU）
tests/test_tokenizer_worker.py # 阶段 6 tokenizer worker 主循环（CPU）
tests/test_scheduler_result_hook.py # 阶段 6 result_sink / retain_states（CPU）
tests/test_server_args.py      # 阶段 6 服务端参数与 ZMQ 地址（CPU）
tests/test_bench_serving.py    # 阶段 6 压测脚本工具函数与 --record 端到端（CPU）
tests/test_bench_schema.py     # Bench RunRecord 数据协议（CPU）
tests/test_bench_aggregate.py  # Bench 百分位/吞吐/TPOT/goodput（CPU）
tests/test_bench_store.py      # Bench SQLite + 产物落盘（CPU）
tests/test_bench_client.py     # Bench 异步流式客户端（CPU 假 SSE 服务）
tests/test_bench_sampler.py    # P2 压测采样器与峰值显存（CPU）
tests/test_metrics_stats.py    # P2 调度器统计快照 / Prometheus 导出（CPU）
tests/test_scheduler_stats.py  # P2 Scheduler 埋点 / 前缀命中 / usage 回调（CPU）
tests/test_server_stats.py     # P2 /stats /metrics / 流与非流式 usage（CPU）
tests/test_bench_profiles.py   # P3/P4 profile 加载、矩阵与场景展开（CPU）
tests/test_bench_spec.py       # Schema v2 工作负载/引擎组件 spec（CPU）
tests/test_bench_datasets.py   # P3 文本/共享前缀/token/tokenizer 精确 prompt（CPU）
tests/test_bench_server_ctl.py # P3 服务子进程启停与健康检查（CPU）
tests/test_bench_compare.py    # P3 基线对比与回归退出码（CPU）
tests/test_bench_offline.py    # P3 离线引擎基准适配（CPU 小模型）
tests/test_bench_runner.py     # P3 统一 runner 端到端（CPU 假服务/子进程）
tests/test_console_api.py      # P4 控制台 API / 静态资源 / 前端 DOM 与语法（CPU）
tests/test_console_adapters.py # P4 legacy JSON 只读适配与正确性对比（CPU）
tests/test_console_prompts.py  # 控制台请求 prompt 还原（方案 A）与悬停/详情交互资源（CPU）
tests/test_bench_repeats.py    # GPU 验证补齐：重复实验聚合（CPU）
tests/test_bench_experiments.py # GPU 验证补齐：实验 manifest / case 匹配 / 实验级对比（CPU）
tests/test_bench_correctness.py # GPU 验证补齐：golden / serving-offline / outputs 正确性门禁（CPU）
tests/test_bench_one_batch.py  # GPU 验证补齐：固定形状单 batch 微基准与 trace（CPU）
tests/test_scheduler_profiler.py # GPU 验证补齐：scheduler profiler / profile 消息与接口（CPU）
tests/test_console_experiments.py # 控制台实验聚合 API 与输出级正确性对比（CPU）
tests/test_bench_optimization.py # 优化模块元数据（module/variant/pair_id/switch）与配对（CPU）
tests/test_console_optimization.py # 控制台优化模块筛选、配对 API 与 Compare 差异（CPU）
tests/test_console_pagination_delete.py # 控制台分页、删除记录与 profiler trace 下载（CPU）
tools/benchkit/adapters.py     # P4 legacy JSON 适配器（golden/paged/continuous/bench-hf）
console/                       # P4 只读 Web 控制台（server.py + catalog.py + prompts.py + static/ 单页前端）
docs/bench-console-plan.zh-CN.md # Bench 闭环与 Web 控制台方案
docs/gpu-validation-workflow.zh-CN.md # 新优化的 GPU 验证流程（四道门）
tests/test_model_dir.py        # 模型下载目录解析（CPU）
tests/test_memory.py           # 显存统计绑定设备（CPU）
experiments/log.md       # 每次实验记录
out/                     # 基线/基准输出（gitignored，可在 GPU 主机重新生成）
```

## 常用命令

```bash
uv venv --python=3.12 && source .venv/bin/activate
uv pip install -e ".[dev]" --torch-backend=cu128   # GPU 主机；macOS 本地只跑 CPU 测试可省略

pytest                                  # 全部测试（无 GPU 时 gpu 用例自动跳过）
pytest tests/test_compare.py -q         # CPU 单测，本机可直接跑
pytest -m "gpu and slow"                # GPU 端到端回归

python tools/reference_hf.py --model Qwen/Qwen3-0.6B    # 生成黄金基线
python tools/reference_hf.py --check-determinism        # 同配置重跑并比对
python tools/compare.py --baseline out/golden/Qwen__Qwen3-0.6B/golden.json \
                        --actual   out/run/golden.json
python tools/bench.py --model Qwen/Qwen3-0.6B --load all
python tools/bench.py --list
# 跑完自动把记录追加到 experiments/log.md 的「## 阶段 N」小节（N 可为 0–12 任一阶段）
python tools/bench.py --model Qwen/Qwen3-0.6B --load all --append-log --log-stage 2 --log-note "…"
# 阶段 1 的 naive 生成 / 长度基准同样支持 --append-log
python scripts/generate_naive.py --model Qwen/Qwen3-0.6B \
    --bench-lengths 128,256,512,1024,2048 --append-log --log-stage 1
# 阶段 2 paged 批量生成 / batch·序列长度基准，同样支持 --append-log
python scripts/generate_paged.py --model Qwen/Qwen3-0.6B --page-size 16 --warmup 1
python scripts/generate_paged.py --model Qwen/Qwen3-0.6B \
    --bench-batch-sizes 1,2,4,8 --warmup 1 --append-log --log-stage 2
python scripts/generate_paged.py --model Qwen/Qwen3-0.6B \
    --bench-seq-lens 128,256,512,1024 --warmup 1 --append-log --log-stage 2
# --warmup N 默认 1：每个配置计时前用同形状请求预热，避免首 batch 启动开销污染 prefill
# 阶段 3 连续批处理：生成 / 并发·串行压测，同样支持 --append-log
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B --page-size 16 --warmup 1
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B \
    --page-size 16 --max-running-req 50 --bench-num-requests 200 \
    --bench-input-len 256 --bench-output-len 32 --bench-mixed --bench-serial \
    --warmup 1 --append-log --log-stage 3
# 阶段 5 前缀缓存：--cache-type radix，配合共享前缀流量观察 TTFT 下降
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B \
    --page-size 16 --max-prefill-length 2048 --cache-type radix \
    --bench-num-requests 8 --bench-shared-prefix 4096 --bench-input-len 64 \
    --bench-output-len 16 --warmup 1 --append-log --log-stage 5
# 阶段 6 服务化：OpenAI 兼容 API / shell；另开终端用 bench_serving 压测
python -m minisgl --model Qwen/Qwen3-0.6B --device cuda:1 \
    --page-size 16 --cache-type radix --max-running-requests 50 --port 1919
python -m minisgl --model Qwen/Qwen3-0.6B --device cuda:1 --shell
curl -s -N http://127.0.0.1:1919/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":32,"stream":true}'
python scripts/bench_serving.py --base-url http://127.0.0.1:1919 \
    --num-requests 20 --concurrency 20 --input-len 256 --output-len 32 \
    --append-log --log-stage 6
python scripts/compare_serving.py --base-url http://127.0.0.1:1919 \
    --offline-model Qwen/Qwen3-0.6B --device cuda:1 --max-tokens 16 \
    --limit 20 --concurrency 20 --append-log --log-stage 6
# Bench 闭环 P1–P3：统一 runner（启停服务 / 矩阵 / 基线对比 / 离线 / 追加实验日志）
python -m tools.benchkit.runner --profile smoke --bench-dir out/bench --cuda-device 7 \
    --baseline latest --append-log --log-stage 6 --log-note "P3 smoke"
python -m tools.benchkit.runner --profile matrix --append-log --log-stage 6
python -m tools.benchkit.runner --profile offline --mode offline \
    --append-log --log-stage 6
# Bench schema v2 场景 profile（interactive / long_context / concurrency_sweep / prefix_cache）
python -m tools.benchkit.runner --profile interactive --append-log --log-stage 6
python -m tools.benchkit.runner --profile long_context --append-log --log-stage 6
python -m tools.benchkit.runner --profile concurrency_sweep --append-log --log-stage 6
python -m tools.benchkit.runner --profile prefix_cache --append-log --log-stage 6
python -m tools.benchkit.compare --bench-dir out/bench --baseline latest --candidate <run_id>
# GPU 验证工具补齐：重复聚合 / 实验级 baseline / 正确性门禁 / one_batch / profiler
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
python -m tools.benchkit.compare --bench-dir out/bench --list-experiments
python -m tools.benchkit.compare --bench-dir out/bench --cuda-device 7 \
    --baseline-experiment exp-base --candidate-experiment exp-cand --append-log --log-stage 6
curl -X POST http://127.0.0.1:1919/start_profile -H 'Content-Type: application/json' \
    -d '{"trace_dir":"out/profiles"}'
curl -X POST http://127.0.0.1:1919/stop_profile
# P4：启动只读 Web 控制台；先跑 runner 生成示例数据（--append-log 兼容）
python -m console.server --host 127.0.0.1 --port 8000
# 旧入口仍可用：压测落盘（SQLite + JSON）+ 采样 /stats + 追加实验日志
python scripts/bench_serving.py --base-url http://127.0.0.1:1919 \
    --num-requests 20 --concurrency 20 --input-len 256 --output-len 32 \
    --slo ttft=500,tpot=50,e2el=3000 --record --sample-interval 0.2 \
    --append-log --log-stage 6 --log-note "P2 bench + server stats"
curl -s http://127.0.0.1:1919/stats
curl -s http://127.0.0.1:1919/api/engine
curl -s http://127.0.0.1:1919/metrics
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
# 阶段 6 CPU 单测（消息 / tokenizer / ZMQ / frontend / Scheduler 回调）
pytest tests/test_message.py tests/test_tokenize.py tests/test_detokenize.py \
       tests/test_zmq_ipc.py tests/test_frontend.py tests/test_tokenizer_worker.py \
       tests/test_scheduler_result_hook.py tests/test_server_args.py \
       tests/test_bench_serving.py tests/test_attention_registry.py -q
# 阶段 7 GPU：FlashInfer / FlashAttention 与 torch 后端对齐；安装对应依赖后运行
uv pip install -e ".[flashinfer]" --torch-backend=cu128
pytest tests/test_flashinfer_backend.py -m gpu -q
uv pip install -e ".[fa]" --torch-backend=cu128   # sgl-kernel；缺 libnuma1 时 apt 安装
pytest tests/test_flash_attention_backend.py -m gpu -q
# 阶段 7 生成 / 压测（--attn fi|auto|prefill,decode；fi 支持 page_size 1/16/32/64/128）
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B --page-size 128 \
    --attn fi --bench-num-requests 32 --bench-input-len 512 --bench-output-len 32 \
    --append-log --log-stage 7
# 阶段 8 CUDA Graph（默认 --cuda-graph-max-bs 0 关闭；需 --attn fi / fa 或解码侧为它们的混合后端）
pytest tests/test_cuda_graph.py -q
CUDA_VISIBLE_DEVICES=7 pytest tests/test_cuda_graph_gpu.py -m gpu -q
python scripts/generate_continuous.py --model Qwen/Qwen3-0.6B --device cuda:1 \
    --page-size 16 --num-pages 512 --attn fi --cuda-graph-max-bs 32 \
    --bench-num-requests 32 --bench-input-len 512 --bench-output-len 32 \
    --append-log --log-stage 8
python -m minisgl --model Qwen/Qwen3-0.6B --device cuda:1 --page-size 16 \
    --num-pages 512 --attn fi --cuda-graph-max-bs 32 --cache-type radix \
    --max-running-requests 50 --port 1919
# 阶段 9 重叠调度（默认开启；--disable-overlap-scheduling 或 MINISGL_DISABLE_OVERLAP_SCHEDULING=1 关闭）
pytest tests/test_overlap_scheduler.py -q
CUDA_VISIBLE_DEVICES=7 pytest tests/test_overlap_scheduler_gpu.py -m gpu -q
python -m tools.benchkit.runner --profile offline --mode offline --bench-dir out/bench --cuda-device 7 \
    --attn fi --page-size 16 --num-pages 2048 --max-running-requests 32 \
    --num-requests 32 --input-len 512 --output-len 32 --warmup 1 --repeats 3 \
    --disable-overlap-scheduling --experiment-id exp-stage9-off-b32 --run-label overlap-off \
    --append-log --log-stage 9 --log-note "阶段 9 离线 batch=32 overlap off"
python -m tools.benchkit.runner --profile offline --mode offline --bench-dir out/bench --cuda-device 7 \
    --attn fi --page-size 16 --num-pages 2048 --max-running-requests 32 \
    --num-requests 32 --input-len 512 --output-len 32 --warmup 1 --repeats 3 \
    --experiment-id exp-stage9-on-b32 --run-label overlap-on \
    --baseline-experiment exp-stage9-off-b32 \
    --append-log --log-stage 9 --log-note "阶段 9 离线 batch=32 overlap on"

black . && ruff check . --fix && mypy python/minisgl   # 与参考仓库一致的 lint 栈
```

新增或改动 `tools/` 的入口后同步更新本节与 [README.md](README.md)。

## 阶段工作流（每个阶段都执行）

1. 只读本阶段对应的 1–3 个模块 + 路线图对应小节，先画数据流再写代码。
2. 先定接口（`nn.Module` 基类、`BaseAttnBackend`/`BaseAttnMetadata`、`BasePrefixCache`/`BaseCacheHandle`、`BaseKVCachePool`），再填最朴素的 PyTorch 实现。
3. 与上一阶段 / HF 黄金基线对齐，达到路线图 §2 中该阶段的**全部验收标准**才进入下一阶段。
4. 固化一组性能数字并写入 `experiments/log.md`（日期、commit、配置、TTFT、ITL p50/p99、吞吐、峰值显存）。
5. 每个优化都必须有开关（CLI flag 或环境变量），保证能一键回到上一阶段。
6. 分支 `stage-NN-topic`，验收后打 tag `v0.N-topic`。

核心路径（时间有限时）：阶段 0 → 1 → 2 → 3 → 4 → 5 → 6 → 9 → 12。

七条原则见路线图 §0.2，最关键的三条：**先正确后性能**、**一次只引入一个优化**、**任何时刻系统保持可运行**。

## 跨模块不变量（改调度/KV/attention 前先看）

这些是路线图里分散在多节、但会同时影响 scheduler / kvcache / attention 后端的设计约定：

- **`Req` 状态机**：`cached_len`（已写入 KV 的长度）、`device_len`（当前参与计算的序列长度）、`extend_len = device_len - cached_len`；`complete_one()` 做 `cached_len = device_len; device_len += 1`。`positions` 是绝对位置：prefill 为 `cached_len..device_len-1`，decode 为单个 `cached_len`。
- **KV 池布局**：`(2, num_layers, num_pages + 1, page_size, local_kv_heads, head_dim)`；`+1` 是给 CUDA Graph 填充请求用的 dummy page，从阶段 2 起就预留。
- **页表语义**：scheduler 侧 `Context.page_table` 始终按 **page_size=1 的原始 token 槽位**记录（形状 `(max_running_req + 1, aligned_max_seq_len)`，int32，列数 32 对齐，最后一行 dummy）；由 attention 后端在边界处换算成页号。这样调度逻辑与后端解耦。
- **`out_loc`**：本轮 K/V 要写入的物理槽位；prefill 是 `page_table[table_idx, cached_len:device_len]`，decode 是单个新槽位。**先 store KV，再跑 attention**（decode 的自注意力需要包含当前 token）。
- **GQA 映射**：Q 头到 KV 头用 `q_head // (num_qo_heads // num_kv_heads)`；KV 头数少于 Q 头数时是整除分组，不是取模。
- **前缀缓存生命周期**（路线图阶段 5 是最易错处）：匹配到的 handle 在 prefill 期间 `lock`、结束后 `unlock`；prefill 完整结束后才插入 radix 树；`[old_handle.cached_len, new_handle.cached_len)` 段要释放；请求结束释放尾部。匹配用 `input_ids[:-1]`，插入/匹配长度向下对齐到 `page_size`。
- **确定性**：decode batch 一律按 `uid` 排序，TP 各 rank 的调度顺序必须一致。
- **重叠调度**：`ForwardInput`（batch、sampling args、输入/写回索引）必须冻结；pinned host buffer 不能复用；GPU 仍在执行 batch 时不能释放其页，用 `lazy_free_region` 延后归还；完成判断/发结果/释放页都在"结果处理"阶段做。

## 正确性标准

- **token 级**：greedy 输出必须与 HF 逐 token 完全一致（20+ 条固定 prompt）。
- **logits 级**：bf16 下 `max_abs_diff < 1e-2`，fp32 调试收紧到 `1e-3`。
- 每个新特性都要做 on/off 对比：cache on/off、page_size 1/4/16、graph on/off、overlap on/off、attn 后端切换，输出都应在容差内一致。
- 空闲时跑完整性检查：`free_pages + used_pages == num_pages`；page_size>1 时空闲槽位必须页对齐。
- torch attention 参考后端永远保留，作为新特性/新页大小的对照。

## 参考实现使用方式

- 阅读/实现顺序：`core` → `layers` → `models` → `kvcache` → `attention` → `scheduler` → `engine` → `message/tokenizer/server` → `distributed` → `kernel`。每阶段只看对应文件。
- 上游工程约定（`Context` 全局单例、ZMQ ipc 地址由 PID 派生、`from __future__ import annotations`、100 列、严格 mypy）可参考其 `CLAUDE.md`；本仓库以自身 `pyproject.toml` 为准。
- 上游的 `docs/features.zh-CN.md`、`docs/structures.zh-CN.md` 是理解进程架构与特性的补充材料。
