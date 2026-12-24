"""推理引擎：模型、KV 池、页表、attention backend 与采样器。

Engine 只负责一次 batch forward；请求生命周期、页分配和调度属于
``scheduler.Scheduler``。阶段 2 的静态驱动 ``PagedEngine`` 复用这里的引擎部分。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from minisgl.attention import BaseAttnBackend, create_attention_backend
from minisgl.core import Batch, Context, Req, SamplingParams, set_global_ctx
from minisgl.kvcache import create_kvcache_pool
from minisgl.kvcache.naive_cache import NaiveCacheHandle
from minisgl.models import BaseLLMModel, ModelConfig

from .graph import GraphRunner, get_free_memory
from .sample import BatchSamplingArgs, Sampler


@dataclass
class ForwardOutput:
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    logits: torch.Tensor  # 每个请求最后一个 query 的 logits
    copy_done_event: torch.cuda.Event | None = None


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class Engine:
    def __init__(
        self,
        model: BaseLLMModel,
        model_config: ModelConfig,
        *,
        num_pages: int,
        page_size: int = 1,
        max_running_req: int = 16,
        max_seq_len: int | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        attn_backend: BaseAttnBackend | str | None = None,
        sampler: Sampler | None = None,
        cuda_graph_max_bs: int | None = 0,
        cuda_graph_bs: Sequence[int] | None = None,
    ) -> None:
        self.device = torch.device(device)
        # 对齐当前 CUDA 设备：torch.cuda.Event / current_stream 默认跟随 current device，
        # 否则 cuda:N（N>0）下会出现 Event device mismatch
        if self.device.type == "cuda" and self.device.index is not None:
            torch.cuda.set_device(self.device)
        # 引擎执行流：forward / 采样 / CUDA Graph replay 都在这个 stream 上执行
        self.stream: torch.cuda.Stream | None = None
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self.stream = torch.cuda.Stream(device=self.device)
        self.dtype = dtype
        self.model = model
        self.model_config = model_config
        self.page_size = page_size
        self.max_running_req = max_running_req
        self.num_pages = num_pages
        self.max_seq_len = min(
            max_seq_len or model_config.rotary_config.max_position,
            num_pages * page_size,
        )
        aligned_max_seq_len = _align_up(self.max_seq_len, 32)

        self.ctx = Context(page_size=page_size)
        self.kv_cache = create_kvcache_pool(
            model_config,
            num_pages=num_pages,
            page_size=page_size,
            dtype=dtype,
            device=self.device,
        )
        # +1 行 dummy 请求；dummy 页从 num_pages * page_size 开始
        self.page_table = torch.zeros(
            (max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )
        self.page_table[max_running_req].fill_(num_pages * page_size)

        self.ctx.page_table = self.page_table
        self.ctx.kv_cache = self.kv_cache
        # 先注册全局 Context：fi 后端在 __init__ 中读取 kv_cache / page_size
        set_global_ctx(self.ctx, force=True)
        if attn_backend is None:
            self.ctx.attn_backend = create_attention_backend("torch", model_config)
        elif isinstance(attn_backend, str):
            self.ctx.attn_backend = create_attention_backend(attn_backend, model_config)
        else:
            self.ctx.attn_backend = attn_backend
        self.attn_backend = self.ctx.attn_backend
        self.sampler = sampler or Sampler(self.device, model_config.vocab_size)

        # dummy 请求使用页表最后一行（指向 dummy page），供 CUDA Graph 填充 batch
        self.dummy_req = Req(
            input_ids=torch.zeros(1, dtype=torch.long),
            table_idx=max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=SamplingParams(max_tokens=1, ignore_eos=True),
            cache_handle=NaiveCacheHandle(),
        )
        free_memory = get_free_memory(self.device) if self.device.type == "cuda" else 0
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
            max_seq_len=aligned_max_seq_len,
            vocab_size=model_config.vocab_size,
            dummy_req=self.dummy_req,
        )

    def cuda_graph_info(self) -> dict[str, Any]:
        runner = self.graph_runner
        if runner.max_graph_bs == 0:
            return {
                "enabled": False,
                "captured_batch_sizes": [],
                "max_capture_batch_size": None,
            }
        return {
            "enabled": True,
            "captured_batch_sizes": sorted(runner.graph_map),
            "max_capture_batch_size": runner.max_graph_bs,
        }

    def forward_logits(self, batch: Batch) -> torch.Tensor:
        """执行一次模型 forward，返回扁平 token 的 logits [T, vocab]。"""
        with self.ctx.forward_batch(batch):  # batch挂到全局context
            return self.model.forward()

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs | None = None) -> ForwardOutput:
        with self.ctx.forward_batch(batch):
            if self.graph_runner.can_use_cuda_graph(batch):
                last_logits = self.graph_runner.replay(batch)
            else:
                logits = self.model.forward()
                metadata = batch.attn_metadata
                assert metadata is not None, "attention metadata is not prepared"
                last_logits = logits[metadata.get_last_indices(batch.size)]
        # 与参考实现一致：forward 完成后推进请求状态机
        for req in batch.reqs:
            req.complete_one()
        next_tokens_gpu = self.sampler.sample(last_logits, args)

        # 异步拷回 pinned host buffer；调度器在处理结果前同步 event
        copy_done_event: torch.cuda.Event | None = None
        if self.device.type == "cuda":
            next_tokens_cpu = torch.empty_like(next_tokens_gpu, device="cpu", pin_memory=True)
            next_tokens_cpu.copy_(next_tokens_gpu, non_blocking=True)
            # event 必须与记录它的 stream 同设备
            with torch.cuda.device(self.device):
                copy_done_event = torch.cuda.Event()
            # 必须记录在引擎实际设备的 stream 上：不带参数会落到 current_device
            # （默认 0 号卡），既等错设备，也可能在 0 号卡已满时初始化其 context 触发 OOM
            copy_done_event.record(torch.cuda.current_stream(self.device))
        else:
            next_tokens_cpu = next_tokens_gpu.cpu()
        return ForwardOutput(
            next_tokens_gpu=next_tokens_gpu,
            next_tokens_cpu=next_tokens_cpu,
            logits=last_logits,
            copy_done_event=copy_done_event,
        )

    def per_page_bytes(self) -> int:
        config = self.model_config
        return (
            2
            * config.num_layers
            * config.num_kv_heads
            * config.head_dim
            * self.page_size
            * self.dtype.itemsize
        )

    def destroy_cuda_graphs(self) -> None:
        self.graph_runner.destroy_cuda_graphs()

    @classmethod
    def num_pages_for(
        cls,
        model_config: ModelConfig,
        *,
        free_bytes: int,
        page_size: int,
        dtype: torch.dtype,
        memory_ratio: float = 0.9,
    ) -> int:
        per_page = (
            2
            * model_config.num_layers
            * model_config.num_kv_heads
            * model_config.head_dim
            * page_size
            * dtype.itemsize
        )
        return max(int(free_bytes * memory_ratio) // per_page, 1)
