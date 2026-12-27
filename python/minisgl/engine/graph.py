"""CUDA Graph：为 decode 捕获静态计算图，replay 时消除逐 kernel launch 开销。"""

from __future__ import annotations

import gc
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from minisgl.core import Batch, Req, get_global_ctx
from minisgl.utils import init_logger

if TYPE_CHECKING:
    from minisgl.attention import BaseAttnBackend
    from minisgl.models import BaseLLMModel

logger = init_logger(__name__)

_GRAPH_LOGITS_DTYPE = torch.float32


@dataclass
class GraphCaptureBuffer:
    """捕获 / replay 共用的静态输入输出缓冲区（地址固定）。"""

    input_ids: torch.Tensor
    out_loc: torch.Tensor
    positions: torch.Tensor
    logits: torch.Tensor  # 预分配的显存区域，replay时放到这个地址

    @classmethod
    def init(cls, bs: int, vocab_size: int, device: torch.device) -> GraphCaptureBuffer:
        return cls(
            input_ids=torch.zeros(bs, dtype=torch.long, device=device),
            out_loc=torch.zeros(bs, dtype=torch.long, device=device),
            positions=torch.zeros(bs, dtype=torch.long, device=device),
            logits=torch.empty(bs, vocab_size, dtype=_GRAPH_LOGITS_DTYPE, device=device),
        )

    def set_batch(self, batch: Batch) -> None:
        """捕获时让 batch 直接引用静态缓冲区的切片。"""
        _slice = slice(batch.padded_size)
        batch.input_ids = self.input_ids[_slice]
        batch.out_loc = self.out_loc[_slice]
        batch.positions = self.positions[_slice]

    def copy_from(self, batch: Batch) -> None:
        """replay 前把真实 batch 的输入拷进静态缓冲区。"""
        _slice = slice(batch.padded_size)
        self.input_ids[_slice].copy_(batch.input_ids)
        self.out_loc[_slice].copy_(batch.out_loc)
        self.positions[_slice].copy_(batch.positions)


def _normalize_cuda_graph_bs(cuda_graph_bs: Sequence[int]) -> list[int]:
    values = sorted({int(size) for size in cuda_graph_bs})
    if not values:
        raise ValueError("cuda_graph_bs must not be empty")
    if values[0] < 1:
        raise ValueError(f"cuda_graph_bs must be positive, got {values}")
    return values


def _determine_cuda_graph_bs(
    cuda_graph_bs: Sequence[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
) -> list[int]:
    if cuda_graph_max_bs is not None and cuda_graph_max_bs < 0:
        raise ValueError(f"cuda_graph_max_bs must be >= 0, got {cuda_graph_max_bs}")
    if cuda_graph_bs is not None:
        return _normalize_cuda_graph_bs(cuda_graph_bs)
    if cuda_graph_max_bs is None:
        # 未指定最大 batch 时按显存自适应（对齐参考实现的 H200 / 其他阈值）
        cuda_graph_max_bs = 256 if free_memory / (1 << 30) > 80 else 160
    if cuda_graph_max_bs == 0:
        return []
    buckets = [1, 2, 4, *range(8, cuda_graph_max_bs + 1, 8)]
    return [size for size in buckets if size <= cuda_graph_max_bs]


def mem_gb(size: int) -> str:
    return f"{size / (1024**3):.2f} GiB"


def get_free_memory(device: torch.device) -> int:
    return int(torch.cuda.mem_get_info(device)[0])


def validate_cuda_graph_support(
    device: torch.device,
    attn_backend: BaseAttnBackend,
    bs_list: Sequence[int],
) -> None:
    if not bs_list:
        return
    if device.type != "cuda":
        raise ValueError(f"CUDA Graph requires a CUDA device, got {device}")
    if not getattr(attn_backend, "supports_cuda_graph", False):
        name = type(attn_backend).__name__
        raise ValueError(
            f"CUDA Graph is not supported by attention backend {name}; "
            "use 'fi' or 'fa' (or a hybrid backend whose decode backend supports capture)"
        )


class GraphRunner:
    """负责捕获和维护decode阶段的cuda graph，
    并提供 replay 接口以消除逐 kernel launch 开销。
    """

    def __init__(
        self,
        stream: torch.cuda.Stream | None,
        device: torch.device,
        model: BaseLLMModel,
        attn_backend: BaseAttnBackend,
        cuda_graph_bs: Sequence[int] | None,
        cuda_graph_max_bs: int | None,
        free_memory: int,
        max_seq_len: int,
        vocab_size: int,
        dummy_req: Req,
    ) -> None:
        graph_bs_list = _determine_cuda_graph_bs(
            cuda_graph_bs=cuda_graph_bs,
            cuda_graph_max_bs=cuda_graph_max_bs,
            free_memory=free_memory,
        )
        self.attn_backend = attn_backend
        self.max_graph_bs = max(graph_bs_list) if graph_bs_list else 0
        self.graph_bs_list = graph_bs_list
        self.dummy_req = dummy_req
        self.device = device
        self.stream = stream
        self.graph_map: dict[int, torch.cuda.CUDAGraph] = {}
        self.buffer: GraphCaptureBuffer | None = None
        self.capture_memory_bytes: int | None = None

        validate_cuda_graph_support(device, attn_backend, graph_bs_list)
        if self.max_graph_bs == 0:
            logger.info("CUDA graph is disabled.")
            return
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=device)
        self._capture_graphs(max_seq_len, vocab_size, model)

    def _capture_graphs(self, max_seq_len: int, vocab_size: int, model: BaseLLMModel) -> None:
        assert self.stream is not None
        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        free_before = get_free_memory(self.device)
        logger.info(
            "Capturing CUDA graphs: bs=%s, free memory before capture=%s",
            self.graph_bs_list,
            mem_gb(free_before),
        )
        self.buffer = GraphCaptureBuffer.init(self.max_graph_bs, vocab_size, self.device)
        # dummy 请求固定读写 dummy page（页表最后一行指向 num_pages 页），避免污染真实 KV
        dummy_slot = int(get_global_ctx().page_table[self.dummy_req.table_idx, 0].item())
        self.buffer.out_loc.fill_(dummy_slot)

        pool = None
        with torch.cuda.stream(self.stream):
            for bs in sorted(self.graph_bs_list, reverse=True):
                # 第一个捕获的图会建立显存池，后续图复用该池； -> bs从大到小捕获
                graph = torch.cuda.CUDAGraph()
                batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")
                batch.padded_reqs = batch.reqs
                self.attn_backend.prepare_for_capture(batch)
                self.buffer.set_batch(batch)
                with get_global_ctx().forward_batch(batch):
                    # warmup 一次，避免把 cudnn / attention 的 workspace 分配捕获进图
                    self.buffer.logits[:bs] = model.forward()
                    with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                        self.buffer.logits[:bs] = model.forward()
                if pool is None:
                    pool = graph.pool()
                self.graph_map[bs] = graph

        free_after = get_free_memory(self.device)
        self.capture_memory_bytes = max(free_before - free_after, 0)
        logger.info(
            "CUDA graph capture done: captured=%s, free memory after capture=%s",
            sorted(self.graph_map),
            mem_gb(free_after),
        )

    def can_use_cuda_graph(self, batch: Batch) -> bool:
        return self.max_graph_bs > 0 and batch.is_decode and batch.size <= self.max_graph_bs

    def pad_batch(self, batch: Batch) -> None:
        padded_size = (
            next(size for size in self.graph_bs_list if size >= batch.size)
            if self.can_use_cuda_graph(batch)
            else batch.size
        )
        batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)

    def replay(self, batch: Batch) -> torch.Tensor:
        assert self.can_use_cuda_graph(batch), "batch cannot use CUDA graph"
        assert self.buffer is not None
        self.buffer.copy_from(batch)
        graph = self.graph_map[batch.padded_size]
        self.attn_backend.prepare_for_replay(batch)
        graph.replay()
        return self.buffer.logits[: batch.size]

    def destroy_cuda_graphs(self) -> None:
        self.graph_map.clear()
        gc.collect()
