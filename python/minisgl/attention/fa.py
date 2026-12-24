"""FlashAttention 后端：基于 ``sgl_kernel.flash_attn`` 的 varlen + paged KV。

调度器页表始终按 page_size=1 记录原始 token 槽位；这里在边界处按 ``page_size``
步长取每页起始槽位，再整除得到 FlashAttention 需要的页号表。``cu_seqlens_q``
按 Q token 数累加，``cu_seqlens_k`` / ``cache_seqlens`` 按 K 的 token 数记录；
本轮 K/V 先由 ``store_kv`` 写入缓存，attention kernel 再读取完整历史。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from minisgl.core import Batch, get_global_ctx
from minisgl.utils import is_sm100_supported

from .base import BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass
class FACaptureData(BaseCaptureData):
    pass


@dataclass
class FAMetadata(BaseAttnMetadata):
    # fmt: off
    cu_seqlens_q:  torch.Tensor  # on gpu，Q token 数前缀和
    cu_seqlens_k:  torch.Tensor  # on gpu，K token 数前缀和
    cache_seqlens: torch.Tensor  # on gpu，每请求 K 的 token 长度
    max_seqlen_q:  int
    max_seqlen_k:  int
    page_table:    torch.Tensor  # on gpu，[bs, max_num_pages] 页号
    # fmt: on

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q[1 : 1 + bs] - 1


def _pinned_int32(values: list[int]) -> torch.Tensor:
    """pinned host 张量，供异步 H2D 拷贝。"""
    return torch.tensor(values, device="cpu", dtype=torch.int32, pin_memory=True)


def _page_table_to_pages(
    page_table: torch.Tensor,
    table_indices: list[int],
    max_seqlen_k: int,
    page_size: int,
) -> torch.Tensor:
    """把 token 级页表换算成 [bs, max_num_pages] 的物理页号表。

    ``torch.stack`` 会复制切片，因此这里可以安全地原地整除。
    """
    pages = torch.stack(
        [page_table[table_idx, :max_seqlen_k:page_size] for table_idx in table_indices]
    )
    if page_size > 1:
        pages = pages.div(page_size, rounding_mode="floor")
    return pages


class FlashAttentionBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        ctx = get_global_ctx()
        self.config = config
        self.kvcache = ctx.kv_cache
        self.page_size = ctx.page_size
        self.scale = config.head_dim**-0.5
        # sm100 走 FA4，其余走 FA3（sgl_kernel 的 FA3 构建同时覆盖 sm80/sm90）
        self.version = 4 if is_sm100_supported() else 3

        # CUDA Graph 相关状态（阶段 8 使用）
        self.capture: FACaptureData | None = None
        self.max_graph_bs = 0
        self.capture_bs: list[int] = []

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        metadata = batch.attn_metadata
        assert isinstance(metadata, FAMetadata), "metadata is not prepared for FlashAttention"
        # 先写 KV 再读，decode 的自注意力必须包含当前 token
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        return _flash_attn_with_kvcache(
            q=q,
            k_cache=self.kvcache.k_cache(layer_id),
            v_cache=self.kvcache.v_cache(layer_id),
            page_table=metadata.page_table,
            cache_seqlens=metadata.cache_seqlens,
            cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k=metadata.cu_seqlens_k,
            max_seqlen_q=metadata.max_seqlen_q,
            softmax_scale=self.scale,
            version=self.version,
        )

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        padded_size = len(reqs)
        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        max_seqlen_q = max(seqlens_q)
        max_seqlen_k = max(seqlens_k)
        device = self.kvcache.device

        cache_seqlens = _pinned_int32(seqlens_k).to(device, non_blocking=True)
        # 前缀和 [0, s0, s0+s1, ...]
        cu_seqlens_k = _pinned_int32([0, *seqlens_k]).cumsum_(dim=0)
        cu_seqlens_k = cu_seqlens_k.to(device, non_blocking=True)

        if max_seqlen_q == 1:
            # decode：每个请求 Q 长度恒为 1
            cu_seqlens_q = torch.arange(0, padded_size + 1, device=device, dtype=torch.int32)
        elif all(cached_len == 0 for cached_len in cached_lens):
            # 无缓存命中的 prefill：Q 长度 = K 长度
            cu_seqlens_q = cu_seqlens_k
        else:
            # 部分命中的 extend prefill：Q 比 K 短，需要单独的 indptr
            cu_seqlens_q = _pinned_int32([0, *seqlens_q]).cumsum_(dim=0)
            cu_seqlens_q = cu_seqlens_q.to(device, non_blocking=True)

        page_table = _page_table_to_pages(
            get_global_ctx().page_table,
            [req.table_idx for req in reqs],
            max_seqlen_k,
            self.page_size,
        )

        batch.attn_metadata = FAMetadata(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            cache_seqlens=cache_seqlens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            page_table=page_table.to(torch.int32),
        )

    @property
    def supports_cuda_graph(self) -> bool:
        return True

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int]) -> None:
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        # 页数向上取整，避免 max_seq_len 不是 page_size 整数倍时少一页
        max_pages = (max_seq_len + self.page_size - 1) // self.page_size
        capture = cast(
            FACaptureData,
            FACaptureData.create(max_bs, max_pages, self.kvcache.device),
        )
        self.max_graph_bs = max_bs
        self.capture = capture
        self.capture_bs = sorted(bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        bs = batch.size
        assert bs in self.capture_bs and self.capture is not None
        capture = self.capture
        batch.attn_metadata = FAMetadata(
            cu_seqlens_q=capture.cu_seqlens_q[: bs + 1],
            cu_seqlens_k=capture.cu_seqlens_k[: bs + 1],
            cache_seqlens=capture.seq_lens[:bs],
            max_seqlen_q=1,  # 只捕获 decode
            max_seqlen_k=capture.page_table.size(1) * self.page_size,
            page_table=capture.page_table[:bs],
        )

    def prepare_for_replay(self, batch: Batch) -> None:
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FAMetadata)
        assert self.capture is not None and bs in self.capture_bs
        # decode 的 cu_seqlens_q 恒为 [0, 1, ..., bs]，无需回填
        table_len = metadata.page_table.size(1)
        self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)
        self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)
        self.capture.page_table[:bs, :table_len].copy_(metadata.page_table)


def _flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    version: int,
) -> torch.Tensor:
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
    except ImportError as e:
        raise ImportError(
            "sgl_kernel.flash_attn is not found. Install it with `pip install sgl-kernel`.\n"
            "If it is installed, try `apt update && apt install libnuma1`."
        ) from e

    # KV 已由 store_kv 写入缓存，这里只传 Q；cu_seqlens_k_new 告知 kernel
    # 每个请求在缓存中的 K 总长度。
    return cast(
        torch.Tensor,
        flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            softmax_scale=softmax_scale,
            causal=True,
            ver=version,
        ),
    )
