"""FlashInfer attention 后端：prefill / decode 的 plan + run。

支持 ``page_size`` ∈ {1, 16, 32, 64, 128}。调度器页表按 page_size=1 记录原始 token
槽位，这里在边界处换算：按 ``page_size`` 步长取每页起始槽位并除以 ``page_size``
得到页号，同时逐请求计算 ``paged_kv_indptr``（页数前缀和）与 ``last_page_len``。
``plan`` 在 CPU 侧准备 metadata（部分使用 pinned buffer 异步 H2D），``run`` 执行 kernel。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from typing import TYPE_CHECKING, cast

import torch

from minisgl.core import Batch, get_global_ctx
from minisgl.env import ENV
from minisgl.utils import init_logger

from .base import BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from flashinfer import (
        BatchDecodeWithPagedKVCacheWrapper,
        BatchPrefillWithPagedKVCacheWrapper,
        CUDAGraphBatchDecodeWithPagedKVCacheWrapper,
    )

    from minisgl.models import ModelConfig

logger = init_logger(__name__)

# FlashInfer FA2 的动态页大小可以支持这些值；页越大页表越短、plan 开销越小
SUPPORTED_PAGE_SIZES = (1, 16, 32, 64, 128)


def _cumsum0(values: list[int]) -> list[int]:
    return [0, *accumulate(values)]


def _num_pages(seq_len: int, page_size: int) -> int:
    return (seq_len + page_size - 1) // page_size


def _last_page_len(seq_len: int, page_size: int) -> int:
    # 1..page_size，与 FlashInfer 的约束一致
    return (seq_len - 1) % page_size + 1


# pagetable一行代表一个req
# 处理方式：每页的起始token映射到页号，页号=起始token/页大小
def _page_indices(
    page_table: torch.Tensor,
    table_indices: list[int],
    seqlens_k: list[int],
    max_seqlen_k: int,
    page_size: int,
) -> torch.Tensor:
    """把 token 级页表换算成 ragged 页号。

    调度器页表存原始 token 槽位；每页起始槽位是 ``page_idx * page_size``，因此按
    ``page_size`` 步长取值再整除即得到物理页号。``torch.stack`` 会复制，不会写回。
    """
    page_starts = torch.stack(
        [page_table[table_idx, :max_seqlen_k:page_size] for table_idx in table_indices]
    )
    if page_size > 1:
        page_starts = page_starts.div(page_size, rounding_mode="floor")
    num_pages = [_num_pages(seq_len, page_size) for seq_len in seqlens_k]
    return torch.cat([page_starts[i, : num_pages[i]] for i in range(len(table_indices))])


@dataclass
class FICaptureData(BaseCaptureData):
    last_page_len: torch.Tensor | None = None

    @property
    def indices(self) -> torch.Tensor:
        return self.page_table


@dataclass
class FIMetadata(BaseAttnMetadata):
    # fmt: off
    cu_seqlens_q_cpu:   torch.Tensor  # on cpu，Q token 数前缀和
    cu_seqlens_k_cpu:   torch.Tensor  # on cpu，K 页数前缀和
    cu_seqlens_q_gpu:   torch.Tensor  # on gpu
    indices:            torch.Tensor  # on gpu，页号（ragged）
    last_page_len_cpu:  torch.Tensor  # on cpu，每请求最后一页的有效 token 数
    num_qo_heads:       int
    num_kv_heads:       int
    head_dim:           int
    page_size:          int
    pos_encoding_mode:  str
    seq_lens_cpu:       torch.Tensor  # on cpu，每请求 K 的 token 长度
    dtype:              torch.dtype
    wrapper:            BatchPrefillWithPagedKVCacheWrapper | BatchDecodeWithPagedKVCacheWrapper
    initialized:        bool = False
    # fmt: on

    def __post_init__(self) -> None:
        assert self.page_size >= 1, "page_size must be positive"
        assert (
            self.cu_seqlens_k_cpu.is_cpu
            and self.cu_seqlens_q_cpu.is_cpu
            and self.cu_seqlens_q_gpu.is_cuda
            and self.indices.is_cuda
            and self.last_page_len_cpu.is_cpu
            and self.seq_lens_cpu.is_cpu
        )

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q_gpu[1 : 1 + bs] - 1


class FlashInferBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig) -> None:
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
        )

        # 从上下文拿到配置的page_size, 确定是否支持
        ctx = get_global_ctx()
        if ctx.page_size not in SUPPORTED_PAGE_SIZES:
            raise ValueError(
                f"FlashInfer backend supports page_size={SUPPORTED_PAGE_SIZES}, "
                f"got {ctx.page_size}."
            )

        self.config = config
        self.kvcache = ctx.kv_cache
        self.device = self.kvcache.device
        self.page_size = ctx.page_size
        self.float_workspace_buffer = torch.empty(
            128 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            backend="fa2",  # flashinfer fa3 在该场景下更慢，统一用 fa2
        )
        self.decode_wrappers = BatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            use_tensor_cores=self.use_tensor_cores,
            kv_layout="NHD",
            backend="fa2",
        )
        # 复用 prefill wrapper 的 int workspace，避免重复分配
        self.int_workspace_buffer = self.prefill_wrapper._int_workspace_buffer  # type: ignore[attr-defined]
        self.decode_wrappers._int_workspace_buffer = self.int_workspace_buffer  # type: ignore[attr-defined]

        self.qo_head_local = config.num_qo_heads
        self.kv_head_local = config.num_kv_heads

        # CUDA Graph 相关状态（阶段 8 使用）
        # 按batch_size缓存不同的graph wrapper，避免每次plan都重新创建wrapper
        self.capture_bs: list[int] = []
        self.max_graph_bs = 0
        self.graph_wrappers: dict[int, CUDAGraphBatchDecodeWithPagedKVCacheWrapper] = {}
        self.capture: FICaptureData | None = None
        # event 必须创建在 KV cache 所在设备上，record 时也用该设备的 stream
        with torch.cuda.device(self.device):
            self.last_event = torch.cuda.Event()
        self.last_event.record(torch.cuda.current_stream(self.device))

    def _initialize_metadata_once(self, metadata: FIMetadata) -> None:
        if metadata.initialized:
            return

        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        metadata.initialized = True
        # FlashInfer plan 会复用 pinned host staging buffer 并异步 H2D；
        # 下一次 plan 改写该 buffer 前必须先等上一次拷贝完成。
        self.last_event.synchronize()
        if isinstance(metadata.wrapper, BatchDecodeWithPagedKVCacheWrapper):
            metadata.wrapper.plan(
                indptr=metadata.cu_seqlens_k_cpu,
                indices=metadata.indices,
                last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu,
                data_type=metadata.dtype,
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
            )
        else:
            metadata.wrapper.plan(
                qo_indptr=metadata.cu_seqlens_q_cpu,
                paged_kv_indptr=metadata.cu_seqlens_k_cpu,
                paged_kv_indices=metadata.indices,
                paged_kv_last_page_len=metadata.last_page_len_cpu,
                num_qo_heads=metadata.num_qo_heads,
                num_kv_heads=metadata.num_kv_heads,
                head_dim_qk=metadata.head_dim,
                page_size=metadata.page_size,
                pos_encoding_mode=metadata.pos_encoding_mode,
                seq_lens=metadata.seq_lens_cpu,
                q_data_type=metadata.dtype,
                kv_data_type=metadata.dtype,
                non_blocking=True,
                causal=True,
            )
        self.last_event.record(torch.cuda.current_stream(self.device))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata), "metadata is not prepared for FlashInfer"
        self._initialize_metadata_once(metadata)
        # 先写 KV 再读，decode 的自注意力必须包含当前 token
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        # NHD: [num_pages, page_size, num_kv_heads, head_dim]
        kv_cache = (self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id))
        return cast(torch.Tensor, metadata.wrapper.run(q=q, paged_kv_cache=kv_cache))

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        page_size = self.page_size

        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        num_pages = [_num_pages(seq_len, page_size) for seq_len in seqlens_k]
        max_seqlen_k = max(seqlens_k)

        seq_len_cpu = torch.tensor(seqlens_k, device="cpu", dtype=torch.int32, pin_memory=True)
        # Q 不参与分页：indptr 直接按请求 Q 长度累加
        cu_seqlens_q_cpu = torch.tensor(
            _cumsum0(seqlens_q), device="cpu", dtype=torch.int32, pin_memory=True
        )
        # K 的 indptr 以页为单位：decode 时每请求 1 页，prefill/extend 按 ceil(len/P)
        cu_seqlens_k_cpu = torch.tensor(
            _cumsum0(num_pages), device="cpu", dtype=torch.int32, pin_memory=True
        )
        last_page_len_cpu = torch.tensor(
            [_last_page_len(seq_len, page_size) for seq_len in seqlens_k],
            device="cpu",
            dtype=torch.int32,
            pin_memory=True,
        )

        # 页表按 page_size=1 记录原始 token 槽位；每页起始槽位 = page_idx * page_size
        page_table = get_global_ctx().page_table
        indices = _page_indices(
            page_table,
            [req.table_idx for req in reqs],
            seqlens_k,
            max_seqlen_k,
            page_size,
        )

        batch.attn_metadata = FIMetadata(
            cu_seqlens_q_cpu=cu_seqlens_q_cpu,
            cu_seqlens_k_cpu=cu_seqlens_k_cpu,
            cu_seqlens_q_gpu=cu_seqlens_q_cpu.to(self.device, non_blocking=True),
            indices=indices.to(torch.int32),
            last_page_len_cpu=last_page_len_cpu,
            num_qo_heads=self.qo_head_local,
            num_kv_heads=self.kv_head_local,
            head_dim=self.config.head_dim,
            page_size=page_size,
            pos_encoding_mode="NONE",
            seq_lens_cpu=seq_len_cpu,
            dtype=self.kvcache.dtype,
            wrapper=self.decode_wrappers if batch.is_decode else self.prefill_wrapper,
        )

    @property
    def supports_cuda_graph(self) -> bool:
        return True

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int]) -> None:
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        max_pages = _num_pages(max_seq_len, self.page_size)
        capture = cast(
            FICaptureData,
            FICaptureData.create(
                max_bs,
                max_pages,
                self.kvcache.device,
                last_page_len=torch.ones(max_bs, dtype=torch.int32, device=self.kvcache.device),
            ),
        )
        capture.page_table = capture.page_table.view(-1)  # 1D ragged indices
        self.max_graph_bs = max_bs
        self.capture = capture
        self.capture_bs = sorted(bs_list)

    @cached_property
    def use_tensor_cores(self) -> bool:
        override = ENV.FLASHINFER_USE_TENSOR_CORES
        if override is not None:
            logger.warning(f"Overriding FlashInfer tensor core usage to {override}")
            return override
        gqa = self.config.num_qo_heads // self.config.num_kv_heads
        return gqa >= 4

    def prepare_for_capture(self, batch: Batch) -> None:
        from flashinfer import CUDAGraphBatchDecodeWithPagedKVCacheWrapper

        bs = batch.size
        assert bs in self.capture_bs and bs not in self.graph_wrappers and self.capture
        capture = self.capture
        assert capture.last_page_len is not None
        self.graph_wrappers[bs] = CUDAGraphBatchDecodeWithPagedKVCacheWrapper(
            self.float_workspace_buffer,
            kv_layout="NHD",
            use_tensor_cores=self.use_tensor_cores,
            indptr_buffer=capture.cu_seqlens_k[: bs + 1],
            indices_buffer=capture.indices,
            last_page_len_buffer=capture.last_page_len[:bs],
        )
        self.graph_wrappers[bs]._backend = "fa2"  # type: ignore[attr-defined]
        self.graph_wrappers[bs]._int_workspace_buffer = self.int_workspace_buffer  # type: ignore[attr-defined]
        self.prepare_metadata(batch)
        metadata = batch.attn_metadata
        assert isinstance(metadata, FIMetadata)
        metadata.wrapper = self.graph_wrappers[bs]
        self._initialize_metadata_once(metadata)

    def prepare_for_replay(self, batch: Batch) -> None:
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FIMetadata) and not metadata.initialized
        assert self.capture is not None and bs in self.capture_bs
        metadata.wrapper = self.graph_wrappers[bs]
        self._initialize_metadata_once(metadata)
