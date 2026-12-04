"""attention 后端的通用数据结构。"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class BaseCaptureData:
    """CUDA Graph 捕获后复用的静态 buffer（阶段 8 使用）。

    decode 阶段每个请求的 Q 长度恒为 1，因此 ``cu_seqlens_q`` 固定为
    ``[0, 1, ..., bs]``；其余字段在 replay 前由真实 batch 覆盖。
    """

    seq_lens: torch.Tensor
    positions: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cu_seqlens_q: torch.Tensor
    page_table: torch.Tensor

    @classmethod
    def create(
        cls, max_bs: int, max_seq_len: int, device: torch.device, **kwargs
    ) -> BaseCaptureData:
        return cls(
            seq_lens=torch.ones((max_bs,), dtype=torch.int32, device=device),
            positions=torch.zeros((max_bs,), dtype=torch.int32, device=device),
            cu_seqlens_k=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            cu_seqlens_q=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            page_table=torch.zeros((max_bs, max_seq_len), dtype=torch.int32, device=device),
            **kwargs,
        )
