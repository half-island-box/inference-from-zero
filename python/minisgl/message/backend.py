"""Tokenizer ↔ Scheduler 的消息。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch

from minisgl.core import SamplingParams


@dataclass
class BaseBackendMsg:
    @staticmethod
    def encoder(msg: BaseBackendMsg) -> dict[str, Any]:
        from .utils import serialize_type

        return serialize_type(msg)

    @staticmethod
    def decoder(data: dict[str, Any]) -> BaseBackendMsg:
        from .utils import deserialize_type

        return cast(BaseBackendMsg, deserialize_type(globals(), data))


@dataclass
class BatchBackendMsg(BaseBackendMsg):
    data: list[BaseBackendMsg]


@dataclass
class ExitMsg(BaseBackendMsg):
    pass


@dataclass
class UserMsg(BaseBackendMsg):
    uid: int
    input_ids: torch.Tensor  # CPU 一维 int32
    sampling_params: SamplingParams


@dataclass
class AbortBackendMsg(BaseBackendMsg):
    uid: int


@dataclass
class ProfileBackendMsg(BaseBackendMsg):
    """前端触发调度器 profiler 启停（trace 由 scheduler 进程导出）。"""

    action: str
    trace_dir: str | None = None
