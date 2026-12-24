"""API Server ↔ Tokenizer 的消息。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast


@dataclass
class BaseFrontendMsg:
    @staticmethod
    def encoder(msg: BaseFrontendMsg) -> dict[str, Any]:
        from .utils import serialize_type

        return serialize_type(msg)

    @staticmethod
    def decoder(data: dict[str, Any]) -> BaseFrontendMsg:
        from .utils import deserialize_type

        return cast(BaseFrontendMsg, deserialize_type(globals(), data))


@dataclass
class BatchFrontendMsg(BaseFrontendMsg):
    data: list[BaseFrontendMsg]


@dataclass
class UserReply(BaseFrontendMsg):
    uid: int
    incremental_output: str
    finished: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
