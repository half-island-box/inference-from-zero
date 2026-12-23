"""Scheduler ↔ Detokenizer 以及 API → Tokenizer 的消息。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from minisgl.core import SamplingParams

# ExitMsg 也会从 frontend 发往 tokenizer，注册到本模块的 globals() 供解码
from .backend import ExitMsg  # noqa: F401


@dataclass
class BaseTokenizerMsg:
    @staticmethod
    def encoder(msg: BaseTokenizerMsg) -> dict[str, Any]:
        from .utils import serialize_type

        return serialize_type(msg)

    @staticmethod
    def decoder(data: dict[str, Any]) -> BaseTokenizerMsg:
        from .utils import deserialize_type

        return cast(BaseTokenizerMsg, deserialize_type(globals(), data))


@dataclass
class BatchTokenizerMsg(BaseTokenizerMsg):
    data: list[BaseTokenizerMsg]


@dataclass
class DetokenizeMsg(BaseTokenizerMsg):
    uid: int
    next_token: int
    finished: bool
    # True 表示这个 token 只用于结束（EOS / 被中止），不要输出到文本
    skip_token: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class TokenizeMsg(BaseTokenizerMsg):
    """``text`` 为字符串时按 raw prompt 编码，为消息列表时套 chat template。"""

    uid: int
    text: str | list[dict[str, str]]
    sampling_params: SamplingParams


@dataclass
class AbortMsg(BaseTokenizerMsg):
    uid: int


@dataclass
class ProfileMsg(BaseTokenizerMsg):
    """前端 -> tokenizer -> scheduler 的 profiler 控制消息。"""

    action: str
    trace_dir: str | None = None
