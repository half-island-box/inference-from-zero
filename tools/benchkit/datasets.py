"""压测负载构造：合成 prompt 与请求体（纯标准库，可在无 aiohttp 环境导入）。"""

from __future__ import annotations

from typing import Any

_PROMPT_UNIT = "The quick brown fox jumps over the lazy dog. "


def make_prompt(input_len: int) -> str:
    repeat = max(1, input_len // 10)
    return _PROMPT_UNIT * repeat


def build_chat_payload(
    model: str,
    prompt: str,
    output_len: int,
    *,
    stream: bool = True,
    ignore_eos: bool = True,
    temperature: float = 0.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_len,
        "stream": stream,
        "temperature": temperature,
        "ignore_eos": ignore_eos,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return payload
