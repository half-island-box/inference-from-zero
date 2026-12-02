"""阶段 6：TokenizeManager 的 raw prompt 与 chat template 路径。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.message import TokenizeMsg  # noqa: E402
from minisgl.tokenizer.tokenize import TokenizeManager  # noqa: E402


class FakeTokenizer:
    def __init__(self) -> None:
        self.chat_calls: list[list[dict[str, str]]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        self.chat_calls.append(messages)
        return "".join(f"<{msg['role']}>{msg['content']}" for msg in messages) + "<assistant>"

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_tensors: str | None = None,
    ) -> torch.Tensor:
        assert add_special_tokens is False
        assert return_tensors == "pt"
        return torch.tensor([[ord(char) % 1000 for char in text]], dtype=torch.long)


def test_raw_prompt_is_encoded() -> None:
    manager = TokenizeManager(FakeTokenizer())
    [ids] = manager.tokenize([TokenizeMsg(0, "abc", SamplingParams())])
    assert ids.dtype == torch.int32
    assert ids.tolist() == [97, 98, 99]


def test_chat_template_is_applied() -> None:
    tokenizer = FakeTokenizer()
    manager = TokenizeManager(tokenizer)
    messages = [{"role": "user", "content": "hi"}]
    [ids] = manager.tokenize([TokenizeMsg(0, messages, SamplingParams())])
    assert tokenizer.chat_calls == [messages]
    assert ids.tolist() == [ord(char) % 1000 for char in "<user>hi<assistant>"]
