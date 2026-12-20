"""P3：文本 / token / tokenizer 精确长度 prompt 构造（CPU）。"""

from __future__ import annotations

import pytest

from tools.benchkit import datasets


class CharTokenizer:
    vocab_size = 64

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):  # type: ignore[no-untyped-def]
        assert tokenize is False
        assert add_generation_prompt is True
        return "<" + messages[0]["content"] + ">"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        return [ord(ch) - 33 for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(i + 33) for i in ids)


def test_make_text_prompts_shared_prefix_and_seed() -> None:
    prompts = datasets.make_text_prompts(12, 3, shared_prefix=6, seed=7)
    assert len(prompts) == 3
    words = [prompt.split() for prompt in prompts]
    assert all(len(item) == 12 for item in words)
    prefixes = [tuple(item[:6]) for item in words]
    assert len(set(prefixes)) == 1
    assert len({tuple(item) for item in words}) == 3
    assert prompts == datasets.make_text_prompts(12, 3, shared_prefix=6, seed=7)
    assert prompts != datasets.make_text_prompts(12, 3, shared_prefix=6, seed=8)

    with pytest.raises(ValueError):
        datasets.make_text_prompts(4, 1, shared_prefix=5)
    with pytest.raises(ValueError):
        datasets.make_text_prompts(0, 1)


def test_make_token_prompts_exact_length_and_prefix() -> None:
    prompts = datasets.make_token_prompts(10, 3, vocab_size=64, shared_prefix=4, seed=1)
    assert len(prompts) == 3
    assert all(len(ids) == 10 for ids in prompts)
    assert len({tuple(ids[:4]) for ids in prompts}) == 1
    assert len({tuple(ids) for ids in prompts}) == 3
    assert all(1 <= token < 64 for ids in prompts for token in ids)
    assert prompts == datasets.make_token_prompts(10, 3, vocab_size=64, shared_prefix=4, seed=1)

    with pytest.raises(ValueError):
        datasets.make_token_prompts(4, 1, vocab_size=1)
    with pytest.raises(ValueError):
        datasets.make_token_prompts(4, 1, vocab_size=64, shared_prefix=5)


def test_exact_chat_prompt_with_tokenizer() -> None:
    tokenizer = CharTokenizer()
    assert datasets.count_chat_tokens(tokenizer, "") == 2
    for target in (2, 5, 12):
        prompt = datasets.make_exact_chat_prompt(tokenizer, target, seed=3)
        assert datasets.count_chat_tokens(tokenizer, prompt) == target
    with pytest.raises(ValueError):
        datasets.make_exact_chat_prompt(tokenizer, 1)

    prompts = datasets.make_exact_chat_prompts(tokenizer, 12, 3, seed=5)
    assert len(prompts) == 3
    assert len(set(prompts)) == 3
    assert all(datasets.count_chat_tokens(tokenizer, p) == 12 for p in prompts)
    assert prompts == datasets.make_exact_chat_prompts(tokenizer, 12, 3, seed=5)
