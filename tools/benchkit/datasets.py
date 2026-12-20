"""压测负载构造：合成 prompt 与请求体（纯标准库，可在无 aiohttp 环境导入）。"""

from __future__ import annotations

import random
from typing import Any

_PROMPT_UNIT = "The quick brown fox jumps over the lazy dog. "
_WORDS = (
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
    "mike",
    "november",
    "oscar",
    "papa",
    "quebec",
    "romeo",
    "sierra",
    "tango",
    "uniform",
    "victor",
    "whiskey",
    "xray",
    "yankee",
    "zulu",
    "river",
    "mountain",
    "forest",
    "ocean",
    "cloud",
    "kernel",
    "cache",
    "token",
    "batch",
    "engine",
    "server",
    "matrix",
    "latency",
)


def make_prompt(input_len: int) -> str:
    repeat = max(1, input_len // 10)
    return _PROMPT_UNIT * repeat


def make_text_prompts(
    input_len: int,
    num_requests: int,
    *,
    shared_prefix: int = 0,
    seed: int = 0,
) -> list[str]:
    """确定性生成近似 token 长度的英文 prompt；支持共享前缀与不同后缀。"""
    if num_requests < 1 or input_len < 1:
        raise ValueError("num_requests and input_len must be >= 1")
    if shared_prefix < 0 or shared_prefix > input_len:
        raise ValueError("shared_prefix must be in [0, input_len]")
    prefix_rng = random.Random(seed)
    prefix_words = [prefix_rng.choice(_WORDS) for _ in range(shared_prefix)]
    suffix_len = input_len - shared_prefix
    rng = random.Random(seed + 1)
    prompts: list[str] = []
    for _ in range(num_requests):
        words = prefix_words + [rng.choice(_WORDS) for _ in range(suffix_len)]
        prompts.append(" ".join(words))
    return prompts


def make_token_prompts(
    input_len: int,
    num_requests: int,
    vocab_size: int,
    *,
    shared_prefix: int = 0,
    seed: int = 0,
) -> list[list[int]]:
    """离线/raw token 路径：生成精确 ``input_len`` 个 token 的输入。"""
    if num_requests < 1 or input_len < 1:
        raise ValueError("num_requests and input_len must be >= 1")
    if shared_prefix < 0 or shared_prefix > input_len:
        raise ValueError("shared_prefix must be in [0, input_len]")
    if vocab_size < 2:
        raise ValueError("vocab_size must be >= 2")
    lo = 0 if vocab_size <= 2 else 1
    hi = max(lo + 1, min(vocab_size, 30000))
    rng = random.Random(seed)
    prefix = [rng.randrange(lo, hi) for _ in range(shared_prefix)]
    prompts: list[list[int]] = []
    for _ in range(num_requests):
        ids = list(prefix)
        ids.extend(rng.randrange(lo, hi) for _ in range(input_len - len(ids)))
        prompts.append(ids)
    return prompts


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if isinstance(ids, dict):
        ids = ids.get("input_ids", [])
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def _chat_prompt_text(tokenizer: Any, content: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(text, str):
                return text
        except Exception:
            pass
    return content


def count_chat_tokens(tokenizer: Any, content: str) -> int:
    return len(_encode_ids(tokenizer, _chat_prompt_text(tokenizer, content)))


def make_exact_chat_prompt(
    tokenizer: Any,
    target_len: int,
    *,
    seed: int = 0,
    max_rounds: int = 32,
) -> str:
    """用 tokenizer 构造近似精确 ``target_len`` 个 token 的 chat 用户内容。"""
    if target_len < 1:
        raise ValueError("target_len must be >= 1")
    base = count_chat_tokens(tokenizer, "")
    if target_len < base:
        raise ValueError(f"target_len {target_len} is smaller than chat template base {base}")
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if not vocab_size:
        try:
            vocab_size = len(tokenizer.get_vocab())
        except Exception:
            vocab_size = 0
    if vocab_size < 2:
        raise ValueError("tokenizer vocab_size is required to build exact prompts")
    lo = 1000 if vocab_size > 1000 else 0
    hi = max(lo + 1, min(vocab_size, 30000))
    rng = random.Random(seed)

    def render(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=True) if ids else ""

    content_len = max(0, target_len - base)
    ids = [rng.randrange(lo, hi) for _ in range(content_len)]
    best = render(ids)
    actual = count_chat_tokens(tokenizer, best)
    for _ in range(max_rounds):
        if actual == target_len:
            return best
        diff = target_len - actual
        if diff > 0:
            ids.extend(rng.randrange(lo, hi) for _ in range(diff))
        else:
            remove = min(len(ids), -diff)
            if remove == 0:
                break
            ids = ids[:-remove]
        candidate = render(ids)
        new_actual = count_chat_tokens(tokenizer, candidate)
        if abs(new_actual - target_len) < abs(actual - target_len):
            best, actual = candidate, new_actual
        elif new_actual == actual:
            break
        else:
            # 步长导致变差，停止避免震荡
            break
    return best


def make_exact_chat_prompts(
    tokenizer: Any,
    input_len: int,
    num_requests: int,
    *,
    seed: int = 0,
) -> list[str]:
    if num_requests < 1:
        raise ValueError("num_requests must be >= 1")
    return [
        make_exact_chat_prompt(tokenizer, input_len, seed=seed + index)
        for index in range(num_requests)
    ]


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
