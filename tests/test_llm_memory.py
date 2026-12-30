"""LLM 显存统计前的 allocator 清理与 Qwen3-8B KV 页数计算测试。"""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import MagicMock

import torch
from minisgl.engine import Engine
from minisgl.llm import llm as llm_mod
from minisgl.models import ModelConfig, RotaryConfig


def _qwen3_8b_config() -> ModelConfig:
    return ModelConfig(
        num_layers=36,
        num_qo_heads=32,
        num_kv_heads=8,
        head_dim=128,
        hidden_size=4096,
        vocab_size=151936,
        intermediate_size=12288,
        rms_norm_eps=1e-6,
        rotary_config=RotaryConfig(head_dim=128, rotary_dim=128, max_position=40960, base=1e6),
        hidden_act="silu",
        tie_word_embeddings=False,
        attention_bias=False,
        model_type="qwen3",
        architectures=("Qwen3ForCausalLM",),
    )


def test_qwen3_8b_num_pages_for_budget() -> None:
    config = _qwen3_8b_config()
    # 2 * 36 * 8 * 128 * 16 * 2 bytes = 2.25 MiB per page
    free_bytes = 8 * 1024**3
    pages = Engine.num_pages_for(
        config,
        free_bytes=free_bytes,
        page_size=16,
        dtype=torch.bfloat16,
        memory_ratio=0.55,
    )
    assert pages == int(free_bytes * 0.55) // (2 * 36 * 8 * 128 * 16 * 2)
    # 约 32k tokens，单卡 4090 足够跑 interactive/medium 并留出 ~3.6 GiB headroom
    assert 30000 <= pages * 16 <= 34000


def test_llm_clears_cuda_cache_before_measuring_free_memory(monkeypatch) -> None:
    events: list[str] = []

    def fake_device_ctx(device: torch.device):
        events.append(f"device:{device}")
        return nullcontext()

    def fake_empty_cache() -> None:
        events.append("empty_cache")

    def fake_free_memory(device: torch.device) -> int:
        events.append(f"free_memory:{device}")
        return 8 * 1024**3

    monkeypatch.setattr(llm_mod.torch.cuda, "device", fake_device_ctx)
    monkeypatch.setattr(llm_mod.torch.cuda, "empty_cache", fake_empty_cache)
    monkeypatch.setattr(llm_mod, "_free_memory_bytes", fake_free_memory)
    monkeypatch.setattr(llm_mod, "Engine", MagicMock(num_pages_for=MagicMock(return_value=123)))
    monkeypatch.setattr(llm_mod, "Scheduler", MagicMock())

    llm_mod.LLM(
        model=MagicMock(),
        model_config=_qwen3_8b_config(),
        device="cuda:0",
        dtype=torch.bfloat16,
        page_size=16,
        memory_ratio=0.55,
    )

    assert events == ["device:cuda:0", "empty_cache", "free_memory:cuda:0"]
