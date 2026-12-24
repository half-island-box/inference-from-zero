"""阶段 8 GPU 验收：CUDA Graph on/off 在 bs 1..max 逐 token 完全一致。"""

from __future__ import annotations

import gc
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.llm import LLM  # noqa: E402
from minisgl.models import ModelConfig, convert_hf_state_dict, create_model  # noqa: E402

pytestmark = pytest.mark.gpu


def _tiny_model():
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    hf_model = transformers.AutoModelForCausalLM.from_config(
        config, attn_implementation="sdpa"
    ).eval()
    model_config = ModelConfig.from_hf(hf_model.config)
    dtype = torch.bfloat16
    model = create_model(model_config, architecture="Qwen3ForCausalLM", device="cuda", dtype=dtype)
    state = convert_hf_state_dict(
        hf_model.state_dict(), tie_word_embeddings=model_config.tie_word_embeddings
    )
    model.load_state_dict(
        {key: value.to(device="cuda", dtype=dtype) for key, value in state.items()}
    )
    return model, model_config


def _make_prompts(batch_sizes: list[int]) -> dict[int, list[list[int]]]:
    prompts: dict[int, list[list[int]]] = {}
    for bs in batch_sizes:
        rng = random.Random(1000 + bs)
        prompts[bs] = [[rng.randrange(0, 64) for _ in range(rng.randint(4, 24))] for _ in range(bs)]
    return prompts


def _run(
    attn_backend: str,
    cuda_graph_max_bs: int,
    prompts_by_bs: dict[int, list[list[int]]],
) -> tuple[dict[int, list[list[int]]], dict]:
    model, model_config = _tiny_model()
    llm = LLM(
        model=model,
        model_config=model_config,
        device="cuda",
        dtype=torch.bfloat16,
        page_size=16,
        max_running_req=16,
        num_pages=128,
        max_seq_len=256,
        max_extend_tokens=512,
        attention_backend=attn_backend,
        cuda_graph_max_bs=cuda_graph_max_bs,
    )
    info = llm.engine.cuda_graph_info()
    params = SamplingParams(max_tokens=4, ignore_eos=True)
    outputs: dict[int, list[list[int]]] = {}
    for bs, prompts in prompts_by_bs.items():
        results = llm.generate(prompts, [params] * bs)
        outputs[bs] = [result["token_ids"] for result in results]
    llm.scheduler.check_integrity()
    del llm, model
    gc.collect()
    torch.cuda.empty_cache()
    return outputs, info


@pytest.mark.parametrize("attn_backend", ["fi", "fa"])
def test_cuda_graph_matches_eager_across_batch_sizes(attn_backend: str) -> None:
    try:
        if attn_backend == "fi":
            import flashinfer  # noqa: F401
        else:
            import sgl_kernel.flash_attn  # noqa: F401
    except Exception as exc:  # pragma: no cover - 依赖 GPU 环境
        pytest.skip(f"{attn_backend} backend unavailable: {exc}")

    batch_sizes = [1, 2, 3, 4, 5, 6, 7, 8]
    prompts_by_bs = _make_prompts(batch_sizes)
    eager_outputs, eager_info = _run(attn_backend, 0, prompts_by_bs)
    graph_outputs, graph_info = _run(attn_backend, 8, prompts_by_bs)

    assert eager_info["enabled"] is False
    assert graph_info == {
        "enabled": True,
        "captured_batch_sizes": [1, 2, 4, 8],
        "max_capture_batch_size": 8,
    }
    for bs in batch_sizes:
        assert graph_outputs[bs] == eager_outputs[bs], f"graph on/off mismatch at bs={bs}"
