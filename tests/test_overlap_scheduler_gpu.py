"""阶段 9 GPU 验收：重叠调度 on/off 逐 token 一致（含 CUDA Graph / fi / fa）。"""

from __future__ import annotations

import gc
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.llm import LLM  # noqa: E402
from minisgl.message import AbortBackendMsg  # noqa: E402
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


def _make_prompts_and_params() -> tuple[list[list[int]], list[SamplingParams]]:
    rng = random.Random(2026)
    prompts = [[rng.randrange(0, 64) for _ in range(rng.randint(3, 24))] for _ in range(8)]
    params = [SamplingParams(max_tokens=rng.randint(1, 4), ignore_eos=True) for _ in prompts]
    return prompts, params


def _run(
    attn_backend: str,
    disable_overlap: bool,
    cuda_graph_max_bs: int,
    prompts: list[list[int]],
    params: list[SamplingParams],
) -> list[list[int]]:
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
        disable_overlap_scheduling=disable_overlap,
    )
    assert llm.scheduler.overlap_enabled is not disable_overlap
    results = llm.generate(prompts, params)
    outputs = [result["token_ids"] for result in results]
    llm.scheduler.check_integrity()
    del llm, model
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


@pytest.mark.parametrize(
    "attn_backend,cuda_graph_max_bs",
    [("torch", 0), ("fi", 0), ("fi", 8), ("fa", 0), ("fa", 8)],
)
def test_overlap_matches_eager_on_gpu(attn_backend: str, cuda_graph_max_bs: int) -> None:
    try:
        if attn_backend == "fi":
            import flashinfer  # noqa: F401
        elif attn_backend == "fa":
            import sgl_kernel.flash_attn  # noqa: F401
    except Exception as exc:  # pragma: no cover - 依赖 GPU 环境
        pytest.skip(f"{attn_backend} backend unavailable: {exc}")

    prompts, params = _make_prompts_and_params()
    baseline = _run("torch", True, 0, prompts, params)
    sync = _run(attn_backend, True, cuda_graph_max_bs, prompts, params)
    overlap = _run(attn_backend, False, cuda_graph_max_bs, prompts, params)
    assert sync == baseline
    assert overlap == baseline


def test_overlap_abort_inflight_on_gpu_releases_resources() -> None:
    model, model_config = _tiny_model()
    replies: list[tuple[int, int, bool, bool]] = []
    llm = LLM(
        model=model,
        model_config=model_config,
        device="cuda",
        dtype=torch.bfloat16,
        page_size=4,
        max_running_req=8,
        num_pages=128,
        max_seq_len=256,
        max_extend_tokens=32,
        result_sink=replies.extend,
        retain_states=False,
        disable_overlap_scheduling=False,
    )
    scheduler = llm.scheduler
    uid = scheduler.add_request([1, 2, 3, 4], SamplingParams(max_tokens=10))
    data = scheduler.overlap_loop(None)
    assert data is not None
    scheduler.handle_message(AbortBackendMsg(uid=uid))
    assert replies and replies[-1][0] == uid and replies[-1][2] is True
    data = scheduler.overlap_loop(data)
    assert data is None and scheduler.is_idle
    scheduler.run_until_complete()
    scheduler.check_integrity()
    assert scheduler.table_manager.available_size == llm.engine.max_running_req
    assert len(scheduler.cache_manager.free_slots) == llm.engine.num_pages
