"""阶段 7 GPU 验收：FlashInfer 与 torch 参考后端在多种页大小下一致。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flashinfer")

from minisgl.attention import TorchAttnBackend  # noqa: E402
from minisgl.attention.fi import FIMetadata, FlashInferBackend  # noqa: E402
from minisgl.core import (  # noqa: E402
    Batch,
    Context,
    Req,
    SamplingParams,
    set_global_ctx,
)
from minisgl.kvcache import create_kvcache_pool  # noqa: E402
from minisgl.kvcache.naive_cache import NaiveCacheHandle  # noqa: E402
from minisgl.models import ModelConfig  # noqa: E402

pytestmark = pytest.mark.gpu

HQ, HKV, DIM = 4, 2, 8
NUM_PAGES = 32
PAGE_SIZES = [1, 16, 32, 64, 128]


def _config() -> ModelConfig:
    from minisgl.models.config import RotaryConfig

    return ModelConfig(
        num_layers=1,
        num_qo_heads=HQ,
        num_kv_heads=HKV,
        head_dim=DIM,
        hidden_size=32,
        vocab_size=64,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rotary_config=RotaryConfig(DIM, DIM, 128, 10000.0, None),
        hidden_act="silu",
        tie_word_embeddings=False,
        attention_bias=False,
        model_type="llama",
        architectures=("LlamaForCausalLM",),
    )


def _make_backends(page_size: int, dtype: torch.dtype = torch.bfloat16):
    config = _config()
    device = torch.device("cuda")
    ctx = Context(page_size=page_size)
    ctx.kv_cache = create_kvcache_pool(
        config, num_pages=NUM_PAGES, page_size=page_size, dtype=dtype, device=device
    )
    ctx.page_table = torch.zeros((2, 512), dtype=torch.int32, device=device)
    set_global_ctx(ctx, force=True)
    fi = FlashInferBackend(config)
    ctx.attn_backend = fi
    return ctx, fi, TorchAttnBackend()


def _make_batch(ctx: Context, cached_len: int, new_len: int) -> Batch:
    total_len = cached_len + new_len
    req = Req(
        input_ids=torch.arange(1, total_len + 1),
        table_idx=0,
        cached_len=cached_len,
        output_len=1,
        uid=0,
        sampling_params=SamplingParams(max_tokens=1),
        cache_handle=NaiveCacheHandle(),
    )
    # 逻辑位置 i -> 物理 token 槽位 i，页起始槽位自然按 page_size 对齐
    ctx.page_table[0, :total_len] = torch.arange(
        total_len, dtype=torch.int32, device=ctx.page_table.device
    )
    batch = Batch(reqs=[req], phase="decode" if new_len == 1 else "prefill")
    batch.padded_reqs = [req]
    batch.out_loc = ctx.page_table[req.table_idx, cached_len:total_len].to(torch.long)
    return batch


def _check_metadata(metadata: FIMetadata, cached_len: int, new_len: int, page_size: int) -> None:
    total_len = cached_len + new_len
    num_pages = (total_len + page_size - 1) // page_size
    assert metadata.page_size == page_size
    assert metadata.cu_seqlens_q_cpu.tolist() == [0, new_len]
    assert metadata.cu_seqlens_k_cpu.tolist() == [0, num_pages]
    assert metadata.last_page_len_cpu.tolist() == [(total_len - 1) % page_size + 1]
    # 连续物理映射下，页号就是从 0 开始的整数
    assert metadata.indices.tolist() == list(range(num_pages))
    assert metadata.get_last_indices(1).tolist() == [new_len - 1]


@pytest.mark.parametrize("page_size", PAGE_SIZES)
@pytest.mark.parametrize(
    ("cached_len", "new_len"),
    [(0, 6), (3, 3), (6, 1)],
    ids=["prefill", "extend", "decode"],
)
def test_flashinfer_matches_torch(page_size: int, cached_len: int, new_len: int) -> None:
    torch.manual_seed(0)
    ctx, fi, torch_backend = _make_backends(page_size)

    # 先写入缓存命中部分；两种后端随后都会覆盖本轮 K/V，写入值相同
    if cached_len:
        slots = ctx.page_table[0, :cached_len].to(torch.long)
        ctx.kv_cache.store_kv(
            torch.randn(cached_len, HKV, DIM, device="cuda", dtype=torch.bfloat16),
            torch.randn(cached_len, HKV, DIM, device="cuda", dtype=torch.bfloat16),
            slots,
            layer_id=0,
        )

    q = torch.randn(new_len, HQ, DIM, device="cuda", dtype=torch.bfloat16)
    k_new = torch.randn(new_len, HKV, DIM, device="cuda", dtype=torch.bfloat16)
    v_new = torch.randn(new_len, HKV, DIM, device="cuda", dtype=torch.bfloat16)

    batch = _make_batch(ctx, cached_len, new_len)
    torch_backend.prepare_metadata(batch)
    expected = torch_backend.forward(q, k_new, v_new, layer_id=0, batch=batch)

    fi.prepare_metadata(batch)
    metadata = batch.attn_metadata
    assert isinstance(metadata, FIMetadata)
    _check_metadata(metadata, cached_len, new_len, page_size)

    actual = fi.forward(q, k_new, v_new, layer_id=0, batch=batch)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
@pytest.mark.parametrize("mode", ["decode", "extend"])
def test_flashinfer_multi_page(page_size: int, mode: str) -> None:
    """单请求跨多页时，indptr / last_page_len / 页号换算都要正确。"""
    torch.manual_seed(0)
    cached_len = page_size + 3
    new_len = 1 if mode == "decode" else page_size - 3
    ctx, fi, torch_backend = _make_backends(page_size)

    slots = ctx.page_table[0, :cached_len].to(torch.long)
    ctx.kv_cache.store_kv(
        torch.randn(cached_len, HKV, DIM, device="cuda", dtype=torch.bfloat16),
        torch.randn(cached_len, HKV, DIM, device="cuda", dtype=torch.bfloat16),
        slots,
        layer_id=0,
    )
    q = torch.randn(new_len, HQ, DIM, device="cuda", dtype=torch.bfloat16)
    k_new = torch.randn(new_len, HKV, DIM, device="cuda", dtype=torch.bfloat16)
    v_new = torch.randn(new_len, HKV, DIM, device="cuda", dtype=torch.bfloat16)

    batch = _make_batch(ctx, cached_len, new_len)
    torch_backend.prepare_metadata(batch)
    expected = torch_backend.forward(q, k_new, v_new, layer_id=0, batch=batch)

    fi.prepare_metadata(batch)
    metadata = batch.attn_metadata
    assert isinstance(metadata, FIMetadata)
    _check_metadata(metadata, cached_len, new_len, page_size)
    total_len = cached_len + new_len
    expected_pages = (total_len + page_size - 1) // page_size
    assert expected_pages >= 2
    assert metadata.cu_seqlens_k_cpu.tolist() == [0, expected_pages]
    assert metadata.last_page_len_cpu.tolist() == [(total_len - 1) % page_size + 1]

    actual = fi.forward(q, k_new, v_new, layer_id=0, batch=batch)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("page_size", [2, 4, 8, 256])
def test_flashinfer_rejects_unsupported_page_size(page_size: int) -> None:
    config = _config()
    ctx = Context(page_size=page_size)
    ctx.kv_cache = create_kvcache_pool(
        config,
        num_pages=NUM_PAGES,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=torch.device("cuda"),
    )
    ctx.page_table = torch.zeros((2, 64), dtype=torch.int32, device=torch.device("cuda"))
    set_global_ctx(ctx, force=True)
    with pytest.raises(ValueError, match="supports page_size"):
        FlashInferBackend(config)
