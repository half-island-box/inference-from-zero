"""阶段 7 attention 后端抽象：注册表、混合分派与 metadata 辅助函数（CPU）。"""

from __future__ import annotations

from argparse import ArgumentTypeError

import pytest

torch = pytest.importorskip("torch")

from minisgl.attention import (  # noqa: E402
    BaseAttnBackend,
    HybridBackend,
    TorchAttnBackend,
    _auto_select,  # noqa: E402
    create_attention_backend,
    supported_attention_backends,
    validate_attn_backend,
)
from minisgl.attention.fa import _page_table_to_pages  # noqa: E402
from minisgl.attention.fi import (  # noqa: E402
    SUPPORTED_PAGE_SIZES,
    _cumsum0,
    _last_page_len,
    _num_pages,
    _page_indices,
)
from minisgl.attention.utils import BaseCaptureData  # noqa: E402
from minisgl.core import Batch, Context  # noqa: E402
from minisgl.env import _env_option_bool  # noqa: E402


def test_registry_contents() -> None:
    names = supported_attention_backends()
    assert "torch" in names and "fi" in names and "fa" in names


@pytest.mark.parametrize(
    "value", ["torch", "fi", "fa", "auto", "torch,fi", "fi,torch", "fa,fi", "fi,fa"]
)
def test_validate_accepts(value: str) -> None:
    assert validate_attn_backend(value) == value


@pytest.mark.parametrize("value", ["bogus", "auto,fi", "torch,fi,fi", "sgl"])
def test_validate_rejects(value: str) -> None:
    with pytest.raises(ArgumentTypeError):
        validate_attn_backend(value)


def test_create_torch_and_collapse() -> None:
    assert isinstance(create_attention_backend("torch"), TorchAttnBackend)
    # 相同后端不需要 HybridBackend
    assert isinstance(create_attention_backend("torch,torch"), TorchAttnBackend)


def test_create_fi_requires_config() -> None:
    with pytest.raises(ValueError, match="ModelConfig"):
        create_attention_backend("fi")


def test_create_fa_requires_config() -> None:
    with pytest.raises(ValueError, match="ModelConfig"):
        create_attention_backend("fa")


def test_auto_falls_back_to_torch_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert isinstance(create_attention_backend("auto"), TorchAttnBackend)


@pytest.mark.parametrize("page_size", [1, 16, 32, 64, 128])
def test_auto_selects_fi_for_supported_page_sizes(
    page_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("minisgl.attention._flashinfer_available", lambda: True)
    monkeypatch.setattr("minisgl.core._GLOBAL_CTX", Context(page_size=page_size))
    assert _auto_select() == "fi"


def test_auto_avoids_fi_for_unsupported_page_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("minisgl.attention._flashinfer_available", lambda: True)
    monkeypatch.setattr("minisgl.core._GLOBAL_CTX", Context(page_size=4))
    assert _auto_select() == "torch"
    # 不支持集合时整个 auto 构造回退到 torch
    assert isinstance(create_attention_backend("auto"), TorchAttnBackend)


class _FakeBackend(BaseAttnBackend):
    def __init__(self, name: str) -> None:
        self.name = name
        self.graph_calls: list[str] = []

    def forward(self, q, k, v, layer_id, batch):  # type: ignore[no-untyped-def]
        return self.name

    def prepare_metadata(self, batch) -> None:  # type: ignore[no-untyped-def]
        batch.attn_metadata = self.name  # type: ignore[assignment]

    def init_capture_graph(self, max_seq_len: int, bs_list: list[int]) -> None:
        self.graph_calls.append("init")

    def prepare_for_capture(self, batch) -> None:  # type: ignore[no-untyped-def]
        self.graph_calls.append("capture")

    def prepare_for_replay(self, batch) -> None:  # type: ignore[no-untyped-def]
        self.graph_calls.append("replay")


@pytest.mark.parametrize(("phase", "expected"), [("prefill", "pre"), ("decode", "dec")])
def test_hybrid_dispatch(phase: str, expected: str) -> None:
    prefill = _FakeBackend("pre")
    decode = _FakeBackend("dec")
    hybrid = HybridBackend(prefill, decode)
    batch = Batch(reqs=[], phase=phase)  # type: ignore[arg-type]

    assert hybrid.forward(None, None, None, 0, batch) == expected  # type: ignore[arg-type]
    hybrid.prepare_metadata(batch)
    assert batch.attn_metadata == expected

    hybrid.init_capture_graph(128, [1, 2])
    hybrid.prepare_for_capture(batch)
    hybrid.prepare_for_replay(batch)
    assert decode.graph_calls == ["init", "capture", "replay"]
    assert prefill.graph_calls == []


def test_capture_data_layout() -> None:
    capture = BaseCaptureData.create(3, 8, torch.device("cpu"))
    assert capture.seq_lens.tolist() == [1, 1, 1]
    assert capture.cu_seqlens_k.tolist() == [0, 1, 2, 3]
    assert capture.cu_seqlens_q.tolist() == [0, 1, 2, 3]
    assert capture.page_table.shape == (3, 8)


def test_fi_metadata_helpers() -> None:
    assert SUPPORTED_PAGE_SIZES == (1, 16, 32, 64, 128)
    assert _cumsum0([2, 3, 1]) == [0, 2, 5, 6]
    assert [_num_pages(n, 16) for n in (1, 16, 17, 32, 40)] == [1, 1, 2, 2, 3]
    assert [_last_page_len(n, 16) for n in (1, 15, 16, 17, 32, 40)] == [1, 15, 16, 1, 16, 8]


def test_page_indices_convert_slots_to_pages() -> None:
    page_table = torch.zeros((2, 64), dtype=torch.int32)
    # req0 的逻辑页 0/1/2 故意映射到物理页 2/0/1，验证除法而不是顺序假设
    page_table[0, 0:16] = torch.arange(32, 48)
    page_table[0, 16:32] = torch.arange(0, 16)
    page_table[0, 32:48] = torch.arange(16, 32)
    page_table[1, 0:16] = torch.arange(48, 64)

    indices = _page_indices(page_table, [0, 1], [40, 10], 40, page_size=16)
    assert indices.tolist() == [2, 0, 1, 3]

    # page_size=1 时页号就是 token 槽位
    page_table[0, :5] = torch.arange(5)
    assert _page_indices(page_table, [0], [5], 5, page_size=1).tolist() == [0, 1, 2, 3, 4]


def test_fa_page_table_to_pages() -> None:
    page_table = torch.zeros((2, 64), dtype=torch.int32)
    page_table[0, 0:16] = torch.arange(32, 48)
    page_table[0, 16:32] = torch.arange(0, 16)
    page_table[1, 0:16] = torch.arange(48, 64)

    # 与 FlashInfer 的页号换算语义一致；多出的页列置零填充
    pages = _page_table_to_pages(page_table, [0, 1], max_seqlen_k=32, page_size=16)
    assert pages.tolist() == [[2, 0], [3, 0]]

    # page_size=1 时页号就是 token 槽位
    pages = _page_table_to_pages(page_table, [0], max_seqlen_k=3, page_size=1)
    assert pages.tolist() == [[32, 33, 34]]


def test_env_tensor_core_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINISGL_FLASHINFER_USE_TENSOR_CORES", raising=False)
    assert _env_option_bool("FLASHINFER_USE_TENSOR_CORES") is None
    monkeypatch.setenv("MINISGL_FLASHINFER_USE_TENSOR_CORES", "1")
    assert _env_option_bool("FLASHINFER_USE_TENSOR_CORES") is True
    monkeypatch.setenv("MINISGL_FLASHINFER_USE_TENSOR_CORES", "false")
    assert _env_option_bool("FLASHINFER_USE_TENSOR_CORES") is False
