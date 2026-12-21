"""attention backend 注册表与构造入口。

支持 ``torch``（参考实现）、``fi``（FlashInfer）与 ``fa``（FlashAttention）；
``auto`` 在 CUDA + flashinfer 可用且 ``page_size`` 属于 FlashInfer 支持集合时选择
``fi``，否则回退到 ``torch``。用逗号分隔两个后端时前者用于 prefill、后者用于
decode（``HybridBackend``）。
"""

from __future__ import annotations

import importlib.util
from argparse import ArgumentTypeError
from collections.abc import Callable

from .base import BaseAttnBackend, BaseAttnMetadata, HybridBackend
from .torch_backend import TorchAttnBackend, TorchAttnMetadata

BackendCreator = Callable[["object | None"], BaseAttnBackend]

SUPPORTED_ATTENTION_BACKENDS: dict[str, BackendCreator] = {}


def _register(name: str) -> Callable[[BackendCreator], BackendCreator]:
    def decorator(fn: BackendCreator) -> BackendCreator:
        SUPPORTED_ATTENTION_BACKENDS[name] = fn
        return fn

    return decorator


@_register("torch")
def _create_torch_backend(_config: object | None) -> BaseAttnBackend:
    return TorchAttnBackend()


@_register("fi")
def _create_fi_backend(config: object | None) -> BaseAttnBackend:
    if config is None:
        raise ValueError("FlashInfer backend requires a ModelConfig")
    from minisgl.models import ModelConfig

    from .fi import FlashInferBackend

    assert isinstance(config, ModelConfig)
    return FlashInferBackend(config)


@_register("fa")
def _create_fa_backend(config: object | None) -> BaseAttnBackend:
    if config is None:
        raise ValueError("FlashAttention backend requires a ModelConfig")
    from minisgl.models import ModelConfig

    from .fa import FlashAttentionBackend

    assert isinstance(config, ModelConfig)
    return FlashAttentionBackend(config)


def describe_attention_backend(backend: BaseAttnBackend) -> dict[str, str]:
    """把实际 backend 实例归类为 torch / fi / fa / hybrid。"""
    if isinstance(backend, HybridBackend):
        pre = describe_attention_backend(backend.prefill_backend)
        dec = describe_attention_backend(backend.decode_backend)
        return {
            "backend": "hybrid",
            "prefill_backend": pre["prefill_backend"],
            "decode_backend": dec["decode_backend"],
        }
    name_map = {
        "TorchAttnBackend": "torch",
        "FlashInferBackend": "fi",
        "FlashAttentionBackend": "fa",
    }
    name = name_map.get(type(backend).__name__, "unknown")
    return {"backend": name, "prefill_backend": name, "decode_backend": name}


def supported_attention_backends() -> list[str]:
    return list(SUPPORTED_ATTENTION_BACKENDS)


def validate_attn_backend(backend: str) -> str:
    """argparse ``type``：校验 ``--attn`` 取值（含 hybrid 写法）。"""
    if backend == "auto":
        return backend
    names = backend.split(",")
    if len(names) > 2:
        raise ArgumentTypeError(f"At most two attention backends are allowed: {backend!r}")
    for name in names:
        if name == "auto":
            raise ArgumentTypeError("auto cannot be combined with another backend")
        if name not in SUPPORTED_ATTENTION_BACKENDS:
            raise ArgumentTypeError(
                f"Unsupported attention backend: {name!r}. "
                f"Supported: {supported_attention_backends()} or 'auto'"
            )
    return backend


def _flashinfer_available() -> bool:
    return importlib.util.find_spec("flashinfer") is not None


def _auto_select() -> str:
    import torch

    from .fi import SUPPORTED_PAGE_SIZES

    if not torch.cuda.is_available() or not _flashinfer_available():
        return "torch"
    # 全局 Context 尚未建立时按 page_size=1 处理
    try:
        from minisgl.core import get_global_ctx

        page_size = get_global_ctx().page_size
    except AssertionError:
        page_size = 1
    return "fi" if page_size in SUPPORTED_PAGE_SIZES else "torch"


def create_attention_backend(
    backend: str = "torch", config: object | None = None
) -> BaseAttnBackend:
    if backend == "auto":
        backend = _auto_select()
    validate_attn_backend(backend)

    if "," in backend:
        prefill_name, decode_name = backend.split(",", 1)
        if prefill_name == decode_name:
            backend = prefill_name
        else:
            return HybridBackend(
                create_attention_backend(prefill_name, config),
                create_attention_backend(decode_name, config),
            )

    return SUPPORTED_ATTENTION_BACKENDS[backend](config)


__all__ = [
    "BaseAttnBackend",
    "BaseAttnMetadata",
    "HybridBackend",
    "SUPPORTED_ATTENTION_BACKENDS",
    "TorchAttnBackend",
    "TorchAttnMetadata",
    "create_attention_backend",
    "supported_attention_backends",
    "validate_attn_backend",
]
