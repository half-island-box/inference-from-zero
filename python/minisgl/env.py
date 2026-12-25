"""特性开关：通过 ``MINISGL_*`` 环境变量覆盖默认值。"""

from __future__ import annotations

import os


def _env_str(name: str, default: str) -> str:
    return os.getenv(f"MINISGL_{name}", default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(f"MINISGL_{name}", str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(f"MINISGL_{name}")
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


def _env_option_bool(name: str) -> bool | None:
    """未设置返回 None，用于区分“跟随默认策略”和“显式覆盖”。"""
    value = os.getenv(f"MINISGL_{name}")
    if value is None:
        return None
    return value.lower() in ("1", "true", "yes", "on")


class Env:
    """集中读取环境变量；阶段 7 起增加 attention 后端相关开关。"""

    def __init__(self) -> None:
        self.CACHE_TYPE = _env_str("CACHE_TYPE", "naive")
        self.ATTENTION_BACKEND = _env_str("ATTENTION_BACKEND", "torch")
        self.MAX_EXTEND_TOKENS = _env_int("MAX_EXTEND_TOKENS", 8192)
        self.CHECK_INTEGRITY = _env_bool("CHECK_INTEGRITY", True)
        self.FLASHINFER_USE_TENSOR_CORES = _env_option_bool("FLASHINFER_USE_TENSOR_CORES")
        self.DISABLE_OVERLAP_SCHEDULING = _env_bool("DISABLE_OVERLAP_SCHEDULING", False)

    def __str__(self) -> str:
        return (
            f"Env(cache_type={self.CACHE_TYPE}, attention_backend={self.ATTENTION_BACKEND}, "
            f"max_extend_tokens={self.MAX_EXTEND_TOKENS}, check_integrity={self.CHECK_INTEGRITY}, "
            f"flashinfer_use_tensor_cores={self.FLASHINFER_USE_TENSOR_CORES}, "
            f"disable_overlap_scheduling={self.DISABLE_OVERLAP_SCHEDULING})"
        )


ENV = Env()
