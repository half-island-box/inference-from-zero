"""GPU 架构探测：用于选择 FlashAttention kernel 版本。"""

from __future__ import annotations

import functools


@functools.cache
def _get_device_capability() -> tuple[int, int] | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability()


def is_arch_supported(major: int, minor: int = 0) -> bool:
    capability = _get_device_capability()
    if capability is None:
        return False
    return capability >= (major, minor)


def is_sm90_supported() -> bool:
    return is_arch_supported(9, 0)


def is_sm100_supported() -> bool:
    return is_arch_supported(10, 0)
