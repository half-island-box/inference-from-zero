"""msgpack 序列化：dataclass 消息 + 一维 CPU tensor。

约定：
- 只允许跨进程传 **一维 CPU** tensor（输入 token、采样参数），GPU tensor 必须在
  各自的进程里重新构造；
- dataclass 通过 ``__type__`` 字段标记类型，反序列化时在目标模块的 ``globals()``
  里查找同名类。
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
import torch

_SCALARS = (int, float, str, bytes, bool, type(None))


def _serialize_any(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, dict):
        return {key: _serialize_any(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_any(item) for item in value]
    if isinstance(value, torch.Tensor):
        return _serialize_tensor(value)
    if is_dataclass(value) and not isinstance(value, type):
        return serialize_type(value)
    raise TypeError(f"cannot serialize type {type(value)!r}")


def _serialize_tensor(tensor: torch.Tensor) -> dict[str, Any]:
    assert tensor.dim() == 1, "only 1D tensors can cross process boundaries"
    assert tensor.device.type == "cpu", "only CPU tensors can cross process boundaries"
    return {
        "__type__": "Tensor",
        "buffer": tensor.numpy().tobytes(),
        "dtype": str(tensor.dtype),
    }


def serialize_type(obj: Any) -> dict[str, Any]:
    if isinstance(obj, torch.Tensor):
        return _serialize_tensor(obj)
    if not (is_dataclass(obj) and not isinstance(obj, type)):
        raise TypeError(f"expected dataclass or tensor, got {type(obj)!r}")

    payload: dict[str, Any] = {"__type__": type(obj).__name__}
    for field in fields(obj):
        payload[field.name] = _serialize_any(getattr(obj, field.name))
    return payload


def _deserialize_any(cls_map: dict[str, type], data: Any) -> Any:
    if isinstance(data, _SCALARS):
        return data
    if isinstance(data, dict):
        if "__type__" in data:
            return deserialize_type(cls_map, data)
        return {key: _deserialize_any(cls_map, value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [_deserialize_any(cls_map, item) for item in data]
    raise ValueError(f"cannot deserialize type {type(data)!r}")


def deserialize_type(cls_map: dict[str, type], data: dict[str, Any]) -> Any:
    type_name = data["__type__"]
    if type_name == "Tensor":
        dtype_str = data["dtype"].replace("torch.", "")
        array = np.frombuffer(data["buffer"], dtype=getattr(np, dtype_str))
        return torch.from_numpy(array.copy())

    cls = cls_map.get(type_name)
    if cls is None:
        raise ValueError(f"unknown message type: {type_name!r}")
    kwargs = {
        key: _deserialize_any(cls_map, value) for key, value in data.items() if key != "__type__"
    }
    return cls(**kwargs)
