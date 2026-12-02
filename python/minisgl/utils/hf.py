"""模型/Tokenizer 路径解析：统一走 modelscope 下载。"""

from __future__ import annotations

from typing import Any


def load_tokenizer(model_path: str, model_source: str = "modelscope") -> Any:
    """解析本地路径后加载 tokenizer；返回 transformers tokenizer 实例。"""
    from transformers import AutoTokenizer

    from minisgl.models import resolve_model_path

    path = resolve_model_path(model_path, model_source)
    return AutoTokenizer.from_pretrained(path)
