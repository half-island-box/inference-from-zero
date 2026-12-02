"""文本 → token：raw prompt 直接编码，消息列表套 chat template。"""

from __future__ import annotations

from typing import Any

import torch

from minisgl.message import TokenizeMsg


class TokenizeManager:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def tokenize(self, msgs: list[TokenizeMsg]) -> list[torch.Tensor]:
        results: list[torch.Tensor] = []
        for msg in msgs:
            if isinstance(msg.text, list):
                prompt = self.tokenizer.apply_chat_template(
                    msg.text, tokenize=False, add_generation_prompt=True
                )
                assert isinstance(prompt, str)
            else:
                prompt = msg.text
            # 与离线 LLM.generate 保持一致：raw prompt 不额外加特殊 token
            input_ids: torch.Tensor = self.tokenizer.encode(
                prompt, add_special_tokens=False, return_tensors="pt"
            )
            results.append(input_ids.view(-1).to(torch.int32))
        return results
