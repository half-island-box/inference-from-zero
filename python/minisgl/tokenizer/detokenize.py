"""增量 detokenize：只向前端发送新增的完整文本。

两个难点：
- BPE token 可能把一个 UTF-8 字符切成多段，解码结果末尾会出现 ``�``；
- 一个 token 可能只包含半个英文单词。

策略：遇到 ``�`` 不回退偏移量，等后续 token 补齐；否则用「最后一个空格 / 中文
边界」启发式只发送完整词。``read_offset`` / ``surr_offset`` / ``sent_offset``
分别记录「已读 token 数 / 上一次确认的 token 数 / 已发送的文本长度」。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from minisgl.message import DetokenizeMsg

_REPLACEMENT_CHAR = "�"


def _is_chinese_char(cp: int) -> bool:
    """CJK 统一表意文字及其扩展区。"""
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F
        or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


def find_printable_text(text: str) -> str:
    """返回只包含完整单词的最长可打印前缀。"""
    if text.endswith("\n"):
        return text
    if text and _is_chinese_char(ord(text[-1])):
        return text
    if len(text) > 1 and _is_chinese_char(ord(text[-2])):
        return text[:-1]
    # 英文：到最后一个空格为止，避免发出半个单词
    return text[: text.rfind(" ") + 1]


@dataclass
class DecodeStatus:
    decoded_ids: list[int]
    decoded_str: str
    read_offset: int
    surr_offset: int
    sent_offset: int


class DetokenizeManager:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        # uid -> 解码状态
        self.decode_map: dict[int, DecodeStatus] = {}

    def detokenize(self, msgs: list[DetokenizeMsg]) -> list[str]:
        read_ids: list[list[int]] = []
        surr_ids: list[list[int]] = []
        for msg in msgs:
            status = self.decode_map.get(msg.uid)
            if status is None:
                status = DecodeStatus([], "", 0, 0, 0)
                self.decode_map[msg.uid] = status
            # EOS / 中止标记不进入输出；ignore_eos 时模型真的生成了 EOS 则照常输出
            if not (msg.finished and msg.skip_token):
                status.decoded_ids.append(msg.next_token)
            read_ids.append(status.decoded_ids[status.surr_offset :])
            surr_ids.append(status.decoded_ids[status.surr_offset : status.read_offset])

        read_texts = self.tokenizer.batch_decode(read_ids)
        surr_texts = self.tokenizer.batch_decode(surr_ids)

        incremental: list[str] = []
        for msg, read_str, surr_str in zip(msgs, read_texts, surr_texts, strict=True):
            status = self.decode_map[msg.uid]
            new_text = read_str[len(surr_str) :]
            if new_text and not new_text.endswith(_REPLACEMENT_CHAR):
                # 完整解码：确认当前读到的位置，下一轮从新边界继续
                status.decoded_str += new_text
                status.surr_offset = status.read_offset
                status.read_offset = len(status.decoded_ids)
                output_str = status.decoded_str
            else:
                # 末尾字符不完整：只发送启发式下可确定的部分，不推进确认边界
                output_str = status.decoded_str + find_printable_text(new_text)

            incremental.append(output_str[status.sent_offset :])
            status.sent_offset = len(output_str)

            if msg.finished:
                self.decode_map.pop(msg.uid, None)
        return incremental

    def abort(self, uid: int) -> None:
        """客户端断开 / 请求被取消时清理状态，防止长时间运行后泄漏。"""
        self.decode_map.pop(uid, None)
