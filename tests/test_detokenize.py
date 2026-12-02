"""阶段 6：增量 detokenize 语义（不完整 UTF-8、EOS、状态清理）。"""

from __future__ import annotations

from minisgl.message import DetokenizeMsg
from minisgl.tokenizer.detokenize import DetokenizeManager, find_printable_text


class ByteTokenizer:
    """把 token id 映射为字节片段，模拟字节级 BPE 的切分。"""

    eos_token_id = 0

    def __init__(self, table: dict[int, bytes]) -> None:
        self.table = table

    def batch_decode(self, id_lists: list[list[int]]) -> list[str]:
        return [
            b"".join(self.table.get(token, b"") for token in ids).decode("utf-8", errors="replace")
            for ids in id_lists
        ]


def _manager(table: dict[int, bytes]) -> DetokenizeManager:
    return DetokenizeManager(ByteTokenizer(table))


def test_incremental_english_output() -> None:
    manager = _manager({1: b"hel", 2: b"lo", 3: b" wor", 4: b"ld"})
    outputs = []
    for token, finished in [(1, False), (2, False), (3, False), (4, True)]:
        outputs.append(
            manager.detokenize([DetokenizeMsg(uid=0, next_token=token, finished=finished)])
        )
    flat = [item for batch in outputs for item in batch]
    assert "".join(flat) == "hello world"
    assert 0 not in manager.decode_map


def test_incomplete_utf8_is_not_emitted() -> None:
    # 0xE4 0xB8 0xAD 是「中」的 UTF-8 字节
    manager = _manager({1: b"\xe4", 2: b"\xb8", 3: b"\xad"})
    first = manager.detokenize([DetokenizeMsg(0, 1, False)])[0]
    second = manager.detokenize([DetokenizeMsg(0, 2, False)])[0]
    third = manager.detokenize([DetokenizeMsg(0, 3, True)])[0]
    assert first == ""
    assert second == ""
    assert third == "中"


def test_partial_english_word_held_back_until_utf8_complete() -> None:
    # 不完整 UTF-8 之后的英文只发送到最后一个空格
    manager = _manager({1: b"hello wor", 2: b"\xe4"})
    output = manager.detokenize([DetokenizeMsg(0, 1, False)])[0]
    assert output == "hello wor"
    held = manager.detokenize([DetokenizeMsg(0, 2, False)])[0]
    assert held == ""
    # 补齐「中」
    manager.tokenizer.table.update({3: b"\xb8", 4: b"\xad"})
    rest = []
    rest.append(manager.detokenize([DetokenizeMsg(0, 3, False)])[0])
    rest.append(manager.detokenize([DetokenizeMsg(0, 4, True)])[0])
    assert "".join(rest) == "中"


def test_eos_marker_is_skipped_but_ignore_eos_content_is_kept() -> None:
    manager = _manager({1: b"ok", 0: b"<eos>"})
    first = manager.detokenize([DetokenizeMsg(0, 1, False)])[0]
    last = manager.detokenize([DetokenizeMsg(0, 0, True, skip_token=True)])[0]
    assert first == "ok"
    assert last == ""
    assert 0 not in manager.decode_map

    # ignore_eos：同一个 token 是模型真实输出，应当保留
    manager = _manager({1: b"ok", 0: b"<eos>"})
    manager.detokenize([DetokenizeMsg(1, 1, False)])
    text = manager.detokenize([DetokenizeMsg(1, 0, True)])[0]
    assert text == "<eos>"
    assert 1 not in manager.decode_map


def test_abort_clears_state() -> None:
    manager = _manager({1: b"a"})
    manager.detokenize([DetokenizeMsg(9, 1, False)])
    assert 9 in manager.decode_map
    manager.abort(9)
    assert 9 not in manager.decode_map


def test_find_printable_text_boundaries() -> None:
    assert find_printable_text("hello wor") == "hello "
    assert find_printable_text("中") == "中"
    assert find_printable_text("hello\n") == "hello\n"
    assert find_printable_text("�") == ""
