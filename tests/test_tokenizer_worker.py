"""阶段 6：tokenize_worker 的 ZMQ 主循环（用假 tokenizer，不加载模型）。"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zmq")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.message import (  # noqa: E402
    AbortBackendMsg,
    AbortMsg,
    BaseBackendMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    DetokenizeMsg,
    ExitMsg,
    TokenizeMsg,
    UserMsg,
    UserReply,
)
from minisgl.tokenizer import server as tokenizer_server  # noqa: E402
from minisgl.utils import ZmqPullQueue, ZmqPushQueue  # noqa: E402


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self) -> None:
        self.table = {0: b"<eos>", 1: b"a", 2: b"b", 3: b"c"}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):  # type: ignore[no-untyped-def]
        return "".join(message["content"] for message in messages)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_tensors: str | None = None,
    ) -> torch.Tensor:
        return torch.tensor([[1, 2, 3]], dtype=torch.long)

    def batch_decode(self, id_lists: list[list[int]]) -> list[str]:
        return [
            b"".join(self.table.get(token, b"") for token in ids).decode("utf-8")
            for ids in id_lists
        ]


def _path(name: str) -> str:
    path = f"/tmp/minisgl-tok-{os.getpid()}-{uuid.uuid4().hex[:8]}-{name}"
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    return path


def test_tokenizer_worker_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokenizer_server, "load_tokenizer", lambda *_a, **_k: FakeTokenizer())

    addr = _path("in")
    backend_addr = _path("backend")
    frontend_addr = _path("frontend")
    worker = threading.Thread(
        target=tokenizer_server.tokenize_worker,
        kwargs={
            "tokenizer_path": "fake",
            "addr": f"ipc://{addr}",
            "create": True,
            "backend_addr": f"ipc://{backend_addr}",
            "frontend_addr": f"ipc://{frontend_addr}",
            "local_bs": 1,
        },
        daemon=True,
    )
    to_worker = ZmqPushQueue(f"ipc://{addr}", create=False, encoder=BaseTokenizerMsg.encoder)
    from_backend = ZmqPullQueue(
        f"ipc://{backend_addr}", create=True, decoder=BaseBackendMsg.decoder
    )
    from_frontend = ZmqPullQueue(
        f"ipc://{frontend_addr}", create=True, decoder=BaseFrontendMsg.decoder
    )
    worker.start()
    try:
        to_worker.put(TokenizeMsg(0, "abc", SamplingParams(max_tokens=2)))
        assert from_backend.socket.poll(5000), "tokenizer worker did not reply"
        user_msg = from_backend.get()
        assert isinstance(user_msg, UserMsg)
        assert user_msg.input_ids.tolist() == [1, 2, 3]
        assert user_msg.input_ids.dtype == torch.int32

        to_worker.put(
            DetokenizeMsg(
                uid=0,
                next_token=1,
                finished=True,
                prompt_tokens=7,
                completion_tokens=1,
            )
        )
        assert from_frontend.socket.poll(5000), "detokenizer did not reply"
        reply = from_frontend.get()
        assert isinstance(reply, UserReply)
        assert reply.incremental_output == "a"
        assert reply.finished
        assert reply.prompt_tokens == 7
        assert reply.completion_tokens == 1

        to_worker.put(AbortMsg(uid=0))
        assert from_backend.socket.poll(5000)
        abort_msg = from_backend.get()
        assert isinstance(abort_msg, AbortBackendMsg)

        to_worker.put(ExitMsg())
        assert from_backend.socket.poll(5000)
        assert isinstance(from_backend.get(), ExitMsg)
        worker.join(timeout=5)
        assert not worker.is_alive()
    finally:
        to_worker.stop()
        from_backend.stop()
        from_frontend.stop()
        for path in (addr, backend_addr, frontend_addr):
            Path(path).unlink(missing_ok=True)
