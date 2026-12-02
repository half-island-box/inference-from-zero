"""阶段 6：消息序列化往返（dataclass + 一维 CPU tensor）。"""

from __future__ import annotations

import msgpack
import pytest

torch = pytest.importorskip("torch")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.message import (  # noqa: E402
    AbortBackendMsg,
    AbortMsg,
    BaseBackendMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchBackendMsg,
    BatchFrontendMsg,
    DetokenizeMsg,
    ExitMsg,
    TokenizeMsg,
    UserMsg,
    UserReply,
)


def _roundtrip(encoder: object, decoder: object, msg: object) -> object:
    raw = msgpack.packb(encoder(msg), use_bin_type=True)  # type: ignore[operator]
    return decoder(msgpack.unpackb(raw, raw=False))  # type: ignore[operator]


def test_tokenize_msg_roundtrip() -> None:
    params = SamplingParams(temperature=0.7, top_k=5, top_p=0.9, max_tokens=32)
    msg = TokenizeMsg(uid=3, text="hello", sampling_params=params)
    decoded = _roundtrip(BaseTokenizerMsg.encoder, BaseTokenizerMsg.decoder, msg)
    assert decoded == msg
    assert isinstance(decoded.sampling_params, SamplingParams)


def test_tokenize_msg_chat_template_roundtrip() -> None:
    msg = TokenizeMsg(
        uid=4,
        text=[{"role": "user", "content": "你好"}],
        sampling_params=SamplingParams(),
    )
    decoded = _roundtrip(BaseTokenizerMsg.encoder, BaseTokenizerMsg.decoder, msg)
    assert decoded.text == msg.text


def test_user_msg_tensor_roundtrip() -> None:
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    msg = UserMsg(uid=7, input_ids=ids, sampling_params=SamplingParams())
    decoded = _roundtrip(BaseBackendMsg.encoder, BaseBackendMsg.decoder, msg)
    assert torch.equal(decoded.input_ids, ids)
    assert decoded.input_ids.dtype == torch.int32
    assert decoded.input_ids.is_cpu


def test_batch_messages_roundtrip() -> None:
    backend = BatchBackendMsg(
        data=[
            AbortBackendMsg(uid=1),
            ExitMsg(),
            UserMsg(1, torch.tensor([9], dtype=torch.int32), SamplingParams()),
        ]
    )
    decoded = _roundtrip(BaseBackendMsg.encoder, BaseBackendMsg.decoder, backend)
    assert [type(item) for item in decoded.data] == [type(item) for item in backend.data]

    frontend = BatchFrontendMsg(
        data=[UserReply(uid=1, incremental_output="你好", finished=False), UserReply(2, "", True)]
    )
    decoded_frontend = _roundtrip(BaseFrontendMsg.encoder, BaseFrontendMsg.decoder, frontend)
    assert decoded_frontend.data[0].incremental_output == "你好"
    assert decoded_frontend.data[1].finished


def test_detokenize_and_abort_roundtrip() -> None:
    for msg in (DetokenizeMsg(uid=5, next_token=42, finished=True), AbortMsg(uid=5)):
        decoded = _roundtrip(BaseTokenizerMsg.encoder, BaseTokenizerMsg.decoder, msg)
        assert decoded == msg


def test_rejects_multidimensional_tensor() -> None:
    msg = UserMsg(0, torch.zeros(2, 2, dtype=torch.int32), SamplingParams())
    with pytest.raises(AssertionError):
        BaseBackendMsg.encoder(msg)
