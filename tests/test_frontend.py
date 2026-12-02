"""阶段 6：API 前端与（假）tokenizer 后端之间的 ZMQ 往返。"""

from __future__ import annotations

import asyncio

import pytest

zmq = pytest.importorskip("zmq")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.message import (  # noqa: E402
    AbortMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    TokenizeMsg,
    UserReply,
)
from minisgl.server.api_server import FrontendManager  # noqa: E402
from minisgl.server.args import ServerArgs  # noqa: E402
from minisgl.utils import ZmqAsyncPullQueue, ZmqAsyncPushQueue  # noqa: E402


def test_frontend_roundtrip_with_fake_backend() -> None:
    async def scenario() -> None:
        config = ServerArgs()
        state = FrontendManager(config)
        await state.start()

        # 假后端：接收 TokenizeMsg，返回两个增量 UserReply
        backend_in = ZmqAsyncPullQueue(
            config.zmq_tokenizer_addr, create=True, decoder=BaseTokenizerMsg.decoder
        )
        backend_out = ZmqAsyncPushQueue(
            config.zmq_frontend_addr, create=False, encoder=BaseFrontendMsg.encoder
        )
        try:
            uid = state.new_user()
            await state.send_one(
                TokenizeMsg(uid=uid, text="hello", sampling_params=SamplingParams(max_tokens=2))
            )
            received = await asyncio.wait_for(backend_in.get(), timeout=2.0)
            assert isinstance(received, TokenizeMsg)
            assert received.uid == uid

            await backend_out.put(UserReply(uid=uid, incremental_output="你", finished=False))
            await backend_out.put(UserReply(uid=uid, incremental_output="好", finished=True))

            pieces = []
            async for ack in state.wait_for_ack(uid):
                pieces.append(ack.incremental_output)
            assert "".join(pieces) == "你好"
            assert uid not in state.ack_map

            # 客户端断开：前端注入 finished，同时给后端发 AbortMsg
            abort_uid = state.new_user()
            await state.abort_user(abort_uid)
            abort_msg = await asyncio.wait_for(backend_in.get(), timeout=2.0)
            assert isinstance(abort_msg, AbortMsg)
            acks = [ack async for ack in state.wait_for_ack(abort_uid)]
            assert acks and acks[-1].finished
            assert abort_uid not in state.ack_map
        finally:
            await state.shutdown()
            backend_in.stop()
            backend_out.stop()

    asyncio.run(scenario())
