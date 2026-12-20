"""阶段 6：ZMQ 封装在本机 ipc:// 上的收发语义。"""

from __future__ import annotations

import asyncio
import os
import time

import pytest

zmq = pytest.importorskip("zmq")

from minisgl.utils import (  # noqa: E402
    ZmqAsyncPullQueue,
    ZmqAsyncPushQueue,
    ZmqPubQueue,
    ZmqPullQueue,
    ZmqPushQueue,
    ZmqSubQueue,
)


def _addr(name: str) -> tuple[str, str]:
    # ipc 路径上限 103 字节，pytest 的 tmp_path 在 macOS 上会超长
    path = f"/tmp/minisgl-test-{os.getpid()}-{name}"
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    return f"ipc://{path}", path


def _cleanup(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _encoder(value: dict) -> dict:
    return value


def _decoder(value: dict) -> dict:
    return value


def test_push_pull_roundtrip() -> None:
    addr, path = _addr("push")
    publisher = ZmqPushQueue(addr, create=True, encoder=_encoder)
    consumer = ZmqPullQueue(addr, create=False, decoder=_decoder)
    try:
        assert consumer.empty()
        assert consumer.poll(10) is False
        publisher.put({"uid": 1, "text": "你好"})
        assert consumer.poll(1000) is True
        publisher.put({"uid": 2})
        assert consumer.get() == {"uid": 1, "text": "你好"}
        assert consumer.get() == {"uid": 2}
        assert consumer.empty()
    finally:
        consumer.stop()
        publisher.stop()
        _cleanup(path)


def test_pub_sub_roundtrip() -> None:
    addr, path = _addr("pub")
    publisher = ZmqPubQueue(addr, create=True, encoder=_encoder)
    subscriber = ZmqSubQueue(addr, create=False, decoder=_decoder)
    try:
        # PUB/SUB 是慢连接：订阅握手完成前发送的消息会丢失，重试几次
        for _ in range(20):
            publisher.put({"rank": 0})
            if subscriber.socket.poll(100):
                break
            time.sleep(0.05)
        assert subscriber.get() == {"rank": 0}
    finally:
        subscriber.stop()
        publisher.stop()
        _cleanup(path)


def test_async_push_pull_roundtrip() -> None:
    addr, path = _addr("async")

    async def scenario() -> None:
        publisher = ZmqAsyncPushQueue(addr, create=True, encoder=_encoder)
        consumer = ZmqAsyncPullQueue(addr, create=False, decoder=_decoder)
        try:
            await publisher.put({"ok": True})
            assert await asyncio.wait_for(consumer.get(), timeout=2.0) == {"ok": True}
        finally:
            consumer.stop()
            publisher.stop()

    try:
        asyncio.run(scenario())
    finally:
        _cleanup(path)
