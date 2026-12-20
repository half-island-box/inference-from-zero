"""ZMQ 消息封装：进程间只传序列化后的字节，不依赖 broker。

- PUSH/PULL：点对点管道，多个 PULL 端时自动负载均衡；
- PUB/SUB：一对多广播，用于 TP rank 之间同步控制消息。

``create=True`` 的一端负责 ``bind``，另一端 ``connect``。ZMQ 会在 connect 端
自动排队，因此两端启动顺序不需要严格同步。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

import msgpack
import zmq
import zmq.asyncio

T = TypeVar("T")


class _ZmqBase(Generic[T]):
    prefix = ""

    def __init__(self) -> None:
        self._closed = False

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.socket.close()  # type: ignore[attr-defined]
        self.context.term()  # type: ignore[attr-defined]

    def _bind_or_connect(self, addr: str, create: bool) -> None:
        # 退出时对端可能已经关闭；linger=0 保证 close/term 不会卡在未送达消息上
        self.socket.setsockopt(zmq.LINGER, 0)  # type: ignore[attr-defined]
        if create:
            self.socket.bind(addr)  # type: ignore[attr-defined]
        else:
            self.socket.connect(addr)  # type: ignore[attr-defined]


class ZmqPushQueue(_ZmqBase[T]):
    """PUSH 端：``put`` 一条消息，多个 PULL 订阅者时轮询分发。"""

    def __init__(
        self, addr: str, create: bool, encoder: Callable[[T], Any], *, ctx: Any = None
    ) -> None:
        super().__init__()
        self.context = ctx or zmq.Context()
        self.socket = self.context.socket(zmq.PUSH)
        self._bind_or_connect(addr, create)
        self.encoder = encoder

    def put(self, obj: T) -> None:
        self.socket.send(msgpack.packb(self.encoder(obj), use_bin_type=True), copy=False)


class ZmqPullQueue(_ZmqBase[T]):
    """PULL 端：阻塞 ``get``，或用 ``empty`` 做非阻塞轮询。"""

    def __init__(
        self, addr: str, create: bool, decoder: Callable[[Any], T], *, ctx: Any = None
    ) -> None:
        super().__init__()
        self.context = ctx or zmq.Context()
        self.socket = self.context.socket(zmq.PULL)
        self._bind_or_connect(addr, create)
        self.decoder = decoder

    def get(self) -> T:
        raw = self.socket.recv()
        return self.decoder(msgpack.unpackb(raw, raw=False))

    def get_raw(self) -> bytes:
        return self.socket.recv()

    def decode(self, raw: bytes) -> T:
        return self.decoder(msgpack.unpackb(raw, raw=False))

    def empty(self) -> bool:
        return self.socket.poll(timeout=0) == 0

    def poll(self, timeout_ms: int) -> bool:
        return self.socket.poll(timeout_ms) > 0


class ZmqPubQueue(_ZmqBase[T]):
    def __init__(
        self, addr: str, create: bool, encoder: Callable[[T], Any], *, ctx: Any = None
    ) -> None:
        super().__init__()
        self.context = ctx or zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self._bind_or_connect(addr, create)
        self.encoder = encoder

    def put(self, obj: T) -> None:
        self.socket.send(msgpack.packb(self.encoder(obj), use_bin_type=True), copy=False)


class ZmqSubQueue(_ZmqBase[T]):
    def __init__(
        self, addr: str, create: bool, decoder: Callable[[Any], T], *, ctx: Any = None
    ) -> None:
        super().__init__()
        self.context = ctx or zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self._bind_or_connect(addr, create)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self.decoder = decoder

    def get(self) -> T:
        raw = self.socket.recv()
        return self.decoder(msgpack.unpackb(raw, raw=False))

    def empty(self) -> bool:
        return self.socket.poll(timeout=0) == 0


class ZmqAsyncPushQueue(_ZmqBase[T]):
    """asyncio 版本：必须在事件循环内创建，socket 会绑定当前 loop。"""

    def __init__(
        self, addr: str, create: bool, encoder: Callable[[T], Any], *, ctx: Any = None
    ) -> None:
        super().__init__()
        self.context = ctx or zmq.asyncio.Context()
        self.socket = self.context.socket(zmq.PUSH)
        self._bind_or_connect(addr, create)
        self.encoder = encoder

    async def put(self, obj: T) -> None:
        await self.socket.send(msgpack.packb(self.encoder(obj), use_bin_type=True), copy=False)


class ZmqAsyncPullQueue(_ZmqBase[T]):
    def __init__(
        self, addr: str, create: bool, decoder: Callable[[Any], T], *, ctx: Any = None
    ) -> None:
        super().__init__()
        self.context = ctx or zmq.asyncio.Context()
        self.socket = self.context.socket(zmq.PULL)
        self._bind_or_connect(addr, create)
        self.decoder = decoder

    async def get(self) -> T:
        raw = await self.socket.recv()
        return self.decoder(msgpack.unpackb(raw, raw=False))


class ZmqAsyncSubQueue(_ZmqBase[T]):
    """asyncio 版本的 SUB 端，用于接收调度器广播的 stats 快照。"""

    def __init__(
        self, addr: str, create: bool, decoder: Callable[[Any], T], *, ctx: Any = None
    ) -> None:
        super().__init__()
        self.context = ctx or zmq.asyncio.Context()
        self.socket = self.context.socket(zmq.SUB)
        self._bind_or_connect(addr, create)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self.decoder = decoder

    async def get(self) -> T:
        raw = await self.socket.recv()
        return self.decoder(msgpack.unpackb(raw, raw=False))
