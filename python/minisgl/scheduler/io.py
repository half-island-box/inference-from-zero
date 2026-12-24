"""Scheduler 侧 ZMQ 收发与常驻服务循环。

数据流（单机、无 TP）：

    tokenizer --PUSH--> [backend_addr] --PULL--> Scheduler
    Scheduler --PUSH--> [detokenizer_addr] --PULL--> tokenizer/detokenizer
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from minisgl.env import ENV
from minisgl.message import (
    BaseBackendMsg,
    BaseTokenizerMsg,
    BatchBackendMsg,
    BatchTokenizerMsg,
    DetokenizeMsg,
    ExitMsg,
)
from minisgl.utils import ZmqPullQueue, ZmqPushQueue, init_logger

if TYPE_CHECKING:
    from .scheduler import Scheduler


class SchedulerIO:
    def __init__(
        self,
        backend_addr: str,
        detokenizer_addr: str,
        *,
        create_detokenizer: bool,
    ) -> None:
        self.recv = ZmqPullQueue(backend_addr, create=True, decoder=BaseBackendMsg.decoder)
        self._usage: dict[int, tuple[int, int, int]] = {}
        # ExitMsg 也走这条通道，所以队列元素类型放宽为 Any
        self.send: ZmqPushQueue[Any] = ZmqPushQueue(
            detokenizer_addr, create=create_detokenizer, encoder=BaseTokenizerMsg.encoder
        )

    def receive(self, blocking: bool, timeout_ms: int | None = None) -> list[BaseBackendMsg]:
        raw: list[BaseBackendMsg] = []
        if blocking:
            if timeout_ms is not None and not self.recv.poll(timeout_ms):
                return []
            raw.append(self.recv.get())
        while not self.recv.empty():
            raw.append(self.recv.get())

        messages: list[BaseBackendMsg] = []
        for msg in raw:
            if isinstance(msg, BatchBackendMsg):
                messages.extend(msg.data)
            else:
                messages.append(msg)
        return messages

    def record_usage(
        self,
        uid: int,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> None:
        """Scheduler 完成请求时回调；结果随最后一个 DetokenizeMsg 发给前端。"""
        self._usage[uid] = (prompt_tokens, completion_tokens, cached_tokens)

    def send_result(self, replies: list[tuple[int, int, bool, bool]]) -> None:
        # (uid, next_token, finished, skip_token) -> DetokenizeMsg
        msgs: list[BaseTokenizerMsg] = []
        for uid, token, finished, skip in replies:
            prompt_tokens = completion_tokens = cached_tokens = 0
            if finished:
                prompt_tokens, completion_tokens, cached_tokens = self._usage.pop(uid, (0, 0, 0))
            msgs.append(
                DetokenizeMsg(
                    uid=uid,
                    next_token=token,
                    finished=finished,
                    skip_token=skip,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens,
                )
            )
        if len(msgs) > 1:
            self.send.put(BatchTokenizerMsg(data=msgs))
        elif msgs:
            self.send.put(msgs[0])

    def send_exit(self) -> None:
        self.send.put(ExitMsg())

    def close(self) -> None:
        self.recv.stop()
        self.send.stop()


def serve_forever(
    scheduler: Scheduler,
    io: SchedulerIO,
    *,
    stats_publisher: Any = None,
    stats_interval_s: float = 0.2,
) -> None:
    """调度器常驻循环：有请求时轮询消息，空闲时阻塞等待并定期广播 stats。"""
    logger = init_logger(__name__)
    if stats_interval_s <= 0:
        stats_publisher = None
    last_publish = 0.0

    def publish(force: bool = False) -> None:
        nonlocal last_publish
        if stats_publisher is None:
            return
        now = time.monotonic()
        if not force and now - last_publish < stats_interval_s:
            return
        last_publish = now
        try:
            stats_publisher.put(scheduler.stats_snapshot())
        except Exception:  # pragma: no cover - 统计失败不能影响调度
            logger.exception("failed to publish scheduler stats")

    publish(force=True)
    if getattr(scheduler, "overlap_enabled", False) and hasattr(scheduler, "overlap_loop"):
        data: Any = None
        received = False
        previous_receiver = getattr(scheduler, "receive_messages", None)

        def receive_messages(blocking: bool) -> list[BaseBackendMsg]:
            nonlocal received
            timeout_ms = (
                int(stats_interval_s * 1000) if blocking and stats_publisher is not None else None
            )
            messages = io.receive(blocking=blocking, timeout_ms=timeout_ms)
            if messages:
                received = True
            return messages

        scheduler.receive_messages = receive_messages  # type: ignore[attr-defined]
        try:
            while True:
                previous_data = data
                try:
                    data = scheduler.overlap_loop(data)
                except KeyboardInterrupt:
                    logger.info("Scheduler received exit signal")
                    io.send_exit()
                    raise
                had_messages = received
                received = False
                publish(force=had_messages or scheduler.is_idle)
                if data is not None or previous_data is not None:
                    continue
                if scheduler.is_idle:
                    continue
                if not had_messages:
                    # 有 pending 但暂时无法准入（显存/槽位不足），稍等避免空转
                    time.sleep(0.001)
        finally:
            scheduler.receive_messages = previous_receiver  # type: ignore[attr-defined]

    while True:
        blocking = scheduler.is_idle
        if blocking and ENV.CHECK_INTEGRITY:
            scheduler.check_integrity()
        timeout_ms = (
            int(stats_interval_s * 1000) if blocking and stats_publisher is not None else None
        )
        try:
            messages = io.receive(blocking=blocking, timeout_ms=timeout_ms)
            for msg in messages:
                scheduler.handle_message(msg)
        except KeyboardInterrupt:
            logger.info("Scheduler received exit signal")
            io.send_exit()
            raise

        if messages:
            publish(force=True)
        if scheduler.step():
            publish(force=scheduler.is_idle)
            continue
        if scheduler.is_idle:
            publish(force=timeout_ms is not None)
            continue
        # 有 pending 但暂时无法准入（显存/槽位不足），稍等避免空转
        time.sleep(0.001)
