"""Scheduler 侧 ZMQ 收发与常驻服务循环。

数据流（单机、无 TP）：

    tokenizer --PUSH--> [backend_addr] --PULL--> Scheduler
    Scheduler --PUSH--> [detokenizer_addr] --PULL--> tokenizer/detokenizer
"""

from __future__ import annotations

import time
from typing import Any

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
        # ExitMsg 也走这条通道，所以队列元素类型放宽为 Any
        self.send: ZmqPushQueue[Any] = ZmqPushQueue(
            detokenizer_addr, create=create_detokenizer, encoder=BaseTokenizerMsg.encoder
        )

    def receive(self, blocking: bool) -> list[BaseBackendMsg]:
        raw: list[BaseBackendMsg] = []
        if blocking:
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

    def send_result(self, replies: list[tuple[int, int, bool, bool]]) -> None:
        # (uid, next_token, finished, skip_token) -> DetokenizeMsg
        msgs: list[BaseTokenizerMsg] = [
            DetokenizeMsg(uid=uid, next_token=token, finished=finished, skip_token=skip)
            for uid, token, finished, skip in replies
        ]
        if len(msgs) > 1:
            self.send.put(BatchTokenizerMsg(data=msgs))
        elif msgs:
            self.send.put(msgs[0])

    def send_exit(self) -> None:
        self.send.put(ExitMsg())

    def close(self) -> None:
        self.recv.stop()
        self.send.stop()


def serve_forever(scheduler: Scheduler, io: SchedulerIO) -> None:
    """调度器常驻循环：有请求时轮询消息，没有请求时阻塞等待。"""
    logger = init_logger(__name__)
    while True:
        blocking = scheduler.is_idle
        if blocking and ENV.CHECK_INTEGRITY:
            scheduler.check_integrity()
        try:
            for msg in io.receive(blocking=blocking):
                scheduler.handle_message(msg)
        except KeyboardInterrupt:
            logger.info("Scheduler received exit signal")
            io.send_exit()
            raise

        if scheduler.step():
            continue
        if scheduler.is_idle:
            continue
        # 有 pending 但暂时无法准入（显存/槽位不足），稍等避免空转
        time.sleep(0.001)
