"""Tokenizer/Detokenizer worker：一个进程同时处理两个方向的文本转换。"""

from __future__ import annotations

import multiprocessing as mp
from typing import Any

import torch

from minisgl.message import (
    AbortBackendMsg,
    AbortMsg,
    BaseBackendMsg,
    BaseFrontendMsg,
    BatchBackendMsg,
    BatchFrontendMsg,
    BatchTokenizerMsg,
    DetokenizeMsg,
    ExitMsg,
    ProfileBackendMsg,
    ProfileMsg,
    TokenizeMsg,
    UserMsg,
    UserReply,
)
from minisgl.utils import ZmqPullQueue, ZmqPushQueue, init_logger, load_tokenizer

from .detokenize import DetokenizeManager
from .tokenize import TokenizeManager


def _unwrap(msg: Any) -> list[Any]:
    if isinstance(msg, BatchTokenizerMsg):
        return list(msg.data)
    return [msg]


@torch.inference_mode()
def tokenize_worker(
    *,
    tokenizer_path: str,
    addr: str,
    create: bool,
    backend_addr: str,
    frontend_addr: str,
    local_bs: int = 1,
    tokenizer_id: int = -1,
    model_source: str = "modelscope",
    ack_queue: mp.Queue | None = None,
) -> None:
    """收 Tokenize/Abort/Detokenize/Exit，转发到 backend 或 frontend。"""
    logger = init_logger(__name__, f"tokenizer_{tokenizer_id}")
    recv_listener = ZmqPullQueue(addr, create=create, decoder=BatchTokenizerMsg.decoder)
    send_backend = ZmqPushQueue(backend_addr, create=False, encoder=BaseBackendMsg.encoder)
    send_frontend = ZmqPushQueue(frontend_addr, create=False, encoder=BaseFrontendMsg.encoder)

    if local_bs < 1:
        raise ValueError("local_bs must be >= 1")
    tokenizer = load_tokenizer(tokenizer_path, model_source)
    tokenize_manager = TokenizeManager(tokenizer)
    detokenize_manager = DetokenizeManager(tokenizer)

    if ack_queue is not None:
        ack_queue.put(f"Tokenizer server {tokenizer_id} is ready")
    logger.info("Tokenizer worker ready (addr=%s)", addr)

    try:
        while True:
            pending: list[Any] = _unwrap(recv_listener.get())
            while len(pending) < local_bs and not recv_listener.empty():
                pending.extend(_unwrap(recv_listener.get()))

            detokenize_msgs = [m for m in pending if isinstance(m, DetokenizeMsg)]
            tokenize_msgs = [m for m in pending if isinstance(m, TokenizeMsg)]
            abort_msgs = [m for m in pending if isinstance(m, AbortMsg)]
            profile_msgs = [m for m in pending if isinstance(m, ProfileMsg)]
            exit_msgs = [m for m in pending if isinstance(m, ExitMsg)]
            known = (
                len(detokenize_msgs)
                + len(tokenize_msgs)
                + len(abort_msgs)
                + len(profile_msgs)
                + len(exit_msgs)
            )
            if known != len(pending):
                logger.error("Unknown message types: %s", [type(m) for m in pending])
                raise NotImplementedError

            if detokenize_msgs:
                texts = detokenize_manager.detokenize(detokenize_msgs)
                replies: list[BaseFrontendMsg] = [
                    UserReply(
                        uid=msg.uid,
                        incremental_output=text,
                        finished=msg.finished,
                        prompt_tokens=msg.prompt_tokens,
                        completion_tokens=msg.completion_tokens,
                        cached_tokens=msg.cached_tokens,
                    )
                    for msg, text in zip(detokenize_msgs, texts, strict=True)
                ]
                _send_maybe_batch(send_frontend, replies, BatchFrontendMsg)

            if tokenize_msgs:
                tensors = tokenize_manager.tokenize(tokenize_msgs)
                user_msgs: list[BaseBackendMsg] = [
                    UserMsg(uid=msg.uid, input_ids=ids, sampling_params=msg.sampling_params)
                    for msg, ids in zip(tokenize_msgs, tensors, strict=True)
                ]
                _send_maybe_batch(send_backend, user_msgs, BatchBackendMsg)

            if abort_msgs:
                for msg in abort_msgs:
                    # tokenizer 侧也要清理状态，避免被 abort 的请求泄漏 decode_map
                    detokenize_manager.abort(msg.uid)
                _send_maybe_batch(
                    send_backend,
                    [AbortBackendMsg(uid=msg.uid) for msg in abort_msgs],
                    BatchBackendMsg,
                )

            if profile_msgs:
                _send_maybe_batch(
                    send_backend,
                    [
                        ProfileBackendMsg(action=msg.action, trace_dir=msg.trace_dir)
                        for msg in profile_msgs
                    ],
                    BatchBackendMsg,
                )

            if exit_msgs:
                send_backend.put(ExitMsg())
                logger.info("Tokenizer worker exiting")
                break
    except KeyboardInterrupt:
        logger.info("Tokenizer worker interrupted")
    finally:
        recv_listener.stop()
        send_backend.stop()
        send_frontend.stop()


def _send_maybe_batch(sender: Any, messages: list[Any], batch_cls: Any) -> None:
    payload = batch_cls(data=messages) if len(messages) > 1 else messages[0]
    sender.put(payload)
