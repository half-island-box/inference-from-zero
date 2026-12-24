"""P2：API 服务 /stats /metrics、stats 订阅、usage 透传（CPU + 假后端）。"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path

import pytest

pytest.importorskip("zmq")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.message import (  # noqa: E402
    BaseFrontendMsg,
    BaseTokenizerMsg,
    TokenizeMsg,
    UserReply,
)
from minisgl.server import api_server  # noqa: E402
from minisgl.server.api_server import FrontendManager, OpenAICompletionRequest  # noqa: E402
from minisgl.server.args import ServerArgs  # noqa: E402
from minisgl.utils import (  # noqa: E402
    ZmqAsyncPullQueue,
    ZmqAsyncPushQueue,
    ZmqPubQueue,
)


def test_usage_dict() -> None:
    assert api_server._usage_dict(3, 2) == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
        "cached_prompt_tokens": 0,
    }
    assert api_server._usage_dict(3, 2, 1)["cached_prompt_tokens"] == 1


def test_stats_and_metrics_routes() -> None:
    state = FrontendManager(ServerArgs(stats_interval=0))
    api_server._GLOBAL_STATE = state
    try:
        assert asyncio.run(api_server.scheduler_stats()) == {"available": False}
        assert asyncio.run(api_server.engine_info()) == {"available": False}
        metrics = asyncio.run(api_server.prometheus_metrics())
        assert metrics.body.decode() == "# no scheduler stats available\n"

        state.update_stats(
            {
                "num_running_reqs": 2,
                "steps_total": 4,
                "kv_total_pages": 10,
                "kv_free_pages": 8,
                "kv_used_pages": 2,
                "engine": {"model": {"id": "m"}},
                "environment": {"gpu_model": "GPU"},
                "gpu_memory_total_bytes": 1024,
            }
        )
        stats = asyncio.run(api_server.scheduler_stats())
        assert stats["available"] is True
        assert stats["num_running_reqs"] == 2

        engine = asyncio.run(api_server.engine_info())
        assert engine["available"] is True
        assert engine["engine"] == {"model": {"id": "m"}}
        assert engine["environment"] == {"gpu_model": "GPU"}

        metrics = asyncio.run(api_server.prometheus_metrics())
        text = metrics.body.decode()
        assert "minisgl_num_running_reqs 2" in text
        assert "minisgl_steps_total 4" in text
        assert "minisgl_kv_used_pages 2" in text
        assert "text/plain" in metrics.media_type
    finally:
        api_server._GLOBAL_STATE = None


def test_frontend_receives_stats_over_zmq() -> None:
    async def scenario() -> None:
        suffix = f".pid={os.getpid()}-st{uuid.uuid4().hex[:6]}"
        config = ServerArgs(stats_interval=0.05, _unique_suffix=suffix)
        state = FrontendManager(config)
        await state.start()
        publisher = ZmqPubQueue(config.zmq_stats_addr, create=True, encoder=lambda x: x)
        try:
            for _ in range(100):
                publisher.put({"num_running_reqs": 5, "kv_used_pages": 7})
                await asyncio.sleep(0.02)
                if state.latest_stats is not None:
                    break
            assert state.latest_stats is not None
            assert state.latest_stats["available"] is True
            assert state.latest_stats["num_running_reqs"] == 5
            assert state.latest_stats["kv_used_pages"] == 7
        finally:
            publisher.stop()
            await state.shutdown()
            for addr in (config.zmq_frontend_addr, config.zmq_stats_addr):
                Path(addr.removeprefix("ipc://")).unlink(missing_ok=True)

    asyncio.run(scenario())


def _parse_sse(chunks: list[bytes]) -> list[dict]:
    events: list[dict] = []
    for raw in chunks:
        for line in raw.decode().splitlines():
            if not line.startswith("data: "):
                continue
            data = line[len("data: ") :]
            if data != "[DONE]":
                events.append(json.loads(data))
    return events


def test_stream_chat_usage_chunk() -> None:
    async def scenario() -> None:
        suffix = f".pid={os.getpid()}-st{uuid.uuid4().hex[:6]}"
        config = ServerArgs(stats_interval=0, _unique_suffix=suffix)
        state = FrontendManager(config)
        await state.start()
        backend_in = ZmqAsyncPullQueue(
            config.zmq_tokenizer_addr, create=True, decoder=BaseTokenizerMsg.decoder
        )
        backend_out = ZmqAsyncPushQueue(
            config.zmq_frontend_addr, create=False, encoder=BaseFrontendMsg.encoder
        )
        try:
            uid = state.new_user()
            await state.send_one(
                TokenizeMsg(uid=uid, text="hi", sampling_params=SamplingParams(max_tokens=2))
            )
            assert isinstance(await asyncio.wait_for(backend_in.get(), timeout=2.0), TokenizeMsg)

            generator = state.stream_chat_completions(uid, include_usage=True)
            await backend_out.put(UserReply(uid=uid, incremental_output="你", finished=False))
            await backend_out.put(
                UserReply(
                    uid=uid,
                    incremental_output="好",
                    finished=True,
                    prompt_tokens=3,
                    completion_tokens=2,
                    cached_tokens=2,
                )
            )
            events = _parse_sse([chunk async for chunk in generator])
            assert (
                "".join(
                    event["choices"][0]["delta"].get("content", "")
                    for event in events
                    if event["choices"]
                )
                == "你好"
            )
            assert any(event["choices"] for event in events if event["choices"][0]["finish_reason"])
            usage_events = [event for event in events if "usage" in event]
            assert len(usage_events) == 1
            assert usage_events[0]["choices"] == []
            assert usage_events[0]["usage"] == {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
                "cached_prompt_tokens": 2,
            }

            # 未请求 include_usage 时不额外发送 usage 帧
            uid2 = state.new_user()
            generator2 = state.stream_chat_completions(uid2, include_usage=False)
            await backend_out.put(
                UserReply(
                    uid=uid2,
                    incremental_output="x",
                    finished=True,
                    prompt_tokens=1,
                    completion_tokens=1,
                )
            )
            events2 = _parse_sse([chunk async for chunk in generator2])
            assert not any("usage" in event for event in events2)
        finally:
            await state.shutdown()
            backend_in.stop()
            backend_out.stop()
            for addr in (config.zmq_frontend_addr, config.zmq_tokenizer_addr):
                Path(addr.removeprefix("ipc://")).unlink(missing_ok=True)

    asyncio.run(scenario())


def test_non_stream_chat_returns_real_usage() -> None:
    async def scenario() -> None:
        suffix = f".pid={os.getpid()}-ns{uuid.uuid4().hex[:6]}"
        config = ServerArgs(stats_interval=0, _unique_suffix=suffix)
        state = FrontendManager(config)
        api_server._GLOBAL_STATE = state
        await state.start()
        backend_in = ZmqAsyncPullQueue(
            config.zmq_tokenizer_addr, create=True, decoder=BaseTokenizerMsg.decoder
        )
        backend_out = ZmqAsyncPushQueue(
            config.zmq_frontend_addr, create=False, encoder=BaseFrontendMsg.encoder
        )
        try:
            req = OpenAICompletionRequest(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=2,
                stream=False,
            )
            task = asyncio.create_task(api_server.chat_completions(req, None))  # type: ignore[arg-type]
            tokenize_msg = await asyncio.wait_for(backend_in.get(), timeout=2.0)
            assert isinstance(tokenize_msg, TokenizeMsg)
            uid = tokenize_msg.uid
            await backend_out.put(UserReply(uid=uid, incremental_output="a", finished=False))
            await backend_out.put(
                UserReply(
                    uid=uid,
                    incremental_output="b",
                    finished=True,
                    prompt_tokens=4,
                    completion_tokens=2,
                    cached_tokens=1,
                )
            )
            result = await asyncio.wait_for(task, timeout=2.0)
            assert result["choices"][0]["message"]["content"] == "ab"
            assert result["usage"] == {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
                "cached_prompt_tokens": 1,
            }
        finally:
            api_server._GLOBAL_STATE = None
            await state.shutdown()
            backend_in.stop()
            backend_out.stop()
            for addr in (config.zmq_frontend_addr, config.zmq_tokenizer_addr):
                Path(addr.removeprefix("ipc://")).unlink(missing_ok=True)

    asyncio.run(scenario())


def test_scheduler_io_usage_follows_finished_reply() -> None:
    import uuid

    from minisgl.message import DetokenizeMsg
    from minisgl.scheduler.io import SchedulerIO
    from minisgl.utils import ZmqPullQueue

    token = uuid.uuid4().hex[:8]
    backend_path = f"/tmp/minisgl-test-io-b-{os.getpid()}-{token}"
    detok_path = f"/tmp/minisgl-test-io-d-{os.getpid()}-{token}"
    io = SchedulerIO(f"ipc://{backend_path}", f"ipc://{detok_path}", create_detokenizer=True)
    consumer = ZmqPullQueue(
        f"ipc://{detok_path}", create=False, decoder=lambda data: BaseTokenizerMsg.decoder(data)
    )
    try:
        io.record_usage(7, 5, 3, 2)
        io.send_result([(7, 10, False, False)])
        first = consumer.get()
        io.send_result([(7, 11, True, False)])
        second = consumer.get()
        assert isinstance(first, DetokenizeMsg)
        assert isinstance(second, DetokenizeMsg)
        assert first.prompt_tokens == 0 and first.completion_tokens == 0
        assert second.finished is True
        assert second.prompt_tokens == 5
        assert second.completion_tokens == 3
        assert second.cached_tokens == 2

        # usage 已被取走，重复 finished 回复不会泄漏计数
        io.send_result([(7, 12, True, True)])
        third = consumer.get()
        assert isinstance(third, DetokenizeMsg)
        assert third.prompt_tokens == 0 and third.completion_tokens == 0
    finally:
        consumer.stop()
        io.close()
        for path in (backend_path, detok_path):
            Path(path).unlink(missing_ok=True)


def test_serve_forever_publishes_stats_and_exits() -> None:
    from minisgl.scheduler.io import serve_forever

    class FakeScheduler:
        is_idle = False

        def handle_message(self, msg) -> None:  # type: ignore[no-untyped-def]
            raise AssertionError("unexpected message")

        def step(self) -> bool:
            return False

        def stats_snapshot(self) -> dict:
            return {"available": True, "num_running_reqs": 1}

        def check_integrity(self) -> None:
            return

    class FakeIO:
        def __init__(self) -> None:
            self.calls = 0
            self.exit_sent = 0

        def receive(self, blocking: bool, timeout_ms: int | None = None) -> list:
            self.calls += 1
            if self.calls == 1:
                return []
            raise KeyboardInterrupt

        def send_exit(self) -> None:
            self.exit_sent += 1

    class FakePublisher:
        def __init__(self) -> None:
            self.messages: list[dict] = []

        def put(self, msg: dict) -> None:
            self.messages.append(msg)

    scheduler = FakeScheduler()
    io = FakeIO()
    publisher = FakePublisher()
    with pytest.raises(KeyboardInterrupt):
        serve_forever(
            scheduler,  # type: ignore[arg-type]
            io,  # type: ignore[arg-type]
            stats_publisher=publisher,
            stats_interval_s=0.01,
        )
    assert io.exit_sent == 1
    assert publisher.messages
    assert publisher.messages[0]["num_running_reqs"] == 1
