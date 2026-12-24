"""FastAPI 前端：OpenAI 兼容接口 + SSE 流式输出 + 交互式 shell。

API 进程只做网络与请求编排：tokenize/detokenize 在独立进程，GPU 推理在
scheduler 进程，三者通过 ZMQ 通信。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from minisgl.core import SamplingParams
from minisgl.message import (
    AbortMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchFrontendMsg,
    ExitMsg,
    ProfileMsg,
    TokenizeMsg,
    UserReply,
)
from minisgl.metrics import render_prometheus
from minisgl.utils import ZmqAsyncPullQueue, ZmqAsyncPushQueue, ZmqAsyncSubQueue, init_logger

from .args import ServerArgs

logger = init_logger(__name__, "frontend")
_GLOBAL_STATE: FrontendManager | None = None


def get_global_state() -> FrontendManager:
    assert _GLOBAL_STATE is not None, "global frontend state is not initialized"
    return _GLOBAL_STATE


def _unwrap_reply(msg: BaseFrontendMsg) -> list[UserReply]:
    if isinstance(msg, BatchFrontendMsg):
        return [item for item in msg.data if isinstance(item, UserReply)]
    assert isinstance(msg, UserReply)
    return [msg]


# ---------------------------------------------------------------------- 请求体
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 16
    ignore_eos: bool = False


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class StreamOptions(BaseModel):
    include_usage: bool = False


class OpenAICompletionRequest(BaseModel):
    model: str = ""
    prompt: str | None = None
    messages: list[Message] | None = None

    max_tokens: int = 16
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    n: int = 1
    stream: bool = False
    ignore_eos: bool = False
    stream_options: StreamOptions | None = None


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "inference-from-zero"
    root: str


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelCard] = Field(default_factory=list)


class ProfileRequest(BaseModel):
    trace_dir: str | None = None


# ---------------------------------------------------------------------- 前端状态
# 负责server到to kenizer的通信，维护用户请求的状态，
# 处理来自tokenizer的回复，并提供流式输出给客户端。
@dataclass
class FrontendManager:
    config: ServerArgs
    send_tokenizer: ZmqAsyncPushQueue[Any] | None = None
    recv_tokenizer: ZmqAsyncPullQueue[BaseFrontendMsg] | None = None
    uid_counter: int = 0
    ack_map: dict[int, list[UserReply]] = field(
        default_factory=dict
    )  # uid -> list[UserReply] 按uid存放各自回复
    event_map: dict[int, asyncio.Event] = field(
        default_factory=dict
    )  # uid -> asyncio.Event 通知等结果的协程
    listener: asyncio.Task | None = None
    stats_queue: ZmqAsyncSubQueue[Any] | None = None
    stats_listener: asyncio.Task | None = None
    latest_stats: dict[str, Any] | None = None
    closed: bool = False

    async def start(self) -> None:
        # socket 必须在事件循环内创建，否则绑定到错误的 loop
        self.recv_tokenizer = ZmqAsyncPullQueue(
            self.config.zmq_frontend_addr, create=True, decoder=BaseFrontendMsg.decoder
        )
        self.send_tokenizer = ZmqAsyncPushQueue(
            self.config.zmq_tokenizer_addr,
            create=self.config.frontend_create_tokenizer_link,
            encoder=BaseTokenizerMsg.encoder,
        )
        self.listener = asyncio.create_task(self._listen())
        if self.config.stats_interval > 0:
            self.stats_queue = ZmqAsyncSubQueue(
                self.config.zmq_stats_addr, create=False, decoder=lambda data: data
            )
            self.stats_listener = asyncio.create_task(self._listen_stats())

    def update_stats(self, snapshot: dict[str, Any]) -> None:
        data = dict(snapshot)
        data.setdefault("available", True)
        self.latest_stats = data

    async def _listen_stats(self) -> None:
        assert self.stats_queue is not None
        while True:
            stats = await self.stats_queue.get()
            if isinstance(stats, dict):
                self.update_stats(stats)

    async def _listen(self) -> None:
        assert self.recv_tokenizer is not None
        while True:
            msg = await self.recv_tokenizer.get()
            for reply in _unwrap_reply(msg):
                if reply.uid not in self.ack_map:
                    continue
                self.ack_map[reply.uid].append(reply)
                self.event_map[reply.uid].set()

    def new_user(self) -> int:
        uid = self.uid_counter
        self.uid_counter += 1
        self.ack_map[uid] = []
        self.event_map[uid] = asyncio.Event()
        return uid

    async def send_one(self, msg: Any) -> None:
        assert self.send_tokenizer is not None, "frontend has not been started"
        await self.send_tokenizer.put(msg)

    async def wait_for_ack(self, uid: int) -> AsyncIterator[UserReply]:
        event = self.event_map.get(uid)
        if event is None:
            return
        while True:
            await event.wait()
            event.clear()
            pending = self.ack_map.get(uid, [])
            self.ack_map[uid] = []
            ack: UserReply | None = None
            for ack in pending:
                yield ack
            if ack is not None and ack.finished:
                break
        self.ack_map.pop(uid, None)
        self.event_map.pop(uid, None)

    async def abort_user(self, uid: int) -> None:
        """客户端断开：用一个 finished 回复结束流，并通知后端释放资源。"""
        if uid not in self.event_map and uid not in self.ack_map:
            return
        event = self.event_map.get(uid)
        if event is not None:
            # 注入结束标记，让正在等待的 wait_for_ack 立即返回并清理 uid
            self.ack_map.setdefault(uid, []).append(UserReply(uid, "", True))
            event.set()
        logger.info("aborting request %d", uid)
        try:
            await self.send_one(AbortMsg(uid=uid))
        except Exception:  # pragma: no cover - 关闭过程中 socket 可能已失效
            logger.warning("failed to send abort for %d", uid)

    async def _watch_disconnect(self, request: Request, uid: int) -> None:
        # 请求长时间没有输出时，也能及时发现客户端断开
        while True:
            await asyncio.sleep(0.5)
            if await request.is_disconnected():
                await self.abort_user(uid)
                return

    async def stream_with_cancellation(
        self, generator: AsyncIterator[bytes], request: Request, uid: int
    ) -> AsyncIterator[bytes]:
        watcher = asyncio.create_task(self._watch_disconnect(request, uid))
        try:
            async for chunk in generator:
                yield chunk
        except asyncio.CancelledError:
            # Starlette 的 disconnect 监听可能先于 watcher 拿到事件
            asyncio.create_task(self.abort_user(uid))
            raise
        finally:
            watcher.cancel()
            try:
                await watcher
            except asyncio.CancelledError:
                pass

    async def stream_generate(self, uid: int) -> AsyncIterator[bytes]:
        async for ack in self.wait_for_ack(uid):
            if ack.incremental_output:
                payload = json.dumps({"text": ack.incremental_output}, ensure_ascii=False)
                yield f"data: {payload}\n\n".encode()
            if ack.finished:
                break
        yield b"data: [DONE]\n\n"

    async def stream_chat_completions(
        self, uid: int, *, include_usage: bool = False
    ) -> AsyncIterator[bytes]:
        first_chunk = True
        prompt_tokens = completion_tokens = cached_tokens = 0
        async for ack in self.wait_for_ack(uid):
            if ack.prompt_tokens:
                prompt_tokens = ack.prompt_tokens
            if ack.completion_tokens:
                completion_tokens = ack.completion_tokens
            if ack.cached_tokens:
                cached_tokens = ack.cached_tokens
            delta: dict[str, str] = {}
            if first_chunk:
                delta["role"] = "assistant"
                first_chunk = False
            if ack.incremental_output:
                delta["content"] = ack.incremental_output
            chunk = {
                "id": f"chatcmpl-{uid}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode()
            if ack.finished:
                break

        end_chunk = {
            "id": f"chatcmpl-{uid}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n".encode()
        if include_usage:
            usage_chunk = {
                "id": f"chatcmpl-{uid}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "choices": [],
                "usage": _usage_dict(prompt_tokens, completion_tokens, cached_tokens),
            }
            yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    def _exit_count(self) -> int:
        return 1 if self.config.share_tokenizer else max(self.config.num_tokenizer, 1)

    async def shutdown(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            for _ in range(self._exit_count()):
                await self.send_one(ExitMsg())
            await asyncio.sleep(0.05)
        except Exception:  # pragma: no cover
            logger.warning("failed to send exit message")
        if self.listener is not None:
            self.listener.cancel()
            await asyncio.gather(self.listener, return_exceptions=True)
        if self.stats_listener is not None:
            self.stats_listener.cancel()
            await asyncio.gather(self.stats_listener, return_exceptions=True)
        if self.recv_tokenizer is not None:
            self.recv_tokenizer.stop()
        if self.send_tokenizer is not None:
            self.send_tokenizer.stop()
        if self.stats_queue is not None:
            self.stats_queue.stop()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state = get_global_state()
    await state.start()
    try:
        yield
    finally:
        await state.shutdown()


app = FastAPI(title="inference-from-zero", version="0.1.0", lifespan=lifespan)


def _usage_dict(
    prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0
) -> dict[str, int]:
    return {
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
        "cached_prompt_tokens": int(cached_tokens),
    }


def _sampling_params(
    max_tokens: int, temperature: float, top_k: int, top_p: float, ignore_eos: bool
) -> SamplingParams:
    return SamplingParams(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        ignore_eos=ignore_eos,
        max_tokens=max_tokens,
    )


@app.get("/v1")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/stats")
async def scheduler_stats() -> dict[str, Any]:
    state = get_global_state()
    if state.latest_stats is None:
        return {"available": False}
    return state.latest_stats


@app.get("/api/engine")
async def engine_info() -> dict[str, Any]:
    state = get_global_state()
    latest = state.latest_stats
    if latest is None:
        return {"available": False}
    return {
        "available": True,
        "engine": latest.get("engine"),
        "environment": latest.get("environment"),
        "gpu_memory_total_bytes": latest.get("gpu_memory_total_bytes"),
        "gpu_memory_free_bytes": latest.get("gpu_memory_free_bytes"),
    }


@app.post("/start_profile")
async def start_profile(req: ProfileRequest | None = None) -> dict[str, Any]:
    state = get_global_state()
    trace_dir = req.trace_dir if req is not None else None
    await state.send_one(ProfileMsg(action="start", trace_dir=trace_dir))
    return {"status": "requested", "action": "start", "trace_dir": trace_dir}


@app.post("/stop_profile")
async def stop_profile() -> dict[str, Any]:
    state = get_global_state()
    await state.send_one(ProfileMsg(action="stop"))
    latest = state.latest_stats or {}
    return {
        "status": "requested",
        "action": "stop",
        "trace_path": latest.get("profile_trace_path"),
    }


@app.get("/metrics")
async def prometheus_metrics() -> Response:
    state = get_global_state()
    return Response(
        content=render_prometheus(state.latest_stats),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/generate")
async def generate(req: GenerateRequest, request: Request) -> StreamingResponse:
    state = get_global_state()
    uid = state.new_user()  # 请求分配uid
    await state.send_one(
        TokenizeMsg(
            uid=uid,
            text=req.prompt,
            sampling_params=_sampling_params(req.max_tokens, 0.0, -1, 1.0, req.ignore_eos),
        )
    )
    return StreamingResponse(
        state.stream_with_cancellation(state.stream_generate(uid), request, uid),
        media_type="text/event-stream",
    )


@app.post("/v1/chat/completions")
async def chat_completions(req: OpenAICompletionRequest, request: Request) -> object:
    if req.n != 1:
        raise HTTPException(status_code=400, detail="only n=1 is supported")
    state = get_global_state()
    if req.messages:
        prompt: str | list[dict[str, str]] = [msg.model_dump() for msg in req.messages]
    elif req.prompt is not None:
        prompt = req.prompt
    else:
        raise HTTPException(status_code=400, detail="either 'messages' or 'prompt' is required")

    uid = state.new_user()
    await state.send_one(
        TokenizeMsg(
            uid=uid,
            text=prompt,
            sampling_params=_sampling_params(
                req.max_tokens, req.temperature, req.top_k, req.top_p, req.ignore_eos
            ),
        )
    )

    if req.stream:
        include_usage = bool(req.stream_options and req.stream_options.include_usage)
        return StreamingResponse(
            state.stream_with_cancellation(
                state.stream_chat_completions(uid, include_usage=include_usage), request, uid
            ),
            media_type="text/event-stream",
        )

    content = ""
    finish_reason = "stop"
    prompt_tokens = completion_tokens = cached_tokens = 0
    async for ack in state.wait_for_ack(uid):
        content += ack.incremental_output
        if ack.prompt_tokens:
            prompt_tokens = ack.prompt_tokens
        if ack.completion_tokens:
            completion_tokens = ack.completion_tokens
        if ack.cached_tokens:
            cached_tokens = ack.cached_tokens
        if ack.finished:
            finish_reason = "stop"
            break
    return {
        "id": f"chatcmpl-{uid}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": _usage_dict(prompt_tokens, completion_tokens, cached_tokens),
    }


@app.get("/v1/models")
async def available_models() -> ModelList:
    state = get_global_state()
    return ModelList(data=[ModelCard(id=state.config.model_path, root=state.config.model_path)])


# ---------------------------------------------------------------------- shell
async def shell() -> None:
    state = get_global_state()
    history: list[tuple[str, str]] = []
    print("交互式 shell：/reset 清空历史，/exit 退出")
    while True:
        try:
            line = (await asyncio.to_thread(input, "you > ")).strip()
        except EOFError:
            break
        if not line:
            continue
        if line == "/exit":
            break
        if line == "/reset":
            history.clear()
            print("history cleared")
            continue

        messages: list[dict[str, str]] = []
        for user_text, assistant_text in history:
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": line})

        uid = state.new_user()
        await state.send_one(
            TokenizeMsg(
                uid=uid,
                text=messages,
                sampling_params=_sampling_params(1024, 0.7, -1, 0.9, False),
            )
        )
        pieces: list[str] = []
        async for ack in state.wait_for_ack(uid):
            if ack.incremental_output:
                print(ack.incremental_output, end="", flush=True)
                pieces.append(ack.incremental_output)
            if ack.finished:
                break
        print(flush=True)
        history.append((line, "".join(pieces)))


async def _shell_entry() -> None:
    state = get_global_state()
    await state.start()
    try:
        await shell()
    finally:
        await state.shutdown()


# ---------------------------------------------------------------------- 启动
def run_api_server(
    config: ServerArgs,
    start_backend: Callable[[], None],
    run_shell: bool,
) -> None:
    global _GLOBAL_STATE
    assert _GLOBAL_STATE is None, "frontend state is already initialized"
    _GLOBAL_STATE = FrontendManager(config)

    # 先拉起后端，再开始对外服务
    start_backend()

    if run_shell:
        asyncio.run(_shell_entry())
        return

    logger.info(
        "API server ready on http://%s:%d (ZMQ pid suffix %s)",
        config.server_host,
        config.server_port,
        config._unique_suffix,
    )
    uvicorn.run(
        app,
        host=config.server_host,
        port=config.server_port,
        log_level=config.log_level.lower(),
    )
