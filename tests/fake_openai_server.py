"""测试用假 OpenAI 兼容服务（纯标准库，支持 SSE 流式/非流式/错误）。"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator


class FakeServerState:
    def __init__(
        self,
        *,
        mode: str = "stream",
        tokens: tuple[str, ...] = ("Hello", " world", "!"),
        token_delay_s: float = 0.005,
        status: int = 500,
        usage: dict[str, int] | None = None,
        stats: dict[str, Any] | None = None,
        engine_info: dict[str, Any] | None = None,
        environment: dict[str, Any] | None = None,
    ) -> None:
        self.mode = mode
        self.tokens = tokens
        self.token_delay_s = token_delay_s
        self.status = status
        self.usage = usage
        self.stats = stats
        self.engine_info = engine_info
        self.environment = environment
        self.hits = 0
        self.active = 0
        self.max_active = 0
        self.payloads: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.base_url = ""

    def enter(self, payload: dict[str, Any]) -> None:
        with self.lock:
            self.hits += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.payloads.append(payload)

    def exit(self) -> None:
        with self.lock:
            self.active -= 1


def _make_handler(state: FakeServerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/api/engine" and state.engine_info is not None:
                data = {
                    "available": True,
                    "engine": state.engine_info,
                    "environment": state.environment or {},
                }
                encoded = json.dumps(data).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return
            if path == "/stats" and state.stats is not None:
                data = dict(state.stats)
                data.setdefault("available", True)
                encoded = json.dumps(data).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(body or "{}")
            state.enter(payload)
            try:
                if state.mode == "error":
                    self.send_response(state.status)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"boom")
                    return
                if state.mode == "json" or payload.get("stream") is False:
                    self._send_json(payload)
                    return
                self._send_stream(payload)
            finally:
                state.exit()

        def _send_json(self, payload: dict[str, Any]) -> None:
            content = "".join(state.tokens)
            usage = state.usage or {
                "prompt_tokens": 5,
                "completion_tokens": len(state.tokens),
                "total_tokens": 5 + len(state.tokens),
            }
            data = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "length",
                    }
                ],
                "usage": usage,
            }
            encoded = json.dumps(data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _write_sse(self, chunk: dict[str, Any]) -> None:
            line = f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        def _send_stream(self, payload: dict[str, Any]) -> None:
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for token in state.tokens:
                self._write_sse(
                    {
                        "id": "chatcmpl-test",
                        "choices": [
                            {"index": 0, "delta": {"content": token}, "finish_reason": None}
                        ],
                    }
                )
                if state.token_delay_s > 0:
                    time.sleep(state.token_delay_s)
            self._write_sse(
                {
                    "id": "chatcmpl-test",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                }
            )
            if state.usage is not None:
                self._write_sse({"id": "chatcmpl-test", "choices": [], "usage": state.usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


@contextmanager
def fake_openai_server(**kwargs: Any) -> Iterator[FakeServerState]:
    state = FakeServerState(**kwargs)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = httpd.server_address[1]
    state.base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)
