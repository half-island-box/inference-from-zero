"""Bench 异步流式客户端：TTFT/ITL、usage、非流式、错误与并发控制。"""

from __future__ import annotations

import pytest

pytest.importorskip("aiohttp")

from fake_openai_server import fake_openai_server

from tools.benchkit.client import ClientConfig, run_requests


def _cfg(base_url: str, **overrides) -> ClientConfig:
    values = {
        "base_url": base_url,
        "model": "Qwen/Qwen3-0.6B",
        "num_requests": 2,
        "concurrency": 2,
        "input_len": 20,
        "output_len": 4,
        "stream": True,
        "timeout_s": 10.0,
    }
    values.update(overrides)
    return ClientConfig(**values)


def test_streaming_records_timing() -> None:
    with fake_openai_server(tokens=("A", "B", "C", "D"), token_delay_s=0.005) as server:
        output = run_requests(_cfg(server.base_url))

    assert len(output.requests) == 2
    assert output.wall_time_s > 0
    assert server.hits == 2
    payload = server.payloads[0]
    assert payload["max_tokens"] == 4
    assert payload["stream"] is True
    assert payload["ignore_eos"] is True
    assert "fox" in payload["messages"][0]["content"]

    for index, record in enumerate(output.requests):
        assert record.index == index
        assert record.ok is True
        assert record.error is None
        assert record.output_tokens == 4
        assert record.ttft_ms is not None and record.ttft_ms > 0
        assert len(record.itl_ms) == 3
        assert all(value > 0 for value in record.itl_ms)
        assert record.latency_ms >= record.ttft_ms
        assert record.finish_reason == "length"
        assert record.start_s >= 0
        assert record.end_s >= record.start_s


def test_stream_usage_overrides_token_count() -> None:
    usage = {"prompt_tokens": 11, "completion_tokens": 7}
    with fake_openai_server(tokens=("A", "B"), usage=usage) as server:
        output = run_requests(_cfg(server.base_url, num_requests=1, concurrency=1))
    record = output.requests[0]
    assert record.ok is True
    assert record.output_tokens == 7
    assert record.input_tokens == 11


def test_non_stream_response() -> None:
    with fake_openai_server(mode="json", tokens=("Hello", " world")) as server:
        output = run_requests(_cfg(server.base_url, num_requests=1, concurrency=1, stream=False))
    record = output.requests[0]
    assert record.ok is True
    assert record.ttft_ms == pytest.approx(record.latency_ms)
    assert record.itl_ms == []
    assert record.output_tokens == 2
    assert record.input_tokens == 5
    assert record.finish_reason == "length"


def test_http_error_recorded() -> None:
    with fake_openai_server(mode="error", status=500) as server:
        output = run_requests(_cfg(server.base_url, num_requests=1, concurrency=1))
    record = output.requests[0]
    assert record.ok is False
    assert record.error is not None and "HTTP 500" in record.error
    assert record.output_tokens == 0
    assert record.latency_ms > 0


def test_empty_stream_is_failure() -> None:
    with fake_openai_server(tokens=()) as server:
        output = run_requests(_cfg(server.base_url, num_requests=1, concurrency=1))
    record = output.requests[0]
    assert record.ok is False
    assert record.error == "no content returned"


def test_concurrency_is_limited_and_warmup_excluded() -> None:
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.03) as server:
        output = run_requests(
            _cfg(
                server.base_url,
                num_requests=4,
                concurrency=2,
                warmup=2,
                output_len=2,
            )
        )
    assert len(output.requests) == 4
    assert [record.index for record in output.requests] == [0, 1, 2, 3]
    assert all(record.ok for record in output.requests)
    assert server.hits == 6
    assert server.max_active == 2


def test_stream_cached_tokens_from_usage() -> None:
    usage = {
        "prompt_tokens": 20,
        "completion_tokens": 2,
        "cached_prompt_tokens": 12,
    }
    with fake_openai_server(tokens=("A", "B"), usage=usage) as server:
        output = run_requests(_cfg(server.base_url, num_requests=1, concurrency=1))
    record = output.requests[0]
    assert record.input_tokens == 20
    assert record.output_tokens == 2
    assert record.cached_tokens == 12
    assert record.cache_phase == "none"
