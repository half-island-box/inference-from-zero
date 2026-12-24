"""OpenAI 兼容接口的异步流式压测客户端。"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Sequence

import aiohttp

from tools.benchkit.datasets import build_chat_payload, make_prompt
from tools.benchkit.schema import BenchOutput, RequestRecord


@dataclass
class ClientConfig:
    base_url: str = "http://127.0.0.1:1919"
    model: str = "Qwen/Qwen3-0.6B"
    endpoint: str = "/v1/chat/completions"
    num_requests: int = 8
    concurrency: int = 4
    input_len: int = 128
    output_len: int = 32
    stream: bool = True
    timeout_s: float = 600.0
    warmup: int = 0
    ignore_eos: bool = True
    temperature: float = 0.0


def _extract_cached_tokens(usage: dict[str, Any]) -> int:
    value = usage.get("cached_prompt_tokens")
    if not isinstance(value, int):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            value = details.get("cached_tokens")
    return int(value) if isinstance(value, int) and value > 0 else 0


def _extract_content(choice: dict[str, Any]) -> str:
    delta = choice.get("delta") or {}
    if delta.get("content"):
        return str(delta["content"])
    if choice.get("text"):
        return str(choice["text"])
    return ""


def _failed_record(
    index: int, start: float, bench_start: float, error: str, input_tokens: int = 0
) -> RequestRecord:
    end = time.perf_counter()
    return RequestRecord(
        index=index,
        ok=False,
        start_s=start - bench_start,
        end_s=end - bench_start,
        latency_ms=(end - start) * 1e3,
        input_tokens=input_tokens,
        error=error,
    )


async def _request_one(
    session: aiohttp.ClientSession,
    cfg: ClientConfig,
    url: str,
    payload: dict[str, Any],
    index: int,
    bench_start: float,
) -> RequestRecord:
    start = time.perf_counter()
    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                body = await resp.text()
                return _failed_record(
                    index, start, bench_start, f"HTTP {resp.status}: {body[:200]}"
                )

            if not cfg.stream:
                data = await resp.json(content_type=None)
                end = time.perf_counter()
                choices = data.get("choices") or []
                choice = choices[0] if choices else {}
                message = choice.get("message") or {}
                content = message.get("content") or choice.get("text") or ""
                if not content:
                    return _failed_record(index, start, bench_start, "no content returned")
                usage = data.get("usage") or {}
                completion_tokens = int(usage.get("completion_tokens") or 0)
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                cached_tokens = _extract_cached_tokens(usage)
                output_tokens = (
                    completion_tokens if completion_tokens > 0 else max(1, len(str(content)) // 4)
                )
                latency_ms = (end - start) * 1e3
                return RequestRecord(
                    index=index,
                    ok=True,
                    start_s=start - bench_start,
                    end_s=end - bench_start,
                    latency_ms=latency_ms,
                    ttft_ms=latency_ms,
                    output_tokens=output_tokens,
                    input_tokens=prompt_tokens,
                    finish_reason=choice.get("finish_reason"),
                    cached_tokens=cached_tokens,
                )

            ttft_ms: float | None = None
            last_token_time: float | None = None
            itl_ms: list[float] = []
            pieces = 0
            usage_tokens = 0
            prompt_tokens = 0
            cached_tokens = 0
            finish_reason: str | None = None

            async for raw in resp.content:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_text = line[5:].strip()
                if data_text == "[DONE]":
                    break
                if not data_text:
                    continue
                try:
                    chunk = json.loads(data_text)
                except json.JSONDecodeError:
                    continue

                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    if int(usage.get("completion_tokens") or 0) > 0:
                        usage_tokens = int(usage["completion_tokens"])
                    if int(usage.get("prompt_tokens") or 0) > 0:
                        prompt_tokens = int(usage["prompt_tokens"])
                    cached_value = _extract_cached_tokens(usage)
                    if cached_value > 0:
                        cached_tokens = cached_value

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                content = _extract_content(choice)
                if not content:
                    continue

                now = time.perf_counter()
                if ttft_ms is None:
                    ttft_ms = (now - start) * 1e3
                elif last_token_time is not None:
                    itl_ms.append((now - last_token_time) * 1e3)
                last_token_time = now
                pieces += 1

            end = time.perf_counter()
            if ttft_ms is None:
                return _failed_record(
                    index,
                    start,
                    bench_start,
                    "no content returned",
                    input_tokens=prompt_tokens,
                )
            output_tokens = usage_tokens if usage_tokens > 0 else pieces
            return RequestRecord(
                index=index,
                ok=True,
                start_s=start - bench_start,
                end_s=end - bench_start,
                latency_ms=(end - start) * 1e3,
                ttft_ms=ttft_ms,
                itl_ms=itl_ms,
                output_tokens=output_tokens,
                input_tokens=prompt_tokens,
                finish_reason=finish_reason,
                cached_tokens=cached_tokens,
            )
    except asyncio.TimeoutError:
        return _failed_record(index, start, bench_start, "timeout")
    except Exception as exc:  # noqa: BLE001 - 压测需要收集任意网络错误
        return _failed_record(index, start, bench_start, f"{type(exc).__name__}: {exc}")


async def run_requests_async(
    cfg: ClientConfig,
    prompts: Sequence[str] | None = None,
) -> BenchOutput:
    if cfg.num_requests < 1 or cfg.concurrency < 1:
        raise ValueError("num_requests and concurrency must be >= 1")
    if cfg.warmup < 0:
        raise ValueError("warmup must be >= 0")
    if prompts is None:
        prompt_list = [make_prompt(cfg.input_len)] * cfg.num_requests
    else:
        if len(prompts) < cfg.num_requests:
            raise ValueError("not enough prompts for num_requests")
        prompt_list = list(prompts[: cfg.num_requests])

    payloads = [
        build_chat_payload(
            cfg.model,
            prompt,
            cfg.output_len,
            stream=cfg.stream,
            ignore_eos=cfg.ignore_eos,
            temperature=cfg.temperature,
        )
        for prompt in prompt_list
    ]
    url = cfg.base_url.rstrip("/") + cfg.endpoint

    timeout = aiohttp.ClientTimeout(total=cfg.timeout_s)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        # 预热请求不计入指标，避免首请求 JIT / 建连污染结果
        for i in range(cfg.warmup):
            await _request_one(session, cfg, url, payloads[i % cfg.num_requests], -1 - i, 0.0)

        semaphore = asyncio.Semaphore(cfg.concurrency)

        async def worker(index: int) -> RequestRecord:
            async with semaphore:
                return await _request_one(session, cfg, url, payloads[index], index, bench_start)

        bench_start = time.perf_counter()
        tasks = [asyncio.create_task(worker(i)) for i in range(cfg.num_requests)]
        records = list(await asyncio.gather(*tasks))
        wall_time_s = time.perf_counter() - bench_start

    records.sort(key=lambda item: item.index)
    return BenchOutput(requests=records, wall_time_s=wall_time_s)


def run_requests(cfg: ClientConfig, prompts: Sequence[str] | None = None) -> BenchOutput:
    return asyncio.run(run_requests_async(cfg, prompts))
