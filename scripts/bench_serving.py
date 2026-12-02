#!/usr/bin/env python3
"""阶段 6：对运行中的 OpenAI 兼容服务做并发压测（TTFT / ITL / 吞吐）。

只依赖标准库，``--append-log`` 会把结果写入 experiments/log.md 的阶段 6 小节。

用法::

    python -m minisgl --model Qwen/Qwen3-0.6B --port 1919          # 另一个终端
    python scripts/bench_serving.py --num-requests 20 --concurrency 20 \
        --input-len 256 --output-len 32 --append-log --log-stage 6
"""

from __future__ import annotations

import argparse
import datetime
import http.client
import json
import statistics
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.logbook import git_commit, gpu_env, insert_log_entry

_PROMPT_UNIT = "The quick brown fox jumps over the lazy dog. "


@dataclass
class RequestResult:
    ok: bool
    ttft_ms: float
    itl_ms: list[float] = field(default_factory=list)
    output_tokens: int = 0
    error: str | None = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:1919")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--input-len", type=int, default=128, help="近似输入 token 数")
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--no-stream", action="store_true", help="使用非流式接口")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--device", default="cuda", help="仅用于实验日志环境信息")
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--log-path", type=Path, default=Path("experiments/log.md"))
    parser.add_argument("--log-stage", type=int, default=6)
    parser.add_argument("--log-note", default="待填")
    return parser.parse_args(argv)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((q / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def make_prompt(input_len: int) -> str:
    repeat = max(1, input_len // 10)
    return _PROMPT_UNIT * repeat


def make_payload(model: str, prompt: str, output_len: int, stream: bool) -> bytes:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_len,
        "stream": stream,
        "temperature": 0.0,
        "ignore_eos": True,
    }
    return json.dumps(body, ensure_ascii=False).encode()


def run_one(conn_info: tuple[str, str, int], payload: bytes, stream: bool) -> RequestResult:
    scheme, host, port = conn_info
    if scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=600)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=600)
    start = time.perf_counter()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            return RequestResult(
                False, 0.0, error=f"HTTP {response.status}: {response.read()[:200]}"
            )
        if not stream:
            data = json.loads(response.read())
            conn.close()
            elapsed = (time.perf_counter() - start) * 1e3
            content = data["choices"][0]["message"]["content"]
            return RequestResult(True, elapsed, output_tokens=max(1, len(content) // 4))

        ttft: float | None = None
        itl: list[float] = []
        last = start
        pieces = 0
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if not delta.get("content"):
                continue
            now = time.perf_counter()
            if ttft is None:
                ttft = (now - start) * 1e3
            else:
                itl.append((now - last) * 1e3)
            last = now
            pieces += 1
        conn.close()
        if ttft is None:
            return RequestResult(False, 0.0, error="no content returned")
        return RequestResult(True, ttft, itl, output_tokens=pieces)
    except Exception as exc:  # noqa: BLE001 - 压测需要收集任意网络错误
        return RequestResult(False, 0.0, error=str(exc))
    finally:
        conn.close()


def run_load(args: argparse.Namespace) -> list[RequestResult]:
    parsed = urllib.parse.urlparse(args.base_url)
    conn_info = (parsed.scheme, parsed.hostname or "127.0.0.1", parsed.port or 80)
    prompt = make_prompt(args.input_len)
    payload = make_payload(args.model, prompt, args.output_len, not args.no_stream)

    results: list[RequestResult | None] = [None] * args.num_requests
    lock = threading.Lock()
    next_index = 0

    def worker() -> None:
        nonlocal next_index
        while True:
            with lock:
                index = next_index
                next_index += 1
            if index >= args.num_requests:
                return
            results[index] = run_one(conn_info, payload, not args.no_stream)

    threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return [result for result in results if result is not None]


def _version(package: str) -> str:
    try:
        import importlib.metadata as metadata

        return metadata.version(package)
    except Exception:
        return "unknown"


def summarize(results: list[RequestResult], args: argparse.Namespace) -> dict[str, Any]:
    ok = [result for result in results if result.ok]
    failures = [result for result in results if not result.ok]
    ttfts = [result.ttft_ms for result in ok]
    itls = [value for result in ok for value in result.itl_ms]
    tokens = sum(result.output_tokens for result in ok)
    return {
        "ok": len(ok),
        "failed": len(failures),
        "ttft_p50": statistics.median(ttfts) if ttfts else 0.0,
        "ttft_p99": percentile(ttfts, 99),
        "itl_p50": statistics.median(itls) if itls else 0.0,
        "itl_p99": percentile(itls, 99),
        "tokens": tokens,
        "first_error": failures[0].error if failures else None,
    }


def format_entry(args: argparse.Namespace, summary: dict[str, Any], makespan: float) -> str:
    meta = {
        "torch_version": _version("torch"),
        "transformers_version": _version("transformers"),
        "device": args.device,
    }
    throughput = summary["tokens"] / makespan if makespan > 0 else 0.0
    lines = [
        f"### {datetime.date.today().isoformat()} — 服务化压测 （阶段 {args.log_stage}）",
        "",
        f"- commit: `{git_commit()}`",
        f"- 环境: {gpu_env(meta, args.device)}",
        f"- 配置: url={args.base_url} reqs={args.num_requests} concurrency={args.concurrency} "
        f"input≈{args.input_len} output={args.output_len} stream={not args.no_stream}",
        f"- 结果: ok={summary['ok']} failed={summary['failed']} "
        f"TTFT p50={summary['ttft_p50']:.1f}ms p99={summary['ttft_p99']:.1f}ms "
        f"ITL p50={summary['itl_p50']:.1f}ms p99={summary['itl_p99']:.1f}ms "
        f"吞吐={throughput:.1f} tok/s makespan={makespan:.2f}s",
    ]
    if summary["first_error"]:
        lines.append(f"- 首个错误: `{summary['first_error']}`")
    lines += ["", f"- 结论 / 下一步: {args.log_note}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.concurrency < 1 or args.num_requests < 1:
        raise SystemExit("--concurrency and --num-requests must be >= 1")

    start = time.perf_counter()
    results = run_load(args)
    makespan = time.perf_counter() - start
    summary = summarize(results, args)
    throughput = summary["tokens"] / makespan if makespan > 0 else 0.0

    print(
        f"ok={summary['ok']} failed={summary['failed']} "
        f"TTFT p50={summary['ttft_p50']:.1f}ms p99={summary['ttft_p99']:.1f}ms "
        f"ITL p50={summary['itl_p50']:.1f}ms p99={summary['itl_p99']:.1f}ms "
        f"throughput={throughput:.1f} tok/s"
    )
    if summary["first_error"]:
        print(f"first error: {summary['first_error']}", file=sys.stderr)

    if args.append_log:
        insert_log_entry(args.log_path, args.log_stage, format_entry(args, summary, makespan))
        print(f"appended to {args.log_path}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
