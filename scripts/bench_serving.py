#!/usr/bin/env python3
"""阶段 6：对运行中的 OpenAI 兼容服务做并发压测（TTFT / ITL / 吞吐）。

客户端基于 ``tools/bench`` 的异步实现，``--record`` 会把 RunRecord 落盘到
``out/bench``（SQLite + JSON 产物）；``--append-log`` 仍会写入
``experiments/log.md`` 的阶段 N 小节。

用法::

    python -m minisgl --model Qwen/Qwen3-0.6B --port 1919          # 另一个终端
    python scripts/bench_serving.py --num-requests 20 --concurrency 20 \
        --input-len 256 --output-len 32 --record --append-log --log-stage 6
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.benchkit import aggregate
from tools.benchkit.datasets import build_chat_payload
from tools.benchkit.datasets import make_prompt as make_prompt
from tools.benchkit.sampler import StatsSampler, peak_memory_gb
from tools.benchkit.schema import (
    MetricSummary,
    RunMeta,
    RunRecord,
    format_utc,
    make_run_id,
    utc_now,
)
from tools.benchkit.server_ctl import fetch_engine_info
from tools.benchkit.spec import (
    build_engine_spec_dict,
    build_environment_spec,
    build_workload_spec_dict,
    ensure_supported_engine_features,
    validate_specs,
)
from tools.benchkit.store import RunStore
from tools.logbook import git_commit, gpu_env, insert_log_entry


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
    parser.add_argument("--warmup", type=int, default=0, help="预热请求数（不计入指标）")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--device", default="cuda", help="仅用于实验日志环境信息")
    parser.add_argument("--slo", default=None, help="goodput SLO，如 ttft=500,tpot=50,e2el=3000")
    parser.add_argument("--record", action="store_true", help="把结果落盘到 out/bench")
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=0.2,
        help="压测期间 /stats 与 GPU 资源采样间隔（秒），<=0 关闭采样",
    )
    parser.add_argument("--bench-dir", type=Path, default=Path("out/bench"))
    parser.add_argument("--run-label", default="serving")
    parser.add_argument("--tag", action="append", default=[], help="给 run 打 tag，可重复")
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--log-path", type=Path, default=Path("experiments/log.md"))
    parser.add_argument("--log-stage", type=int, default=6)
    parser.add_argument("--log-note", default="待填")
    return parser.parse_args(argv)


def percentile(values: list[float], q: float) -> float:
    return aggregate.percentile(values, q)


def make_payload(model: str, prompt: str, output_len: int, stream: bool) -> bytes:
    payload = build_chat_payload(model, prompt, output_len, stream=stream)
    return json.dumps(payload, ensure_ascii=False).encode()


# ---------------------------------------------------------------------- 旧版接口兼容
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


def _build_client_config(args: argparse.Namespace):
    from tools.benchkit.client import ClientConfig

    return ClientConfig(
        base_url=args.base_url,
        model=args.model,
        num_requests=args.num_requests,
        concurrency=args.concurrency,
        input_len=args.input_len,
        output_len=args.output_len,
        stream=not args.no_stream,
        timeout_s=args.timeout,
        warmup=args.warmup,
    )


def _run_records(args: argparse.Namespace):
    from tools.benchkit.client import run_requests

    return run_requests(_build_client_config(args))


def run_load(args: argparse.Namespace) -> list[RequestResult]:
    output = _run_records(args)
    return [
        RequestResult(
            ok=record.ok,
            ttft_ms=record.ttft_ms or 0.0,
            itl_ms=record.itl_ms,
            output_tokens=record.output_tokens,
            error=record.error,
        )
        for record in output.requests
    ]


def _version(package: str) -> str:
    try:
        import importlib.metadata as metadata

        return metadata.version(package)
    except Exception:
        return "unknown"


def format_entry(
    args: argparse.Namespace,
    summary: MetricSummary,
    makespan: float,
    *,
    first_error: str | None = None,
    run_id: str | None = None,
) -> str:
    meta = {
        "torch_version": _version("torch"),
        "transformers_version": _version("transformers"),
        "device": args.device,
    }
    throughput = summary.output_throughput_tok_s
    lines = [
        f"### {datetime.date.today().isoformat()} — 服务化压测 （阶段 {args.log_stage}）",
        "",
        f"- commit: `{git_commit()}`",
        f"- 环境: {gpu_env(meta, args.device)}",
        f"- 配置: url={args.base_url} reqs={args.num_requests} concurrency={args.concurrency} "
        f"input≈{args.input_len} output={args.output_len} stream={not args.no_stream}",
        f"- 结果: ok={summary.ok} failed={summary.failed} "
        f"TTFT p50={summary.ttft_ms['p50']:.1f}ms p99={summary.ttft_ms['p99']:.1f}ms "
        f"ITL p50={summary.itl_ms['p50']:.1f}ms p99={summary.itl_ms['p99']:.1f}ms "
        f"吞吐={throughput:.1f} tok/s makespan={makespan:.2f}s",
    ]
    if run_id:
        lines.append(f"- run_id: `{run_id}`")
    if first_error:
        lines.append(f"- 首个错误: `{first_error}`")
    lines += ["", f"- 结论 / 下一步: {args.log_note}", ""]
    return "\n".join(lines)


def _record_run(
    args: argparse.Namespace,
    summary: MetricSummary,
    records,
    slo,
    server_stats: list[dict[str, Any]] | None = None,
    runtime_info: dict[str, Any] | None = None,
) -> str:
    created = utc_now()
    commit = git_commit()
    run_id = make_run_id(
        created,
        args.run_label,
        commit,
        {"c": args.concurrency, "in": args.input_len, "out": args.output_len},
    )
    meta = RunMeta(
        run_id=run_id,
        created_at=format_utc(created),
        label=args.run_label,
        mode="serving",
        model=args.model,
        git_commit=commit,
        tags=list(args.tag),
        notes="" if args.log_note == "待填" else args.log_note,
    )
    config = {
        "base_url": args.base_url,
        "model": args.model,
        "num_requests": args.num_requests,
        "concurrency": args.concurrency,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "stream": not args.no_stream,
        "warmup": args.warmup,
        "timeout_s": args.timeout,
        "temperature": 0.0,
        "ignore_eos": True,
        "device": args.device,
        "slo_ms": slo,
        "sample_interval_s": args.sample_interval,
    }
    workload_params = {
        "scenario": "custom",
        "num_requests": args.num_requests,
        "concurrency": args.concurrency,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "shared_prefix": 0,
        "cache_state": "none",
        "arrival_pattern": "closed_loop",
        "seed": 0,
        "warmup": args.warmup,
    }
    workload_spec = build_workload_spec_dict(workload_params)
    engine_cfg = {"model": args.model, "device": args.device}
    engine_spec = build_engine_spec_dict(engine_cfg, runtime=runtime_info)
    ensure_supported_engine_features(engine_spec)
    workload_spec, engine_spec = validate_specs(workload_spec, engine_spec)
    environment = build_environment_spec(
        runtime=runtime_info,
        samples=list(server_stats or []),
        device=args.device,
    )
    record = RunRecord(
        meta=meta,
        config=config,
        summary=summary,
        requests=list(records),
        server_stats=list(server_stats or []),
        workload=workload_spec,
        engine=engine_spec,
        environment=environment,
    )
    artifact_dir = RunStore(args.bench_dir).save(record)
    print(f"recorded run {run_id} -> {artifact_dir}")
    return run_id


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.concurrency < 1 or args.num_requests < 1:
        raise SystemExit("--concurrency and --num-requests must be >= 1")
    if args.warmup < 0:
        raise SystemExit("--warmup must be >= 0")

    slo = aggregate.parse_slo(args.slo) if args.slo else None
    sampler = None
    if args.record and args.sample_interval > 0:
        sampler = StatsSampler(args.base_url, interval_s=args.sample_interval)
        sampler.start()
    server_stats: list[dict[str, Any]] = []
    try:
        output = _run_records(args)
    finally:
        if sampler is not None:
            server_stats = sampler.stop()
    summary = aggregate.summarize(output.requests, output.wall_time_s, slo_ms=slo)
    summary = aggregate.enrich_summary_with_stats(summary, server_stats)
    peak_mem = peak_memory_gb(server_stats)
    if peak_mem is not None:
        summary.peak_memory_gb = peak_mem
    first_error = next((r.error for r in output.requests if not r.ok), None)

    print(
        f"ok={summary.ok} failed={summary.failed} "
        f"TTFT p50={summary.ttft_ms['p50']:.1f}ms p99={summary.ttft_ms['p99']:.1f}ms "
        f"ITL p50={summary.itl_ms['p50']:.1f}ms p99={summary.itl_ms['p99']:.1f}ms "
        f"throughput={summary.output_throughput_tok_s:.1f} tok/s"
    )
    if first_error:
        print(f"first error: {first_error}", file=sys.stderr)

    run_id = None
    if args.record:
        runtime_info = fetch_engine_info(args.base_url, attempts=1)
        run_id = _record_run(
            args,
            summary,
            output.requests,
            slo,
            server_stats=server_stats,
            runtime_info=runtime_info,
        )
    if args.append_log:
        entry = format_entry(
            args, summary, output.wall_time_s, first_error=first_error, run_id=run_id
        )
        insert_log_entry(args.log_path, args.log_stage, entry)
        print(f"appended to {args.log_path}")
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
