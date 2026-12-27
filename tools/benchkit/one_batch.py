"""固定形状单 batch 微基准：直接驱动 Scheduler 的 prefill / decode 单步延迟。"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from tools.benchkit import aggregate, offline
from tools.benchkit.schema import (
    MetricSummary,
    RunMeta,
    RunRecord,
    format_utc,
    make_run_id,
    utc_now,
)
from tools.benchkit.spec import (
    build_engine_spec_dict,
    build_environment_spec,
    build_workload_spec_dict,
    ensure_supported_engine_features,
    normalize_optimization,
    parse_optimization_switch,
    validate_specs,
)
from tools.benchkit.store import RunStore
from tools.logbook import git_commit, insert_log_entry


@dataclass
class OneBatchConfig:
    model: str = "Qwen/Qwen3-0.6B"
    model_source: str = "modelscope"
    device: str = "cuda"
    dtype: str = "bfloat16"
    page_size: int = 16
    max_running_req: int = 64
    cache_type: str = "naive"
    attention_backend: str = "torch"
    sched_policy: str = "prefill_first"
    cuda_graph_max_bs: int = 0
    cuda_graph_bs: list[int] | None = None
    disable_overlap_scheduling: bool | None = None
    memory_ratio: float = 0.9
    num_pages: int | None = None
    max_seq_len: int | None = None
    max_extend_tokens: int = 8192
    batch_sizes: list[int] = field(default_factory=lambda: [1, 4, 16, 32])
    input_len: int = 1024
    output_len: int = 32
    warmup: int = 1
    repeats: int = 1
    seed: int = 0
    profile_trace_dir: str | None = None
    profile_step: str = "prefill"

    def validate(self) -> None:
        if not self.batch_sizes:
            raise ValueError("batch_sizes must not be empty")
        if any(size < 1 for size in self.batch_sizes):
            raise ValueError("batch_sizes must be >= 1")
        if self.input_len < 1 or self.output_len < 1:
            raise ValueError("input_len and output_len must be >= 1")
        if self.warmup < 0 or self.repeats < 1:
            raise ValueError("warmup must be >= 0 and repeats >= 1")
        if self.cuda_graph_max_bs < 0:
            raise ValueError("cuda_graph_max_bs must be >= 0")
        if self.cuda_graph_bs is not None and (
            not self.cuda_graph_bs or any(size < 1 for size in self.cuda_graph_bs)
        ):
            raise ValueError("cuda_graph_bs must be a non-empty list of positive ints")
        if self.profile_step not in ("prefill", "decode"):
            raise ValueError("profile_step must be 'prefill' or 'decode'")
        if max(self.batch_sizes) > self.max_running_req:
            raise ValueError(
                f"max batch size {max(self.batch_sizes)} exceeds max_running_req {self.max_running_req}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _vocab_size(llm: Any) -> int:
    try:
        return int(llm.engine.model_config.vocab_size)
    except Exception:
        return 151936


def _make_prompts(batch_size: int, input_len: int, vocab_size: int, seed: int) -> list[list[int]]:
    vocab = max(vocab_size, 2)
    rng = random.Random(seed)
    return [[rng.randrange(1, vocab) for _ in range(input_len)] for _ in range(batch_size)]


def _stat_block(values: Sequence[float]) -> dict[str, float | int]:
    items = [float(value) for value in values]
    if not items:
        return {
            "n": 0,
            "median": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    percents = aggregate.percentile_map(items)
    return {
        "n": len(items),
        "median": float(statistics.median(items)),
        "p50": float(percents["p50"]),
        "p90": float(percents["p90"]),
        "p95": float(percents["p95"]),
        "p99": float(percents["p99"]),
        "min": float(min(items)),
        "max": float(max(items)),
    }


def _timed_step(scheduler: Any, device: Any) -> tuple[bool, float, float]:
    import torch

    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    start_event = end_event = None
    if use_cuda:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
    t0 = time.perf_counter()
    stepped = scheduler.step()
    wall_ms = (time.perf_counter() - t0) * 1e3
    if use_cuda:
        assert start_event is not None and end_event is not None
        end_event.record()
        end_event.synchronize()
        gpu_ms = float(start_event.elapsed_time(end_event))
        return stepped, gpu_ms, wall_ms
    return stepped, wall_ms, wall_ms


def _profile_single_step(
    llm: Any,
    prompts: Sequence[Sequence[int]],
    params: Any,
    target_phase: str,
    trace_path: Path,
) -> bool:
    import torch
    from torch.profiler import ProfilerActivity, profile

    scheduler = llm.scheduler
    if not scheduler.is_idle:
        scheduler.run_until_complete()
    scheduler.clear_results()
    for prompt in prompts:
        scheduler.add_request(list(prompt), params)
    captured = False
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    while not scheduler.is_idle:
        if target_phase == "prefill":
            wants = bool(scheduler.prefill_manager.runnable) and not bool(
                scheduler.decode_manager.runnable
            )
        else:
            wants = bool(scheduler.decode_manager.runnable) and not bool(
                scheduler.prefill_manager.runnable
            )
        if wants and not captured:
            with profile(activities=activities, record_shapes=False, with_stack=False) as prof:
                scheduler.step()
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(trace_path))
            captured = True
        else:
            if not scheduler.step():
                break
    if not scheduler.is_idle:
        scheduler.run_until_complete()
    scheduler.clear_results()
    return captured


def measure_batch_shape(
    llm: Any,
    cfg: OneBatchConfig,
    batch_size: int,
) -> dict[str, Any]:
    from minisgl.core import SamplingParams

    scheduler = llm.scheduler
    vocab = _vocab_size(llm)
    device = getattr(llm, "device", None)
    if device is None:
        import torch

        device = torch.device(cfg.device)
    params = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=cfg.output_len)

    if not scheduler.is_idle:
        scheduler.run_until_complete()
    scheduler.clear_results()

    # 预热使用不同 seed，避免 radix 前缀缓存污染正式测量的 prefill
    for warm_index in range(cfg.warmup):
        warm_prompts = _make_prompts(
            batch_size, cfg.input_len, vocab, cfg.seed + 7919 * (warm_index + 1)
        )
        for prompt in warm_prompts:
            scheduler.add_request(list(prompt), params)
        scheduler.run_until_complete()
        scheduler.clear_results()

    prefill_ms_list: list[float] = []
    decode_all_ms: list[float] = []
    wall_ms_total = 0.0
    prefill_steps_total = 0
    decode_steps_total = 0
    prefill_tokens_total = 0
    verified = True
    for repeat_index in range(cfg.repeats):
        if not scheduler.is_idle:
            scheduler.run_until_complete()
        scheduler.clear_results()
        prompts = _make_prompts(
            batch_size, cfg.input_len, vocab, cfg.seed + 104729 * (repeat_index + 1)
        )
        uids = [scheduler.add_request(list(prompt), params) for prompt in prompts]
        repeat_prefill_ms = 0.0
        repeat_decode_ms: list[float] = []
        repeat_wall_ms = 0.0
        while not scheduler.is_idle:
            stepped, measured_ms, wall_ms = _timed_step(scheduler, device)
            if not stepped:
                break
            repeat_wall_ms += wall_ms
            if scheduler.last_phase == "prefill":
                repeat_prefill_ms += measured_ms
                prefill_steps_total += 1
                prefill_tokens_total += batch_size * cfg.input_len
            else:
                repeat_decode_ms.append(measured_ms)
                decode_steps_total += 1
        for uid in uids:
            state = scheduler.states.get(uid)
            if (
                state is None
                or not state.finished
                or len(state.output_ids) != cfg.output_len
                or state.stop_reason != "length"
            ):
                verified = False
                break
        prefill_ms_list.append(repeat_prefill_ms)
        decode_all_ms.extend(repeat_decode_ms)
        wall_ms_total += repeat_wall_ms
        scheduler.clear_results()

    prefill_stats = _stat_block(prefill_ms_list)
    decode_stats = _stat_block(decode_all_ms)
    prefill_throughputs: list[float] = []
    for prefill_ms in prefill_ms_list:
        if prefill_ms > 0:
            prefill_throughputs.append((batch_size * cfg.input_len) / (prefill_ms / 1000.0))
    decode_median_ms = float(decode_stats["median"])
    decode_tokens_per_s = batch_size / (decode_median_ms / 1000.0) if decode_median_ms > 0 else 0.0
    return {
        "batch_size": batch_size,
        "input_len": cfg.input_len,
        "output_len": cfg.output_len,
        "decode_steps": max(cfg.output_len - 1, 0),
        "repeats": cfg.repeats,
        "warmup": cfg.warmup,
        "verified": verified,
        "prefill_steps": prefill_steps_total,
        "decode_steps_total": decode_steps_total,
        "prefill_ms": prefill_stats,
        "prefill_tokens_per_s": (
            float(statistics.median(prefill_throughputs)) if prefill_throughputs else 0.0
        ),
        "prefill_tokens": prefill_tokens_total,
        "decode_step_ms": decode_stats,
        "decode_tokens_per_s": float(decode_tokens_per_s),
        "wall_time_s": wall_ms_total / 1000.0,
    }


def _engine_runtime(llm: Any, cfg: OneBatchConfig) -> dict[str, Any]:
    from tools.benchkit.runner import _offline_engine_runtime

    offline_cfg = offline.OfflineConfig(
        model=cfg.model,
        model_source=cfg.model_source,
        device=cfg.device,
        dtype=cfg.dtype,
        page_size=cfg.page_size,
        max_running_req=cfg.max_running_req,
        num_pages=cfg.num_pages,
        max_seq_len=cfg.max_seq_len,
        max_extend_tokens=cfg.max_extend_tokens,
        memory_ratio=cfg.memory_ratio,
        cache_type=cfg.cache_type,
        attention_backend=cfg.attention_backend,
        sched_policy=cfg.sched_policy,
        cuda_graph_max_bs=cfg.cuda_graph_max_bs,
        cuda_graph_bs=cfg.cuda_graph_bs,
        disable_overlap_scheduling=cfg.disable_overlap_scheduling,
    )
    return _offline_engine_runtime(offline_cfg, llm)


def _engine_config(cfg: OneBatchConfig) -> dict[str, Any]:
    return {
        "model": cfg.model,
        "model_source": cfg.model_source,
        "device": cfg.device,
        "dtype": cfg.dtype,
        "page_size": cfg.page_size,
        "max_running_req": cfg.max_running_req,
        "cache_type": cfg.cache_type,
        "attention_backend": cfg.attention_backend,
        "sched_policy": cfg.sched_policy,
        "memory_ratio": cfg.memory_ratio,
        "num_pages": cfg.num_pages,
        "max_seq_len": cfg.max_seq_len,
        "max_extend_tokens": cfg.max_extend_tokens,
        **(
            {
                key: value
                for key, value in (
                    ("cuda_graph_max_bs", cfg.cuda_graph_max_bs),
                    ("cuda_graph_bs", cfg.cuda_graph_bs),
                )
                if value not in (None, 0)
            }
        ),
    }


def _unique_run_id(store: RunStore, base_id: str) -> str:
    candidate = base_id
    suffix = 1
    while store.get(candidate) is not None:
        candidate = f"{base_id}-{suffix}"
        suffix += 1
    return candidate


def run_one_batch(
    cfg: OneBatchConfig,
    *,
    llm: Any = None,
    bench_dir: Path = Path("out/bench"),
    printer: Any = print,
    append_log: bool = False,
    log_path: Path = Path("experiments/log.md"),
    log_stage: int = 6,
    log_note: str = "待填",
    experiment_id: str | None = None,
    optimization: dict[str, Any] | None = None,
) -> list[RunRecord]:
    cfg.validate()
    optimization = normalize_optimization(optimization)
    bench_dir = Path(bench_dir)
    store = RunStore(bench_dir)
    if llm is None:
        offline_cfg = offline.OfflineConfig(
            model=cfg.model,
            model_source=cfg.model_source,
            device=cfg.device,
            dtype=cfg.dtype,
            page_size=cfg.page_size,
            max_running_req=cfg.max_running_req,
            num_pages=cfg.num_pages,
            max_seq_len=cfg.max_seq_len,
            max_extend_tokens=max(cfg.max_extend_tokens, max(cfg.batch_sizes) * cfg.input_len),
            memory_ratio=cfg.memory_ratio,
            cache_type=cfg.cache_type,
            attention_backend=cfg.attention_backend,
            sched_policy=cfg.sched_policy,
            cuda_graph_max_bs=cfg.cuda_graph_max_bs,
            cuda_graph_bs=cfg.cuda_graph_bs,
            disable_overlap_scheduling=cfg.disable_overlap_scheduling,
        )
        llm = offline.build_llm(offline_cfg)
    stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
    experiment_id = experiment_id or f"exp-{stamp}-one-batch"
    engine_config = _engine_config(cfg)
    runtime_engine = _engine_runtime(llm, cfg)
    engine_spec_pre = build_engine_spec_dict(engine_config, runtime={"engine": runtime_engine})
    ensure_supported_engine_features(engine_spec_pre)
    runtime_snapshot: dict[str, Any] = {}
    try:
        runtime_snapshot = llm.scheduler.stats_snapshot()
    except Exception:
        runtime_snapshot = {}
    environment = build_environment_spec(runtime=runtime_snapshot, device=cfg.device)
    records: list[RunRecord] = []
    trace_recorded = False
    for batch_size in cfg.batch_sizes:
        trace_path: str | None = None
        if cfg.profile_trace_dir and not trace_recorded:
            from minisgl.core import SamplingParams

            prompts = _make_prompts(batch_size, cfg.input_len, _vocab_size(llm), cfg.seed + 4241)
            params = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=cfg.output_len)
            target = (
                Path(cfg.profile_trace_dir)
                / f"one_batch-{stamp}-b{batch_size}-{cfg.profile_step}.json"
            )
            if _profile_single_step(llm, prompts, params, cfg.profile_step, target):
                trace_path = str(target)
                trace_recorded = True
                printer(f"[one_batch] profile trace: {trace_path}")
        result = measure_batch_shape(llm, cfg, batch_size)
        if trace_path:
            result["profile_trace"] = trace_path
        workload_spec = build_workload_spec_dict(
            {
                "scenario": "one_batch",
                "num_requests": batch_size,
                "concurrency": batch_size,
                "input_len": cfg.input_len,
                "output_len": cfg.output_len,
                "shared_prefix_len": 0,
                "cache_state": "none",
                "arrival_pattern": "closed_loop",
                "seed": cfg.seed,
                "warmup": cfg.warmup,
            },
            sweep_axis={"name": "batch_size", "value": batch_size},
        )
        workload_spec["extra"] = {
            "batch_size": batch_size,
            "decode_steps": max(cfg.output_len - 1, 0),
            "repeats": cfg.repeats,
        }
        engine_spec = build_engine_spec_dict(engine_config, runtime={"engine": runtime_engine})
        ensure_supported_engine_features(engine_spec)
        workload_spec, engine_spec = validate_specs(workload_spec, engine_spec)
        summary = MetricSummary(
            ok=cfg.repeats,
            failed=0,
            total=cfg.repeats,
            wall_time_s=float(result["wall_time_s"]),
            one_batch=result,
        )
        created = utc_now()
        commit = git_commit()
        base_id = make_run_id(
            created,
            "one_batch",
            commit,
            {"b": batch_size, "in": cfg.input_len, "out": cfg.output_len},
        )
        run_id = _unique_run_id(store, base_id)
        case_id = f"b{batch_size}-in{cfg.input_len}-out{cfg.output_len}"
        config = {
            "mode": "one_batch",
            "profile": "one_batch",
            "model": cfg.model,
            "device": cfg.device,
            "one_batch": cfg.to_dict(),
            "batch_size": batch_size,
            "input_len": cfg.input_len,
            "output_len": cfg.output_len,
            "repeats": cfg.repeats,
            "repeat_index": 0,
            "profile_trace": trace_path,
        }
        record = RunRecord(
            meta=RunMeta(
                run_id=run_id,
                created_at=format_utc(created),
                label="one_batch",
                mode="one_batch",
                model=cfg.model,
                git_commit=commit,
                tags=["one_batch"],
                notes="" if log_note == "待填" else log_note,
                source="bench_store",
            ),
            config=config,
            summary=summary,
            requests=[],
            server_stats=[],
            experiment_id=experiment_id,
            case_id=case_id,
            workload=workload_spec,
            engine=engine_spec,
            environment=environment,
            repeat_index=0,
            repeat_count=cfg.repeats,
            optimization=optimization,
        )
        store.save(record)
        records.append(record)
        prefill = result["prefill_ms"]
        decode = result["decode_step_ms"]
        printer(
            f"[one_batch] batch={batch_size} prefill_ms median={prefill['median']:.3f} "
            f"p95={prefill['p95']:.3f} prefill_tok_s={result['prefill_tokens_per_s']:.1f} "
            f"decode_step_ms median={decode['median']:.3f} p95={decode['p95']:.3f} "
            f"decode_tok_s={result['decode_tokens_per_s']:.1f} verified={result['verified']}"
        )
        if append_log:
            entry = "\n".join(
                [
                    f"### {datetime.now(timezone.utc).date().isoformat()} — One Batch b{batch_size} （阶段 {log_stage}）",
                    "",
                    f"- commit: `{commit}`",
                    f"- run_id: `{run_id}` experiment_id: `{experiment_id}` case_id: `{case_id}`",
                    f"- 配置: model={cfg.model} device={cfg.device} dtype={cfg.dtype} "
                    f"attn={cfg.attention_backend} page_size={cfg.page_size} cache={cfg.cache_type} "
                    f"cuda_graph_max_bs={cfg.cuda_graph_max_bs} cuda_graph_bs={cfg.cuda_graph_bs}",
                    f"- 形状: batch={batch_size} input_len={cfg.input_len} output_len={cfg.output_len} "
                    f"repeats={cfg.repeats} warmup={cfg.warmup}",
                    f"- 结果: prefill_ms={prefill['median']:.3f} p95={prefill['p95']:.3f} "
                    f"prefill_tok_s={result['prefill_tokens_per_s']:.1f} "
                    f"decode_step_ms={decode['median']:.3f} p95={decode['p95']:.3f} "
                    f"decode_tok_s={result['decode_tokens_per_s']:.1f}",
                    "",
                    f"- 结论 / 下一步: {log_note}",
                    "",
                ]
            )
            insert_log_entry(Path(log_path), log_stage, entry)
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="固定形状单 batch 微基准（prefill/decode 单步）")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--model-source", choices=("modelscope", "huggingface"), default="modelscope"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--cache-type", choices=("naive", "radix"), default="naive")
    parser.add_argument("--max-running-requests", type=int, default=64)
    parser.add_argument("--attention-backend", "--attn", dest="attention_backend", default="torch")
    parser.add_argument("--max-extend-tokens", type=int, default=8192)
    parser.add_argument("--num-pages", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--memory-ratio", type=float, default=0.9)
    parser.add_argument(
        "--sched-policy", "--scheduler-policy", dest="sched_policy", default="prefill_first"
    )
    parser.add_argument("--cuda-graph-max-bs", type=_parse_graph_max_bs_arg, default=0)
    parser.add_argument("--cuda-graph-bs", type=_parse_graph_bs_arg, default=None)
    parser.add_argument("--disable-overlap-scheduling", action="store_true")
    parser.add_argument("--batch-sizes", default="1,4,16,32")
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", "--repeats", dest="repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile-trace-dir", default=None)
    parser.add_argument("--profile-step", choices=("prefill", "decode"), default="prefill")
    parser.add_argument("--bench-dir", type=Path, default=Path("out/bench"))
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--optimization-module", default=None)
    parser.add_argument("--optimization-variant", default=None)
    parser.add_argument(
        "--optimization-pair-id", "--ablation-id", dest="optimization_pair_id", default=None
    )
    parser.add_argument("--optimization-switch", default=None)
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--log-path", type=Path, default=Path("experiments/log.md"))
    parser.add_argument("--log-stage", type=int, default=6)
    parser.add_argument("--log-note", default="待填")
    return parser.parse_args(argv)


def _parse_batch_sizes(text: str) -> list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("batch_sizes must not be empty")
    return values


def _parse_graph_bs_arg(text: str) -> list[int]:
    try:
        values = sorted({int(part.strip()) for part in text.split(",") if part.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --cuda-graph-bs: {text!r}") from exc
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("--cuda-graph-bs must be a positive int list")
    return values


def _parse_graph_max_bs_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --cuda-graph-max-bs: {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("--cuda-graph-max-bs must be >= 0")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = OneBatchConfig(
            model=args.model,
            model_source=args.model_source,
            device=args.device,
            dtype=args.dtype,
            page_size=args.page_size,
            max_running_req=args.max_running_requests,
            cache_type=args.cache_type,
            attention_backend=args.attention_backend,
            sched_policy=args.sched_policy,
            cuda_graph_max_bs=args.cuda_graph_max_bs,
            cuda_graph_bs=args.cuda_graph_bs,
            disable_overlap_scheduling=args.disable_overlap_scheduling or None,
            memory_ratio=args.memory_ratio,
            num_pages=args.num_pages,
            max_seq_len=args.max_seq_len,
            max_extend_tokens=args.max_extend_tokens,
            batch_sizes=_parse_batch_sizes(args.batch_sizes),
            input_len=args.input_len,
            output_len=args.output_len,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
            profile_trace_dir=args.profile_trace_dir,
            profile_step=args.profile_step,
        )
        cfg.validate()
        optimization = None
        if any(
            value is not None
            for value in (
                args.optimization_module,
                args.optimization_variant,
                args.optimization_pair_id,
                args.optimization_switch,
            )
        ):
            raw: dict[str, Any] = {}
            if args.optimization_module is not None:
                raw["module"] = args.optimization_module
            if args.optimization_variant is not None:
                raw["variant"] = args.optimization_variant
            if args.optimization_pair_id is not None:
                raw["pair_id"] = args.optimization_pair_id
            if args.optimization_switch is not None:
                raw["switch"] = parse_optimization_switch(args.optimization_switch)
            optimization = normalize_optimization(raw)
        records = run_one_batch(
            cfg,
            bench_dir=args.bench_dir,
            append_log=args.append_log,
            log_path=args.log_path,
            log_stage=args.log_stage,
            log_note=args.log_note,
            experiment_id=args.experiment_id,
            optimization=optimization,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0 if records and all(r.summary.one_batch.get("verified") for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
