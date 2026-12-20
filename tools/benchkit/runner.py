"""统一压测入口（P3）：profile 展开、服务启停、执行、落库与基线对比。"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import sys
from pathlib import Path
from typing import Any

from tools.benchkit import aggregate, compare, datasets, offline
from tools.benchkit.profiles import Profile, available_profiles, load_profile
from tools.benchkit.sampler import StatsSampler, peak_memory_gb
from tools.benchkit.schema import (
    RunMeta,
    RunRecord,
    format_utc,
    make_run_id,
    utc_now,
)
from tools.benchkit.server_ctl import (
    ServerController,
    base_url_from_config,
    build_server_command,
)
from tools.benchkit.store import RunStore
from tools.logbook import git_commit, gpu_env, insert_log_entry

_OFFLINE_ENGINE_KEYS = {
    "model",
    "model_source",
    "device",
    "dtype",
    "page_size",
    "max_running_req",
    "num_pages",
    "max_seq_len",
    "max_extend_tokens",
    "memory_ratio",
    "cache_type",
    "attention_backend",
    "sched_policy",
}


def _normalize_slo(value: Any) -> dict[str, float] | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return aggregate.parse_slo(value)
    if isinstance(value, dict):
        spec = ",".join(f"{key}={val}" for key, val in value.items())
        return aggregate.parse_slo(spec)
    raise ValueError(f"invalid slo value: {value!r}")


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def _short_id_params(
    params: dict[str, Any],
    sweep_keys: list[str],
    repeat_index: int,
    repeats: int,
) -> dict[str, Any]:
    short = {
        "concurrency": "c",
        "input_len": "in",
        "output_len": "out",
        "num_requests": "n",
        "shared_prefix": "sp",
        "seed": "seed",
    }
    result: dict[str, Any] = {}
    for key, alias in short.items():
        if key in params and params[key] is not None:
            result[alias] = params[key]
    for key in sweep_keys:
        if key not in short and key in params:
            result[key] = params[key]
    if repeats > 1:
        result["r"] = repeat_index
    return result


def _unique_run_id(store: RunStore, base_id: str, used: set[str]) -> str:
    candidate = base_id
    suffix = 1
    while candidate in used or store.get(candidate) is not None:
        candidate = f"{base_id}-{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _base_meta_args(
    *,
    store: RunStore,
    used_ids: set[str],
    label: str,
    mode: str,
    model: str,
    tags: list[str],
    notes: str,
    id_params: dict[str, Any],
) -> RunMeta:
    created = utc_now()
    commit = git_commit()
    base_id = make_run_id(created, label, commit, id_params)
    run_id = _unique_run_id(store, base_id, used_ids)
    return RunMeta(
        run_id=run_id,
        created_at=format_utc(created),
        label=label,
        mode=mode,
        model=model,
        git_commit=commit,
        tags=list(tags),
        notes=notes,
    )


def _server_client_config(params: dict[str, Any], base_url: str, model: str) -> Any:
    from tools.benchkit.client import ClientConfig

    return ClientConfig(
        base_url=base_url,
        model=model,
        num_requests=int(params["num_requests"]),
        concurrency=int(params["concurrency"]),
        input_len=int(params["input_len"]),
        output_len=int(params["output_len"]),
        stream=bool(params.get("stream", True)),
        timeout_s=float(params.get("timeout_s", 600.0)),
        warmup=int(params.get("warmup", 0)),
        ignore_eos=True,
        temperature=float(params.get("temperature", 0.0)),
    )


def _build_serving_prompts(
    params: dict[str, Any],
    tokenizer: Any,
) -> list[str]:
    input_len = int(params["input_len"])
    num_requests = int(params["num_requests"])
    shared_prefix = int(params.get("shared_prefix", 0))
    seed = int(params.get("seed", 0))
    if bool(params.get("exact_input", False)):
        if tokenizer is None:
            raise ValueError("exact_input requires a tokenizer")
        if shared_prefix > 0:
            raise ValueError("exact_input does not support shared_prefix > 0")
        return datasets.make_exact_chat_prompts(tokenizer, input_len, num_requests, seed=seed)
    return datasets.make_text_prompts(
        input_len, num_requests, shared_prefix=shared_prefix, seed=seed
    )


def execute_serving_run(
    *,
    profile: Profile,
    params: dict[str, Any],
    server_config: dict[str, Any],
    base_url: str,
    bench_dir: Path,
    run_label: str,
    tags: list[str],
    notes: str = "",
    repeat_index: int = 0,
    repeats: int = 1,
    sweep_keys: list[str] | None = None,
    tokenizer: Any = None,
    store: RunStore | None = None,
    launch_server: bool = False,
    server_log: str | None = None,
) -> RunRecord:
    from tools.benchkit.client import run_requests

    store = store or RunStore(bench_dir)
    model = str(server_config.get("model", ""))
    slo = _normalize_slo(params.get("slo"))
    prompts = _build_serving_prompts(params, tokenizer)
    cfg = _server_client_config(params, base_url, model)

    sample_interval = float(params.get("sample_interval", 0.2))
    sampler = StatsSampler(base_url, interval_s=sample_interval) if sample_interval > 0 else None
    if sampler is not None:
        sampler.start()
    server_stats: list[dict[str, Any]] = []
    try:
        output = run_requests(cfg, prompts=prompts)
    finally:
        if sampler is not None:
            server_stats = sampler.stop()

    summary = aggregate.summarize(output.requests, output.wall_time_s, slo_ms=slo)
    peak_mem = peak_memory_gb(server_stats)
    if peak_mem is not None:
        summary.peak_memory_gb = peak_mem

    id_params = _short_id_params(
        params, sweep_keys or [], repeat_index=repeat_index, repeats=repeats
    )
    meta = _base_meta_args(
        store=store,
        used_ids=set(),
        label=run_label,
        mode="serving",
        model=model,
        tags=tags,
        notes=notes,
        id_params=id_params,
    )
    config: dict[str, Any] = {
        "mode": "serving",
        "profile": profile.name,
        "model": model,
        "device": server_config.get("device"),
        "server": dict(server_config),
        "bench": dict(params),
        "num_requests": int(params["num_requests"]),
        "concurrency": int(params["concurrency"]),
        "input_len": int(params["input_len"]),
        "output_len": int(params["output_len"]),
        "stream": bool(params.get("stream", True)),
        "warmup": int(params.get("warmup", 0)),
        "seed": int(params.get("seed", 0)),
        "shared_prefix": int(params.get("shared_prefix", 0)),
        "exact_input": bool(params.get("exact_input", False)),
        "slo_ms": slo,
        "sample_interval_s": sample_interval,
        "base_url": base_url,
        "launch_server": launch_server,
        "server_log": server_log,
        "repeats": repeats,
        "repeat_index": repeat_index,
    }
    record = RunRecord(
        meta=meta,
        config=config,
        summary=summary,
        requests=list(output.requests),
        server_stats=server_stats,
    )
    store.save(record)
    return record


def build_offline_config(
    engine_config: dict[str, Any],
    params: dict[str, Any],
) -> offline.OfflineConfig:
    merged = dict(engine_config)
    if "attn" in merged and "attention_backend" not in merged:
        merged["attention_backend"] = merged.pop("attn")
    if "max_running_requests" in merged and "max_running_req" not in merged:
        merged["max_running_req"] = merged.pop("max_running_requests")
    unknown = set(merged) - _OFFLINE_ENGINE_KEYS
    if unknown:
        raise ValueError(f"unknown offline config keys: {sorted(unknown)}")
    kwargs = {key: merged[key] for key in _OFFLINE_ENGINE_KEYS if key in merged}
    kwargs.update(
        num_requests=int(params["num_requests"]),
        input_len=int(params["input_len"]),
        output_len=int(params["output_len"]),
        warmup=int(params.get("warmup", 0)),
        shared_prefix=int(params.get("shared_prefix", 0)),
        seed=int(params.get("seed", 0)),
        slo_ms=_normalize_slo(params.get("slo")),
    )
    return offline.OfflineConfig(**kwargs)


def execute_offline_run(
    *,
    profile: Profile,
    params: dict[str, Any],
    engine_config: dict[str, Any],
    bench_dir: Path,
    run_label: str,
    tags: list[str],
    notes: str = "",
    repeat_index: int = 0,
    repeats: int = 1,
    sweep_keys: list[str] | None = None,
    llm: Any = None,
    store: RunStore | None = None,
) -> RunRecord:
    store = store or RunStore(bench_dir)
    cfg = build_offline_config(engine_config, params)
    if llm is None:
        llm = offline.build_llm(cfg)
    output = offline.run_offline_requests(llm, cfg)
    summary = aggregate.summarize(output.requests, output.wall_time_s, slo_ms=cfg.slo_ms)
    peak_mem = offline.offline_peak_memory_gb(llm)
    if peak_mem is not None:
        summary.peak_memory_gb = peak_mem

    id_params = _short_id_params(
        params, sweep_keys or [], repeat_index=repeat_index, repeats=repeats
    )
    meta = _base_meta_args(
        store=store,
        used_ids=set(),
        label=run_label,
        mode="offline",
        model=cfg.model,
        tags=tags,
        notes=notes,
        id_params=id_params,
    )
    config: dict[str, Any] = {
        "mode": "offline",
        "profile": profile.name,
        "model": cfg.model,
        "device": cfg.device,
        "offline": dict(engine_config),
        "bench": dict(params),
        "num_requests": cfg.num_requests,
        "input_len": cfg.input_len,
        "output_len": cfg.output_len,
        "warmup": cfg.warmup,
        "seed": cfg.seed,
        "shared_prefix": cfg.shared_prefix,
        "slo_ms": cfg.slo_ms,
        "repeats": repeats,
        "repeat_index": repeat_index,
    }
    record = RunRecord(
        meta=meta,
        config=config,
        summary=summary,
        requests=list(output.requests),
        server_stats=[],
    )
    store.save(record)
    return record


def _format_value(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def format_run_summary(record: RunRecord) -> str:
    summary = record.summary
    parts = [
        f"run_id={record.meta.run_id}",
        f"ok={summary.ok} failed={summary.failed}",
        f"TTFT p50={summary.ttft_ms.get('p50', 0):.1f}ms p99={summary.ttft_ms.get('p99', 0):.1f}ms",
        f"ITL p50={summary.itl_ms.get('p50', 0):.1f}ms p99={summary.itl_ms.get('p99', 0):.1f}ms",
        f"tput={summary.output_throughput_tok_s:.1f} tok/s",
        f"steady={_format_value(summary.steady_state_output_throughput_tok_s)} tok/s",
        f"peak_mem={_format_value(summary.peak_memory_gb)} GB",
    ]
    if summary.goodput:
        parts.append(f"goodput={summary.goodput.get('slo_attainment', 0.0) * 100:.1f}%")
    return " ".join(parts)


def format_log_entry(
    record: RunRecord,
    *,
    profile_name: str,
    params: dict[str, Any],
    compare_result: compare.CompareResult | None,
    log_stage: int,
    log_note: str,
) -> str:
    meta = {
        "torch_version": _package_version("torch"),
        "transformers_version": _package_version("transformers"),
        "device": str(record.config.get("device") or "unknown"),
    }
    summary = record.summary
    lines = [
        f"### {datetime.date.today().isoformat()} — Bench Runner {profile_name} （阶段 {log_stage}）",
        "",
        f"- commit: `{git_commit()}`",
        f"- 环境: {gpu_env(meta, str(record.config.get('device') or 'unknown'))}",
        f"- run_id: `{record.meta.run_id}`",
        f"- 配置: mode={record.meta.mode} profile={profile_name} "
        f"reqs={params.get('num_requests')} concurrency={params.get('concurrency', '-')} "
        f"input={params.get('input_len')} output={params.get('output_len')} "
        f"warmup={params.get('warmup', 0)} "
        f"slo={params.get('slo')}",
        f"- 结果: ok={summary.ok} failed={summary.failed} "
        f"TTFT p50={summary.ttft_ms.get('p50', 0):.1f}ms p99={summary.ttft_ms.get('p99', 0):.1f}ms "
        f"ITL p50={summary.itl_ms.get('p50', 0):.1f}ms p99={summary.itl_ms.get('p99', 0):.1f}ms "
        f"TPOT p50={summary.tpot_ms.get('p50', 0):.1f}ms E2EL p50={summary.e2el_ms.get('p50', 0):.1f}ms "
        f"吞吐={summary.output_throughput_tok_s:.1f} tok/s "
        f"steady={_format_value(summary.steady_state_output_throughput_tok_s)} tok/s "
        f"peak_mem={_format_value(summary.peak_memory_gb)} GB",
    ]
    if summary.goodput:
        lines.append(
            f"- goodput: slo_attainment={summary.goodput.get('slo_attainment', 0.0):.3f} "
            f"good_requests={summary.goodput.get('good_requests', 0)}"
        )
    if compare_result is not None:
        status = "PASS" if compare_result.passed else "FAIL"
        lines.append(
            f"- compare: baseline=`{compare_result.baseline_run_id}` "
            f"status={status} regressions={compare_result.regressions or 'none'}"
        )
    if summary.failed:
        first_error = next((req.error for req in record.requests if not req.ok), None)
        if first_error:
            lines.append(f"- 首个错误: `{first_error}`")
    lines += ["", f"- 结论 / 下一步: {log_note}", ""]
    return "\n".join(lines)


def _derive_offline_config(profile: Profile) -> dict[str, Any]:
    if profile.offline:
        return dict(profile.offline)
    server = profile.server
    derived: dict[str, Any] = {}
    for key in (
        "model",
        "model_source",
        "device",
        "dtype",
        "page_size",
        "cache_type",
        "attention_backend",
        "max_extend_tokens",
        "max_seq_len",
        "memory_ratio",
        "num_pages",
    ):
        if key in server:
            derived[key] = server[key]
    if "max_running_requests" in server:
        derived["max_running_req"] = server["max_running_requests"]
    return derived


def _derive_serving_config(profile: Profile) -> dict[str, Any]:
    if profile.server:
        return dict(profile.server)
    opts = profile.offline
    derived: dict[str, Any] = {}
    for key in (
        "model",
        "model_source",
        "device",
        "dtype",
        "page_size",
        "cache_type",
        "attention_backend",
        "max_extend_tokens",
        "num_pages",
    ):
        if key in opts:
            derived[key] = opts[key]
    if "max_running_req" in opts:
        derived["max_running_requests"] = opts["max_running_req"]
    derived.setdefault("port", 1919)
    derived.setdefault("stats_interval", 0.2)
    return derived


def run_profile(
    profile: Profile,
    *,
    bench_dir: Path,
    base_url: str | None = None,
    run_label: str | None = None,
    extra_tags: list[str] | None = None,
    repeats: int | None = None,
    baseline: str | None = None,
    latency_threshold: float = 0.10,
    throughput_threshold: float = 0.10,
    append_log: bool = False,
    log_path: Path = Path("experiments/log.md"),
    log_stage: int = 6,
    log_note: str = "待填",
    tokenizer: Any = None,
    llm: Any = None,
    printer: Any = print,
) -> tuple[list[RunRecord], list[compare.CompareResult], int]:
    bench_dir = Path(bench_dir)
    store = RunStore(bench_dir)
    profile.validate()
    repeats = profile.repeats if repeats is None else repeats
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    label = run_label or profile.name
    tags = list(dict.fromkeys([*profile.tags, *(extra_tags or []), f"profile:{profile.name}"]))
    notes = "" if log_note == "待填" else log_note
    cases = profile.cases()
    sweep_keys = [key for key, value in profile.bench.items() if isinstance(value, list)]

    records: list[RunRecord] = []
    comparisons: list[compare.CompareResult] = []
    current_ids: set[str] = set()
    failed_compare = False
    thresholds = compare.RegressionThresholds(
        latency_pct=latency_threshold, throughput_pct=throughput_threshold
    )

    def maybe_compare(record: RunRecord) -> None:
        nonlocal failed_compare
        result: compare.CompareResult | None = None
        if baseline is not None:
            base_record = compare.resolve_baseline(store, record, baseline, exclude_ids=current_ids)
            if base_record is None:
                failed_compare = True
                printer(f"baseline not found for run {record.meta.run_id} (selector={baseline})")
            else:
                result = compare.compare_runs(base_record, record, thresholds)
                comparisons.append(result)
                printer(compare.format_compare_table(result))
        if append_log:
            entry = format_log_entry(
                record,
                profile_name=profile.name,
                params=record.config.get("bench", {}),
                compare_result=result,
                log_stage=log_stage,
                log_note=log_note,
            )
            insert_log_entry(Path(log_path), log_stage, entry)
        current_ids.add(record.meta.run_id)

    if profile.mode == "offline":
        offline_llm = llm
        engine_config = dict(profile.offline)
        if offline_llm is None:
            offline_llm = offline.build_llm(build_offline_config(engine_config, cases[0]))
        for params in cases:
            for repeat_index in range(repeats):
                record = execute_offline_run(
                    profile=profile,
                    params=params,
                    engine_config=engine_config,
                    bench_dir=bench_dir,
                    run_label=label,
                    tags=tags,
                    notes=notes,
                    repeat_index=repeat_index,
                    repeats=repeats,
                    sweep_keys=sweep_keys,
                    llm=offline_llm,
                    store=store,
                )
                records.append(record)
                printer(f"[offline] {format_run_summary(record)}")
                maybe_compare(record)
    else:
        server_config = dict(profile.server)
        controller: ServerController | None = None
        server_log: str | None = None
        resolved_base_url = base_url
        if resolved_base_url is None:
            resolved_base_url = base_url_from_config(server_config)
            stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
            log_file = bench_dir / "logs" / f"server-{stamp}-{profile.name}.log"
            server_log = str(log_file)
            controller = ServerController(
                build_server_command(server_config),
                base_url=resolved_base_url,
                log_path=log_file,
                startup_timeout=float(server_config.get("startup_timeout", 600.0)),
            )
            controller.start()
            try:
                controller.wait_ready()
            except Exception:
                controller.stop()
                raise
        try:
            if tokenizer is None and any(bool(p.get("exact_input", False)) for p in cases):
                from minisgl.utils import load_tokenizer

                tokenizer = load_tokenizer(
                    str(server_config.get("model", "")),
                    str(server_config.get("model_source", "modelscope")),
                )
            for params in cases:
                for repeat_index in range(repeats):
                    record = execute_serving_run(
                        profile=profile,
                        params=params,
                        server_config=server_config,
                        base_url=resolved_base_url,
                        bench_dir=bench_dir,
                        run_label=label,
                        tags=tags,
                        notes=notes,
                        repeat_index=repeat_index,
                        repeats=repeats,
                        sweep_keys=sweep_keys,
                        tokenizer=tokenizer,
                        store=store,
                        launch_server=controller is not None,
                        server_log=server_log,
                    )
                    records.append(record)
                    printer(f"[serving] {format_run_summary(record)}")
                    maybe_compare(record)
        finally:
            if controller is not None:
                controller.stop()

    exit_code = 0
    if not records:
        exit_code = 1
    if any(record.summary.failed > 0 for record in records):
        exit_code = 1
    if failed_compare or any(not result.passed for result in comparisons):
        exit_code = 1
    return records, comparisons, exit_code


def _parse_int_or_list(text: str) -> int | list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError(f"empty int list: {text!r}")
    return values[0] if len(values) == 1 else values


def _apply_cli_overrides(profile: Profile, args: argparse.Namespace, mode: str) -> None:
    if mode != profile.mode:
        profile.mode = mode
        if mode == "offline":
            profile.offline = _derive_offline_config(profile)
            profile.server = {}
        else:
            profile.server = _derive_serving_config(profile)
            profile.offline = {}

    bench_overrides: dict[str, Any] = {}
    if args.num_requests is not None:
        bench_overrides["num_requests"] = args.num_requests
    if args.concurrency is not None:
        bench_overrides["concurrency"] = _parse_int_or_list(args.concurrency)
    if args.input_len is not None:
        bench_overrides["input_len"] = _parse_int_or_list(args.input_len)
    if args.output_len is not None:
        bench_overrides["output_len"] = _parse_int_or_list(args.output_len)
    if args.warmup is not None:
        bench_overrides["warmup"] = args.warmup
    if args.seed is not None:
        bench_overrides["seed"] = args.seed
    if args.shared_prefix is not None:
        bench_overrides["shared_prefix"] = args.shared_prefix
    if args.slo is not None:
        bench_overrides["slo"] = _normalize_slo(args.slo)
    if args.sample_interval is not None:
        bench_overrides["sample_interval"] = args.sample_interval
    if args.exact_input is not None:
        bench_overrides["exact_input"] = args.exact_input
    if args.timeout is not None:
        bench_overrides["timeout_s"] = args.timeout
    profile.bench.update(bench_overrides)

    target = profile.server if mode == "serving" else profile.offline
    if args.model is not None:
        target["model"] = args.model
    if args.model_source is not None:
        target["model_source"] = args.model_source
    if args.device is not None:
        target["device"] = args.device
    if args.dtype is not None:
        target["dtype"] = args.dtype
    if args.page_size is not None:
        target["page_size"] = args.page_size
    if args.cache_type is not None:
        target["cache_type"] = args.cache_type
    if args.max_running_requests is not None:
        if mode == "serving":
            target["max_running_requests"] = args.max_running_requests
        else:
            target["max_running_req"] = args.max_running_requests
    if args.attention_backend is not None:
        target["attention_backend"] = args.attention_backend
    if args.max_extend_tokens is not None:
        target["max_extend_tokens"] = args.max_extend_tokens
    if args.num_pages is not None:
        target["num_pages"] = args.num_pages
    if mode == "serving":
        if args.host is not None:
            target["host"] = args.host
        if args.port is not None:
            target["port"] = args.port


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统一 Bench Runner：profile / 矩阵 / 基线对比")
    parser.add_argument("--profile", default="smoke", help="内置 profile 名或 profile JSON 路径")
    parser.add_argument("--list-profiles", action="store_true", help="列出内置 profile")
    parser.add_argument("--mode", choices=("serving", "offline"), default=None)
    parser.add_argument("--base-url", default=None, help="连接已有服务，不自动启动")
    parser.add_argument("--bench-dir", type=Path, default=Path("out/bench"))
    parser.add_argument("--run-label", default=None)
    parser.add_argument("--tag", action="append", default=[])
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--baseline", default=None, help="baseline run_id 或 latest")
    parser.add_argument("--latency-threshold", type=float, default=0.10)
    parser.add_argument("--throughput-threshold", type=float, default=0.10)
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-source", choices=("modelscope", "huggingface"), default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default=None)
    parser.add_argument("--page-size", type=int, default=None)
    parser.add_argument("--cache-type", choices=("naive", "radix"), default=None)
    parser.add_argument("--max-running-requests", type=int, default=None)
    parser.add_argument("--attention-backend", "--attn", dest="attention_backend", default=None)
    parser.add_argument("--max-extend-tokens", type=int, default=None)
    parser.add_argument("--num-pages", type=int, default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--num-requests", type=int, default=None)
    parser.add_argument("--concurrency", default=None, help="整数或逗号分隔的矩阵")
    parser.add_argument("--input-len", default=None, help="整数或逗号分隔的矩阵")
    parser.add_argument("--output-len", default=None, help="整数或逗号分隔的矩阵")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--shared-prefix", type=int, default=None)
    parser.add_argument("--exact-input", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--slo", default=None)
    parser.add_argument("--sample-interval", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--log-path", type=Path, default=Path("experiments/log.md"))
    parser.add_argument("--log-stage", type=int, default=6)
    parser.add_argument("--log-note", default="待填")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_profiles:
        print("\n".join(available_profiles()))
        return 0
    try:
        profile = load_profile(args.profile)
        mode = args.mode or profile.mode
        _apply_cli_overrides(profile, args, mode)
        profile.validate()
        _records, _comparisons, exit_code = run_profile(
            profile,
            bench_dir=args.bench_dir,
            base_url=args.base_url,
            run_label=args.run_label,
            extra_tags=list(args.tag),
            repeats=args.repeats,
            baseline=args.baseline,
            latency_threshold=args.latency_threshold,
            throughput_threshold=args.throughput_threshold,
            append_log=args.append_log,
            log_path=args.log_path,
            log_stage=args.log_stage,
            log_note=args.log_note,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
