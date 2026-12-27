"""统一压测入口（schema v2）：profile 展开、服务启停、执行、落库与基线对比。"""

from __future__ import annotations

import argparse
import datetime
import gc
import importlib.metadata
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from tools.benchkit import aggregate, compare, correctness, datasets, experiments, offline, repeats
from tools.benchkit.profiles import Profile, available_profiles, load_profile
from tools.benchkit.sampler import StatsSampler, peak_memory_gb
from tools.benchkit.schema import (
    MetricSummary,
    RunMeta,
    RunRecord,
    format_utc,
    make_run_id,
    utc_now,
)
from tools.benchkit.server_ctl import (
    SERVER_ARG_FLAGS,
    ServerController,
    base_url_from_config,
    build_server_command,
)
from tools.benchkit.spec import (
    ARRIVAL_PATTERNS,
    CACHE_STATES,
    KV_QUANT_METHODS,
    MODEL_QUANT_METHODS,
    PARALLELISM_TYPES,
    SCHEDULER_POLICIES,
    WORKLOAD_SCENARIOS,
    build_engine_spec_dict,
    build_environment_spec,
    build_workload_spec_dict,
    ensure_supported_engine_features,
    normalize_optimization,
    parse_optimization_switch,
    validate_specs,
)
from tools.benchkit.store import RunStore
from tools.logbook import git_commit, gpu_env, insert_log_entry
from tools.workloads import PROMPTS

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
    "cuda_graph_max_bs",
    "cuda_graph_bs",
    "disable_overlap_scheduling",
}
_ENGINE_SPEC_ONLY_KEYS = {
    "parallelism",
    "model_quantization",
    "kv_cache_quantization",
    "kv_quantization",
    "cuda_graph",
}
_SERVING_ONLY_KEYS = {
    "port",
    "host",
    "stats_interval",
    "startup_timeout",
    "silent_output",
    "log_level",
    "num_tokenizer",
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


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip().lower())
    return cleaned.strip("-") or "run"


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
        "shared_prefix_len": "sp",
        "seed": "seed",
    }
    result: dict[str, Any] = {}
    for key, alias in short.items():
        if key in params and params[key] is not None and alias not in result:
            result[alias] = params[key]
    for key in sweep_keys:
        if key not in short and key in params:
            result[key] = params[key]
    if repeats > 1:
        result["r"] = repeat_index
    return result


def _case_id(params: dict[str, Any], sweep_keys: list[str]) -> str:
    if sweep_keys:
        parts = [f"{key}_{_slug(str(params.get(key)))}" for key in sweep_keys]
        return "-".join(parts)
    return (
        f"c{params.get('concurrency')}-in{params.get('input_len')}"
        f"-out{params.get('output_len')}-n{params.get('num_requests')}"
    )


def _sweep_axis(params: dict[str, Any], sweep_keys: list[str]) -> dict[str, Any] | None:
    if not sweep_keys:
        return None
    if len(sweep_keys) == 1:
        key = sweep_keys[0]
        return {"name": key, "value": params.get(key)}
    return {"name": ",".join(sweep_keys), "value": {key: params.get(key) for key in sweep_keys}}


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
        source="bench_store",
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


def _shared_prefix_len(params: dict[str, Any]) -> int:
    value = params.get("shared_prefix_len")
    if value is None:
        value = params.get("shared_prefix", 0)
    return int(value or 0)


def _build_serving_prompts(params: dict[str, Any], tokenizer: Any) -> list[str]:
    input_len = int(params["input_len"])
    num_requests = int(params["num_requests"])
    shared_prefix = _shared_prefix_len(params)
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


def _assign_cache_phases(records: list[Any], scenario: str, cache_state: str) -> None:
    ordered = sorted(records, key=lambda record: record.index)
    if scenario != "prefix_cache":
        for record in ordered:
            record.cache_phase = "none"
        return
    if any(record.cached_tokens > 0 for record in ordered):
        for record in ordered:
            record.cache_phase = "warm" if record.cached_tokens > 0 else "cold"
    elif cache_state == "cold":
        for record in ordered:
            record.cache_phase = "cold"
    elif cache_state == "warm":
        for record in ordered:
            record.cache_phase = "warm"
    else:
        for index, record in enumerate(ordered):
            record.cache_phase = "cold" if index == 0 else "warm"


def _fetch_engine_info(
    base_url: str, *, attempts: int = 5, timeout_s: float = 1.0, delay_s: float = 0.1
) -> dict[str, Any] | None:
    url = base_url.rstrip("/") + "/api/engine"
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode("utf-8"))
                    if (
                        isinstance(data, dict)
                        and data.get("available", True)
                        and data.get("engine")
                    ):
                        return data
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
        except Exception:
            pass
        if attempt + 1 < attempts:
            time.sleep(delay_s)
    return None


def _post_json(
    url: str, payload: dict[str, Any] | None = None, *, timeout_s: float = 10.0
) -> dict[str, Any]:
    data = json.dumps(payload or {}).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        raw = response.read().decode("utf-8")
    return json.loads(raw) if raw else {}


def _wait_profile_trace(base_url: str, *, timeout_s: float = 3.0) -> str | None:
    url = base_url.rstrip("/") + "/stats"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                data = json.loads(response.read().decode("utf-8"))
            if isinstance(data, dict) and not data.get("profile_active"):
                trace_path = data.get("profile_trace_path")
                if trace_path:
                    return str(trace_path)
        except Exception:
            pass
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.1)


def _cuda_graph_cli_flags(engine_config: dict[str, Any]) -> dict[str, Any]:
    """把嵌套 cuda_graph spec 映射为服务端 CLI 字段（显式平铺字段优先）。"""
    cuda_spec = engine_config.get("cuda_graph")
    if not isinstance(cuda_spec, dict):
        return {}
    flags: dict[str, Any] = {}
    if "cuda_graph_bs" not in engine_config and "cuda_graph_max_bs" not in engine_config:
        if not cuda_spec.get("enabled"):
            return {}
        captured = cuda_spec.get("captured_batch_sizes")
        max_bs = cuda_spec.get("max_capture_batch_size")
        if captured:
            flags["cuda_graph_bs"] = list(captured)
        elif isinstance(max_bs, int) and max_bs > 0:
            flags["cuda_graph_max_bs"] = max_bs
    return flags


def _server_cli_config(engine_config: dict[str, Any]) -> dict[str, Any]:
    allowed = set(SERVER_ARG_FLAGS) | _ENGINE_SPEC_ONLY_KEYS
    unknown = set(engine_config) - allowed
    if unknown:
        raise ValueError(f"unknown engine config keys for serving: {sorted(unknown)}")
    cli = {key: value for key, value in engine_config.items() if key in SERVER_ARG_FLAGS}
    for key, value in _cuda_graph_cli_flags(engine_config).items():
        cli.setdefault(key, value)
    return cli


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
    runtime_info: dict[str, Any] | None = None,
    experiment_id: str | None = None,
    case_id: str | None = None,
    correctness: dict[str, Any] | None = None,
    correctness_outputs: list[dict[str, Any]] | None = None,
    optimization: dict[str, Any] | None = None,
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

    scenario = str(params.get("scenario") or "custom")
    cache_state = str(params.get("cache_state") or "none")
    _assign_cache_phases(output.requests, scenario, cache_state)

    if runtime_info is None:
        runtime_info = _fetch_engine_info(base_url, attempts=1)
    engine_spec = build_engine_spec_dict(server_config, runtime=runtime_info)
    ensure_supported_engine_features(engine_spec)
    workload_spec = build_workload_spec_dict(
        params, sweep_axis=_sweep_axis(params, sweep_keys or [])
    )
    workload_spec, engine_spec = validate_specs(workload_spec, engine_spec)
    environment = build_environment_spec(
        runtime=runtime_info,
        samples=server_stats,
        device=str(server_config.get("device") or ""),
    )

    summary = aggregate.summarize(output.requests, output.wall_time_s, slo_ms=slo)
    summary = aggregate.enrich_summary_with_stats(summary, server_stats)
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
        "shared_prefix": _shared_prefix_len(params),
        "shared_prefix_len": _shared_prefix_len(params),
        "scenario": scenario,
        "cache_state": cache_state,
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
        experiment_id=experiment_id,
        case_id=case_id or _case_id(params, sweep_keys or []),
        workload=workload_spec,
        engine=engine_spec,
        environment=environment,
        repeat_index=repeat_index,
        repeat_count=repeats,
        correctness=correctness,
        correctness_outputs=list(correctness_outputs or []),
        optimization=optimization,
    )
    store.save(record)
    return record


def build_offline_config(
    engine_config: dict[str, Any],
    params: dict[str, Any],
) -> offline.OfflineConfig:
    merged = dict(engine_config)
    for key, value in _cuda_graph_cli_flags(engine_config).items():
        merged.setdefault(key, value)
    for spec_key in _ENGINE_SPEC_ONLY_KEYS:
        merged.pop(spec_key, None)
    if "cuda_graph_bs" in merged:
        merged["cuda_graph_bs"] = _normalize_graph_bs_value(merged["cuda_graph_bs"])
    if "attn" in merged and "attention_backend" not in merged:
        merged["attention_backend"] = merged.pop("attn")
    if "max_running_requests" in merged and "max_running_req" not in merged:
        merged["max_running_req"] = merged.pop("max_running_requests")
    if "scheduler_policy" in merged and "sched_policy" not in merged:
        merged["sched_policy"] = merged.pop("scheduler_policy")
    if "max_seq_len_override" in merged and "max_seq_len" not in merged:
        merged["max_seq_len"] = merged.pop("max_seq_len_override")
    unknown = set(merged) - _OFFLINE_ENGINE_KEYS
    if unknown:
        raise ValueError(f"unknown offline config keys: {sorted(unknown)}")
    kwargs = {key: merged[key] for key in _OFFLINE_ENGINE_KEYS if key in merged}
    kwargs.update(
        num_requests=int(params["num_requests"]),
        input_len=int(params["input_len"]),
        output_len=int(params["output_len"]),
        warmup=int(params.get("warmup", 0)),
        shared_prefix=_shared_prefix_len(params),
        seed=int(params.get("seed", 0)),
        slo_ms=_normalize_slo(params.get("slo")),
    )
    return offline.OfflineConfig(**kwargs)


def _offline_engine_runtime(cfg: offline.OfflineConfig, llm: Any) -> dict[str, Any]:
    try:
        from minisgl.attention import describe_attention_backend

        attn_info = describe_attention_backend(llm.engine.attn_backend)
    except Exception:
        attn_info = {
            "backend": "unknown",
            "prefill_backend": "unknown",
            "decode_backend": "unknown",
        }
    dtype_name = str(getattr(llm.engine, "dtype", cfg.dtype)).replace("torch.", "")
    page_size = int(getattr(llm.engine, "page_size", cfg.page_size))
    num_pages = int(getattr(llm.engine, "num_pages", cfg.num_pages or 0))
    scheduler = getattr(llm, "scheduler", None)
    policy = str(getattr(scheduler, "sched_policy", cfg.sched_policy))
    prefill_manager = getattr(scheduler, "prefill_manager", None)
    max_extend = int(
        getattr(prefill_manager, "max_extend_tokens", cfg.max_extend_tokens)
        if prefill_manager is not None
        else cfg.max_extend_tokens
    )
    engine = getattr(llm, "engine", None)
    cuda_graph_info: dict[str, Any] | None = None
    if engine is not None and hasattr(engine, "cuda_graph_info"):
        try:
            cuda_graph_info = engine.cuda_graph_info()
        except Exception:
            cuda_graph_info = None
    if cuda_graph_info is None:
        cuda_graph_info = {
            "enabled": False,
            "captured_batch_sizes": [],
            "max_capture_batch_size": None,
        }
    return {
        "model": {
            "id": cfg.model,
            "dtype": dtype_name,
            "quantization": {"method": "none", "bits": None, "group_size": None},
        },
        "attention": {
            **attn_info,
            "page_size": page_size,
            "extra": {},
        },
        "kv_cache": {
            "management": "radix" if cfg.cache_type == "radix" else "paged",
            "prefix_cache_type": cfg.cache_type,
            "page_size": page_size,
            "num_pages": num_pages,
            "token_capacity": num_pages * page_size,
            "num_pages_override": None,
            "memory_ratio": cfg.memory_ratio,
            "gpu_memory_utilization": cfg.memory_ratio,
            "quantization": {"method": "none", "bits": None},
        },
        "scheduler": {
            "mode": "continuous_batching",
            "policy": policy,
            "chunked_prefill": max_extend > 0,
            "max_extend_tokens": max_extend,
            "max_running_req": int(getattr(llm.engine, "max_running_req", cfg.max_running_req)),
            "overlap_scheduling": getattr(scheduler, "overlap_enabled", None),
            "pd_separation": {"enabled": False},
        },
        "parallelism": {
            "type": "single",
            "tp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "world_size": 1,
        },
        "cuda_graph": cuda_graph_info,
    }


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
    experiment_id: str | None = None,
    case_id: str | None = None,
    correctness: dict[str, Any] | None = None,
    correctness_outputs: list[dict[str, Any]] | None = None,
    optimization: dict[str, Any] | None = None,
) -> RunRecord:
    store = store or RunStore(bench_dir)
    engine_for_spec = build_engine_spec_dict(engine_config)
    ensure_supported_engine_features(engine_for_spec)
    cfg = build_offline_config(engine_config, params)
    if llm is None:
        llm = offline.build_llm(cfg)
    output = offline.run_offline_requests(llm, cfg)
    scenario = str(params.get("scenario") or "custom")
    cache_state = str(params.get("cache_state") or "none")
    _assign_cache_phases(output.requests, scenario, cache_state)
    summary = aggregate.summarize(output.requests, output.wall_time_s, slo_ms=cfg.slo_ms)
    peak_mem = offline.offline_peak_memory_gb(llm)
    if peak_mem is not None:
        summary.peak_memory_gb = peak_mem
        memory = dict(summary.memory)
        memory.setdefault("torch_peak_allocated_gb", peak_mem)
        summary.memory = memory

    workload_spec = build_workload_spec_dict(
        params, sweep_axis=_sweep_axis(params, sweep_keys or [])
    )
    runtime_engine = _offline_engine_runtime(cfg, llm)
    engine_spec = build_engine_spec_dict(engine_config, runtime={"engine": runtime_engine})
    ensure_supported_engine_features(engine_spec)
    workload_spec, engine_spec = validate_specs(workload_spec, engine_spec)
    environment = build_environment_spec(device=cfg.device)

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
        "scenario": scenario,
        "cache_state": cache_state,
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
        experiment_id=experiment_id,
        case_id=case_id or _case_id(params, sweep_keys or []),
        workload=workload_spec,
        engine=engine_spec,
        environment=environment,
        repeat_index=repeat_index,
        repeat_count=repeats,
        correctness=correctness,
        correctness_outputs=list(correctness_outputs or []),
        optimization=optimization,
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
        f"scenario={record.workload.get('scenario', 'custom')}",
        f"ok={summary.ok} failed={summary.failed}",
        f"TTFT p50={summary.ttft_ms.get('p50', 0):.1f}ms p95={summary.ttft_ms.get('p95', 0):.1f}ms p99={summary.ttft_ms.get('p99', 0):.1f}ms",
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
        f"- experiment_id: `{record.experiment_id}` case_id: `{record.case_id}`",
        f"- 配置: mode={record.meta.mode} scenario={record.workload.get('scenario', 'custom')} "
        f"profile={profile_name} reqs={params.get('num_requests')} "
        f"concurrency={params.get('concurrency', '-')} "
        f"input={params.get('input_len')} output={params.get('output_len')} "
        f"warmup={params.get('warmup', 0)} slo={params.get('slo')}",
        f"- 结果: ok={summary.ok} failed={summary.failed} "
        f"TTFT p50={summary.ttft_ms.get('p50', 0):.1f}ms p95={summary.ttft_ms.get('p95', 0):.1f}ms p99={summary.ttft_ms.get('p99', 0):.1f}ms "
        f"ITL p50={summary.itl_ms.get('p50', 0):.1f}ms p99={summary.itl_ms.get('p99', 0):.1f}ms "
        f"TPOT p50={summary.tpot_ms.get('p50', 0):.1f}ms E2EL p50={summary.e2el_ms.get('p50', 0):.1f}ms "
        f"输出吞吐={summary.output_throughput_tok_s:.1f} tok/s "
        f"prompt吞吐={summary.prompt_throughput_tok_s:.1f} tok/s "
        f"steady={_format_value(summary.steady_state_output_throughput_tok_s)} tok/s "
        f"peak_mem={_format_value(summary.peak_memory_gb)} GB",
    ]
    if summary.goodput:
        lines.append(
            f"- goodput: slo_attainment={summary.goodput.get('slo_attainment', 0.0):.3f} "
            f"good_requests={summary.goodput.get('good_requests', 0)}"
        )
    if summary.prefix_cache:
        lines.append(f"- prefix_cache: {summary.prefix_cache}")
    if compare_result is not None:
        status = "PASS" if compare_result.passed else "FAIL"
        lines.append(
            f"- compare: baseline=`{compare_result.baseline_run_id}` "
            f"status={status} regressions={compare_result.regressions or 'none'}"
        )
    if record.repeat_count > 1 or record.repeat_index > 0:
        lines.append(f"- repeats: {record.repeat_index + 1}/{record.repeat_count}")
    if record.correctness:
        status = "PASS" if record.correctness.get("passed") else "FAIL"
        lines.append(
            f"- correctness: mode={record.correctness.get('mode')} status={status} "
            f"matched={record.correctness.get('matched')}/{record.correctness.get('total')}"
        )
    if record.optimization:
        opt = record.optimization
        switch = opt.get("switch") or {}
        lines.append(
            f"- optimization: module={opt.get('module')} variant={opt.get('variant') or '-'} "
            f"pair_id={opt.get('pair_id') or '-'} "
            f"switch={switch.get('key')}={switch.get('value')}"
        )
    if summary.failed:
        first_error = next((req.error for req in record.requests if not req.ok), None)
        if first_error:
            lines.append(f"- 首个错误: `{first_error}`")
    lines += ["", f"- 结论 / 下一步: {log_note}", ""]
    return "\n".join(lines)


def _aggregate_case_records(bench_dir: Path, case_records: list[RunRecord], printer: Any) -> None:
    if not case_records:
        return
    try:
        aggregate = repeats.aggregate_case(case_records)
        repeats.write_aggregate(bench_dir, aggregate)
        printer(repeats.format_aggregate_summary(aggregate))
    except Exception as exc:  # pragma: no cover - 聚合失败不能影响主流程
        printer(f"[aggregate] failed for case: {exc}")


def _format_correctness(correctness_result: dict[str, Any] | None) -> str:
    if not correctness_result:
        return ""
    status = "PASS" if correctness_result.get("passed") else "FAIL"
    return (
        f"[correctness] mode={correctness_result.get('mode')} status={status} "
        f"matched={correctness_result.get('matched')}/{correctness_result.get('total')}"
    )


def _build_correctness_llm(
    server_config: dict[str, Any], corr_cfg: correctness.CorrectnessConfig
) -> Any:
    attn = server_config.get("attention_backend", server_config.get("attn", "torch"))
    cfg = offline.OfflineConfig(
        model=corr_cfg.offline_model or str(server_config.get("model", "")),
        model_source=str(server_config.get("model_source", "modelscope")),
        device=corr_cfg.offline_device or str(server_config.get("device", "cuda")),
        dtype=corr_cfg.offline_dtype or str(server_config.get("dtype", "bfloat16")),
        page_size=int(server_config.get("page_size", 1)),
        max_running_req=int(
            server_config.get("max_running_requests", server_config.get("max_running_req", 16))
        ),
        num_pages=(
            corr_cfg.offline_num_pages
            if corr_cfg.offline_num_pages is not None
            else server_config.get("num_pages")
        ),
        max_seq_len=server_config.get("max_seq_len", server_config.get("max_seq_len_override")),
        max_extend_tokens=int(
            server_config.get("max_extend_tokens", server_config.get("max_prefill_length", 8192))
            or 8192
        ),
        memory_ratio=float(server_config.get("memory_ratio", 0.9)),
        cache_type=str(server_config.get("cache_type", "naive")),
        attention_backend=str(attn),
        sched_policy=str(
            server_config.get(
                "sched_policy", server_config.get("scheduler_policy", "prefill_first")
            )
        ),
    )
    return offline.build_llm(cfg)


def _release_grouped_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _prepare_serving_correctness(
    server_config: dict[str, Any],
    corr_cfg: correctness.CorrectnessConfig,
    *,
    llm: Any = None,
) -> tuple[list[str] | None, list[dict[str, Any]] | None]:
    if not corr_cfg.enabled:
        return None, None
    if corr_cfg.mode == "golden":
        raise ValueError(
            "golden correctness requires offline mode; use serving-offline for serving"
        )
    if corr_cfg.mode == "outputs":
        return None, None
    prompts = list(PROMPTS[: corr_cfg.limit])
    owns_llm = llm is None
    if llm is None:
        llm = _build_correctness_llm(server_config, corr_cfg)
    try:
        outputs = correctness.generate_offline_outputs(llm, prompts, corr_cfg.max_tokens)
    finally:
        if owns_llm:
            del llm
            _release_grouped_gpu_memory()
    for item in outputs:
        item.pop("_prefill_logits", None)
    return prompts, outputs


def _run_offline_correctness(
    llm: Any,
    corr_cfg: correctness.CorrectnessConfig,
    *,
    model: str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if not corr_cfg.enabled:
        return None, []
    if corr_cfg.mode == "golden":
        return correctness.check_offline_golden(llm, corr_cfg, model=model)
    if corr_cfg.mode == "outputs":
        return correctness.capture_offline_outputs(llm, corr_cfg)
    if corr_cfg.mode == "serving-offline":
        raise ValueError("serving-offline correctness requires serving mode")
    return None, []


def _run_serving_correctness(
    base_url: str,
    corr_cfg: correctness.CorrectnessConfig,
    *,
    prompts: list[str] | None,
    offline_outputs: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if not corr_cfg.enabled:
        return None, []
    if corr_cfg.mode == "serving-offline":
        if offline_outputs is None:
            raise ValueError("serving-offline correctness requires offline reference outputs")
        return correctness.check_serving_vs_offline(
            base_url, offline_outputs, corr_cfg, prompts=prompts
        )
    if corr_cfg.mode == "outputs":
        return correctness.capture_serving_outputs(base_url, corr_cfg)
    if corr_cfg.mode == "golden":
        raise ValueError(
            "golden correctness requires offline mode; use serving-offline for serving"
        )
    return None, []


def _save_skipped_record(
    *,
    profile: Profile,
    params: dict[str, Any],
    engine_config: dict[str, Any],
    mode: str,
    bench_dir: Path,
    run_label: str,
    tags: list[str],
    notes: str,
    sweep_keys: list[str],
    experiment_id: str,
    model: str,
    correctness_result: dict[str, Any] | None,
    correctness_outputs: list[dict[str, Any]],
    base_url: str | None = None,
    runtime_info: dict[str, Any] | None = None,
    launch_server: bool = False,
    server_log: str | None = None,
    optimization: dict[str, Any] | None = None,
) -> RunRecord:
    store = RunStore(bench_dir)
    workload_spec = build_workload_spec_dict(params, sweep_axis=_sweep_axis(params, sweep_keys))
    engine_spec = build_engine_spec_dict(engine_config, runtime=runtime_info)
    ensure_supported_engine_features(engine_spec)
    workload_spec, engine_spec = validate_specs(workload_spec, engine_spec)
    environment = build_environment_spec(
        runtime=runtime_info, device=str(engine_config.get("device") or "")
    )
    meta = _base_meta_args(
        store=store,
        used_ids=set(),
        label=run_label,
        mode=mode,
        model=model,
        tags=tags,
        notes=notes,
        id_params={"skipped": 1},
    )
    config: dict[str, Any] = {
        "mode": mode,
        "profile": profile.name,
        "model": model,
        "device": engine_config.get("device"),
        "bench": dict(params),
        "scenario": str(params.get("scenario") or "custom"),
        "repeats": 1,
        "repeat_index": 0,
        "correctness_skipped": True,
        "base_url": base_url,
        "launch_server": launch_server,
        "server_log": server_log,
    }
    if mode == "serving":
        config["server"] = dict(engine_config)
    else:
        config["offline"] = dict(engine_config)
    record = RunRecord(
        meta=meta,
        config=config,
        summary=MetricSummary(),
        experiment_id=experiment_id,
        case_id=_case_id(params, sweep_keys),
        workload=workload_spec,
        engine=engine_spec,
        environment=environment,
        correctness=correctness_result,
        correctness_outputs=list(correctness_outputs or []),
        optimization=optimization,
    )
    store.save(record)
    return record


def _write_manifest(
    bench_dir: Path,
    *,
    experiment_id: str,
    profile: Profile,
    mode: str,
    label: str,
    tags: list[str],
    notes: str,
    repeats_count: int,
    model: str,
    records: list[RunRecord],
    baseline_selector: str | None,
    baseline_experiment_id: str | None = None,
    optimization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    created_at = (
        min((record.meta.created_at for record in records), default=format_utc(utc_now()))
        if records
        else format_utc(utc_now())
    )
    manifest: dict[str, Any] = {
        "experiment_id": experiment_id,
        "created_at": created_at,
        "profile": profile.name,
        "description": profile.description,
        "mode": mode,
        "label": label,
        "tags": list(tags),
        "git_commit": records[0].meta.git_commit if records else git_commit(),
        "model": model,
        "repeats": repeats_count,
        "engine_config": dict(profile.engine),
        "workload": dict(profile.workload),
        "case_ids": sorted({record.case_id for record in records if record.case_id}),
        "run_ids": [record.meta.run_id for record in records],
        "baseline_experiment_id": baseline_experiment_id,
        "baseline_selector": baseline_selector,
        "notes": notes,
        "optimization": optimization,
    }
    experiments.write_experiment_manifest(bench_dir, manifest)
    return manifest


def _format_experiment_log_entry(
    result: dict[str, Any],
    *,
    profile_name: str,
    log_stage: int,
    log_note: str,
) -> str:
    lines = [
        f"### {datetime.date.today().isoformat()} — Experiment Compare {profile_name} （阶段 {log_stage}）",
        "",
        f"- commit: `{git_commit()}`",
        f"- baseline_experiment_id: `{result.get('baseline_experiment_id')}`",
        f"- candidate_experiment_id: `{result.get('candidate_experiment_id')}`",
        f"- matched_cases: {len(result.get('matched_cases') or [])}",
        f"- status: {'PASS' if result.get('passed') else 'FAIL'}",
    ]
    for case in result.get("matched_cases") or []:
        status = "PASS" if case.get("passed") else "FAIL"
        lines.append(
            f"  - {case.get('case_id')}: {status} "
            f"repeats=({case.get('baseline_repeat_count')} vs {case.get('candidate_repeat_count')})"
        )
    if result.get("missing_in_baseline"):
        lines.append(f"- missing_in_baseline: {result['missing_in_baseline']}")
    if result.get("missing_in_candidate"):
        lines.append(f"- missing_in_candidate: {result['missing_in_candidate']}")
    lines += ["", f"- 结论 / 下一步: {log_note}", ""]
    return "\n".join(lines)


def run_profile(
    profile: Profile,
    *,
    bench_dir: Path,
    base_url: str | None = None,
    run_label: str | None = None,
    extra_tags: list[str] | None = None,
    repeats: int | None = None,
    baseline: str | None = None,
    baseline_experiment: str | None = None,
    latency_threshold: float = 0.10,
    throughput_threshold: float = 0.10,
    append_log: bool = False,
    log_path: Path = Path("experiments/log.md"),
    log_stage: int = 6,
    log_note: str = "待填",
    tokenizer: Any = None,
    llm: Any = None,
    printer: Any = print,
    experiment_id: str | None = None,
    profile_trace_dir: str | None = None,
) -> tuple[list[RunRecord], list[compare.CompareResult], int]:
    if baseline is not None and baseline_experiment is not None:
        raise ValueError("--baseline and --baseline-experiment are mutually exclusive")
    bench_dir = Path(bench_dir)
    store = RunStore(bench_dir)
    profile.validate()
    repeats = profile.repeats if repeats is None else repeats
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    corr_cfg = correctness.CorrectnessConfig.from_mapping(profile.correctness)
    optimization = normalize_optimization(profile.optimization) if profile.optimization else None
    label = run_label or profile.name
    tags = list(dict.fromkeys([*profile.tags, *(extra_tags or []), f"profile:{profile.name}"]))
    notes = "" if log_note == "待填" else log_note
    cases = profile.cases()
    sweep_keys = [key for key, value in profile.workload.items() if isinstance(value, list)]
    experiment_id = experiment_id or f"exp-{utc_now().strftime('%Y%m%dT%H%M%SZ')}-{_slug(label)}"

    if profile.mode == "one_batch":
        from tools.benchkit import one_batch

        engine_cfg = dict(profile.engine)
        workload_cfg = dict(profile.workload)
        batch_sizes = workload_cfg.get("batch_sizes", [1, 4, 16, 32])
        if isinstance(batch_sizes, int):
            batch_sizes = [batch_sizes]
        if profile_trace_dir:
            workload_cfg.setdefault("profile_trace_dir", profile_trace_dir)
        cfg = one_batch.OneBatchConfig(
            model=str(engine_cfg.get("model", "Qwen/Qwen3-0.6B")),
            model_source=str(engine_cfg.get("model_source", "modelscope")),
            device=str(engine_cfg.get("device", "cuda")),
            dtype=str(engine_cfg.get("dtype", "bfloat16")),
            page_size=int(engine_cfg.get("page_size", 16)),
            max_running_req=int(
                engine_cfg.get("max_running_req", engine_cfg.get("max_running_requests", 64))
            ),
            cache_type=str(engine_cfg.get("cache_type", "naive")),
            attention_backend=str(
                engine_cfg.get("attention_backend", engine_cfg.get("attn", "torch"))
            ),
            sched_policy=str(
                engine_cfg.get("sched_policy", engine_cfg.get("scheduler_policy", "prefill_first"))
            ),
            memory_ratio=float(engine_cfg.get("memory_ratio", 0.9)),
            num_pages=engine_cfg.get("num_pages"),
            max_seq_len=engine_cfg.get("max_seq_len", engine_cfg.get("max_seq_len_override")),
            max_extend_tokens=int(engine_cfg.get("max_extend_tokens", 8192)),
            cuda_graph_max_bs=int(engine_cfg.get("cuda_graph_max_bs", 0) or 0),
            cuda_graph_bs=_normalize_graph_bs_value(engine_cfg.get("cuda_graph_bs")),
            disable_overlap_scheduling=engine_cfg.get("disable_overlap_scheduling"),
            batch_sizes=[int(size) for size in batch_sizes],
            input_len=int(workload_cfg.get("input_len", 1024)),
            output_len=int(workload_cfg.get("output_len", 32)),
            warmup=int(workload_cfg.get("warmup", 1)),
            repeats=int(repeats),
            seed=int(workload_cfg.get("seed", 0)),
            profile_trace_dir=workload_cfg.get("profile_trace_dir"),
            profile_step=str(workload_cfg.get("profile_step", "prefill")),
        )
        one_batch_records = one_batch.run_one_batch(
            cfg,
            llm=llm,
            bench_dir=bench_dir,
            printer=printer,
            append_log=append_log,
            log_path=log_path,
            log_stage=log_stage,
            log_note=log_note,
            experiment_id=experiment_id,
            optimization=optimization,
        )
        ok = bool(one_batch_records) and all(
            bool(record.summary.one_batch.get("verified")) for record in one_batch_records
        )
        return one_batch_records, [], 0 if ok else 1

    records: list[RunRecord] = []
    comparisons: list[compare.CompareResult] = []
    current_ids: set[str] = set()
    failed_compare = False
    correctness_result: dict[str, Any] | None = None
    correctness_failed = False
    profile_failed = False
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
        engine_config = dict(profile.engine)
        if offline_llm is None:
            base_engine_check = build_engine_spec_dict(engine_config)
            ensure_supported_engine_features(base_engine_check)
            offline_cfg = build_offline_config(engine_config, cases[0])
            if corr_cfg.mode == "golden":
                offline_cfg.record_prefill_logits = True
            offline_llm = offline.build_llm(offline_cfg)
        model_name = str(engine_config.get("model", ""))
        correctness_result, correctness_outputs = _run_offline_correctness(
            offline_llm, corr_cfg, model=model_name
        )
        if corr_cfg.enabled:
            printer(_format_correctness(correctness_result))
        correctness_failed = bool(
            corr_cfg.enabled
            and correctness_result is not None
            and not correctness_result.get("passed")
        )
        skip_bench = correctness_failed and not corr_cfg.force_bench
        if skip_bench:
            printer("[correctness] FAILED, skipping bench (use --force-bench to run anyway)")
        for params in cases:
            case_id = _case_id(params, sweep_keys)
            case_records: list[RunRecord] = []
            if skip_bench:
                record = _save_skipped_record(
                    profile=profile,
                    params=params,
                    engine_config=engine_config,
                    mode="offline",
                    bench_dir=bench_dir,
                    run_label=label,
                    tags=tags,
                    notes=notes,
                    sweep_keys=sweep_keys,
                    experiment_id=experiment_id,
                    model=model_name,
                    correctness_result=correctness_result,
                    correctness_outputs=correctness_outputs,
                    optimization=optimization,
                )
                case_records.append(record)
                records.append(record)
                printer(f"[offline] {format_run_summary(record)}")
            else:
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
                        experiment_id=experiment_id,
                        case_id=case_id,
                        correctness=correctness_result,
                        correctness_outputs=correctness_outputs,
                        optimization=optimization,
                    )
                    case_records.append(record)
                    records.append(record)
                    printer(f"[offline] {format_run_summary(record)}")
                    maybe_compare(record)
            _aggregate_case_records(bench_dir, case_records, printer)
    else:
        server_config = dict(profile.engine)
        controller: ServerController | None = None
        server_log: str | None = None
        resolved_base_url = base_url
        cli_config = _server_cli_config(server_config)
        preflight_engine = build_engine_spec_dict(server_config)
        ensure_supported_engine_features(preflight_engine)
        corr_prompts, corr_offline_outputs = _prepare_serving_correctness(
            server_config, corr_cfg, llm=llm
        )
        if resolved_base_url is None:
            resolved_base_url = base_url_from_config(server_config)
            stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
            log_file = bench_dir / "logs" / f"server-{stamp}-{profile.name}.log"
            server_log = str(log_file)
            controller = ServerController(
                build_server_command(cli_config),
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
        runtime_info = _fetch_engine_info(
            resolved_base_url, attempts=5 if controller is not None else 1
        )
        try:
            if tokenizer is None and any(bool(p.get("exact_input", False)) for p in cases):
                from minisgl.utils import load_tokenizer

                tokenizer = load_tokenizer(
                    str(server_config.get("model", "")),
                    str(server_config.get("model_source", "modelscope")),
                )
            correctness_result, serving_outputs = _run_serving_correctness(
                resolved_base_url,
                corr_cfg,
                prompts=corr_prompts,
                offline_outputs=corr_offline_outputs,
            )
            if corr_cfg.enabled:
                printer(_format_correctness(correctness_result))
            correctness_failed = bool(
                corr_cfg.enabled
                and correctness_result is not None
                and not correctness_result.get("passed")
            )
            skip_bench = correctness_failed and not corr_cfg.force_bench
            if skip_bench:
                printer("[correctness] FAILED, skipping bench (use --force-bench to run anyway)")
            model_name = str(server_config.get("model", ""))
            for case_index, params in enumerate(cases):
                case_id = _case_id(params, sweep_keys)
                case_records = []
                profile_enabled = bool(profile_trace_dir and case_index == 0 and not skip_bench)
                if profile_enabled:
                    try:
                        _post_json(
                            resolved_base_url.rstrip("/") + "/start_profile",
                            {"trace_dir": profile_trace_dir},
                        )
                    except Exception as exc:
                        profile_failed = True
                        profile_enabled = False
                        printer(f"[profile] failed to start profiler: {exc}")
                if skip_bench:
                    record = _save_skipped_record(
                        profile=profile,
                        params=params,
                        engine_config=server_config,
                        mode="serving",
                        bench_dir=bench_dir,
                        run_label=label,
                        tags=tags,
                        notes=notes,
                        sweep_keys=sweep_keys,
                        experiment_id=experiment_id,
                        model=model_name,
                        correctness_result=correctness_result,
                        correctness_outputs=serving_outputs,
                        optimization=optimization,
                        base_url=resolved_base_url,
                        runtime_info=runtime_info,
                        launch_server=controller is not None,
                        server_log=server_log,
                    )
                    case_records.append(record)
                    records.append(record)
                    printer(f"[serving] {format_run_summary(record)}")
                else:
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
                            runtime_info=runtime_info,
                            experiment_id=experiment_id,
                            case_id=case_id,
                            correctness=correctness_result,
                            correctness_outputs=serving_outputs,
                            optimization=optimization,
                        )
                        case_records.append(record)
                        records.append(record)
                        printer(f"[serving] {format_run_summary(record)}")
                        maybe_compare(record)
                if profile_enabled:
                    trace_path: str | None = None
                    try:
                        response = _post_json(resolved_base_url.rstrip("/") + "/stop_profile", {})
                        trace_path = response.get("trace_path")
                        if not trace_path:
                            trace_path = _wait_profile_trace(resolved_base_url)
                    except Exception as exc:
                        profile_failed = True
                        printer(f"[profile] failed to stop profiler: {exc}")
                    if trace_path:
                        printer(f"[profile] trace: {trace_path}")
                        for record in case_records:
                            record.config["profile_trace"] = trace_path
                            store.save(record)
                    else:
                        profile_failed = True
                        printer("[profile] trace path not reported by server")
                _aggregate_case_records(bench_dir, case_records, printer)
        finally:
            if controller is not None:
                controller.stop()

    if records:
        model_name = records[0].meta.model
        manifest = _write_manifest(
            bench_dir,
            experiment_id=experiment_id,
            profile=profile,
            mode=profile.mode,
            label=label,
            tags=tags,
            notes=notes,
            repeats_count=repeats,
            model=model_name,
            records=records,
            baseline_selector=baseline_experiment,
            optimization=optimization,
        )
    else:
        manifest = None

    if baseline_experiment is not None:
        baseline_id = (
            experiments.resolve_experiment_id(
                store, baseline_experiment, exclude_experiment_id=experiment_id
            )
            if records
            else None
        )
        if baseline_id is None:
            failed_compare = True
            printer(f"baseline experiment not found (selector={baseline_experiment})")
        else:
            if manifest is not None:
                manifest["baseline_experiment_id"] = baseline_id
                experiments.write_experiment_manifest(bench_dir, manifest)
            try:
                experiment_result = experiments.compare_experiments(
                    store, baseline_id, experiment_id, thresholds
                )
            except Exception as exc:
                failed_compare = True
                printer(f"experiment compare failed: {exc}")
            else:
                printer(experiments.format_experiment_compare(experiment_result))
                if append_log:
                    insert_log_entry(
                        Path(log_path),
                        log_stage,
                        _format_experiment_log_entry(
                            experiment_result,
                            profile_name=profile.name,
                            log_stage=log_stage,
                            log_note=log_note,
                        ),
                    )
                if not experiment_result.get("passed"):
                    failed_compare = True

    exit_code = 0
    if not records:
        exit_code = 1
    if any(record.summary.failed > 0 for record in records):
        exit_code = 1
    if failed_compare or any(not result.passed for result in comparisons):
        exit_code = 1
    if correctness_failed:
        exit_code = 1
    if profile_failed:
        exit_code = 1
    return records, comparisons, exit_code


def _parse_int_or_list(text: str) -> int | list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError(f"empty int list: {text!r}")
    return values[0] if len(values) == 1 else values


def _parse_graph_max_bs_arg(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --cuda-graph-max-bs: {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("--cuda-graph-max-bs must be >= 0")
    return value


def _parse_graph_bs_arg(text: str) -> list[int]:
    try:
        values = sorted({int(part.strip()) for part in text.split(",") if part.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid --cuda-graph-bs: {text!r}") from exc
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("--cuda-graph-bs must be a positive int list")
    return values


def _normalize_graph_bs_value(value: Any) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return _parse_graph_bs_arg(value)
    return _parse_graph_bs_arg(",".join(str(item) for item in value))


def _apply_cli_overrides(profile: Profile, args: argparse.Namespace, mode: str) -> None:
    if mode != profile.mode:
        profile.mode = mode
        if mode == "offline":
            if "max_running_requests" in profile.engine and "max_running_req" not in profile.engine:
                profile.engine["max_running_req"] = profile.engine.pop("max_running_requests")
            for key in _SERVING_ONLY_KEYS:
                profile.engine.pop(key, None)
        else:
            if "max_running_req" in profile.engine and "max_running_requests" not in profile.engine:
                profile.engine["max_running_requests"] = profile.engine.pop("max_running_req")
            profile.engine.setdefault("port", 1919)
            profile.engine.setdefault("stats_interval", 0.2)

    workload_overrides: dict[str, Any] = {}
    if args.num_requests is not None:
        workload_overrides["num_requests"] = args.num_requests
    if args.concurrency is not None:
        workload_overrides["concurrency"] = _parse_int_or_list(args.concurrency)
    if args.input_len is not None:
        workload_overrides["input_len"] = _parse_int_or_list(args.input_len)
    if args.output_len is not None:
        workload_overrides["output_len"] = _parse_int_or_list(args.output_len)
    if args.warmup is not None:
        workload_overrides["warmup"] = args.warmup
    if args.seed is not None:
        workload_overrides["seed"] = args.seed
    if args.shared_prefix is not None:
        workload_overrides["shared_prefix_len"] = args.shared_prefix
        profile.workload.pop("shared_prefix", None)
    if args.slo is not None:
        workload_overrides["slo"] = _normalize_slo(args.slo)
    if args.sample_interval is not None:
        workload_overrides["sample_interval"] = args.sample_interval
    if args.exact_input is not None:
        workload_overrides["exact_input"] = args.exact_input
    if args.timeout is not None:
        workload_overrides["timeout_s"] = args.timeout
    if args.scenario is not None:
        workload_overrides["scenario"] = args.scenario
    if args.cache_state is not None:
        workload_overrides["cache_state"] = args.cache_state
    if args.arrival_pattern is not None:
        workload_overrides["arrival_pattern"] = args.arrival_pattern
    if args.requests_per_concurrency is not None:
        workload_overrides["requests_per_concurrency"] = args.requests_per_concurrency
    profile.workload.update(workload_overrides)

    target = profile.engine
    if args.model is not None:
        target["model"] = args.model
    if args.model_source is not None:
        target["model_source"] = args.model_source
    if args.device is not None and getattr(args, "cuda_device", None) is not None:
        raise ValueError("--device and --cuda-device are mutually exclusive")
    if getattr(args, "cuda_device", None) is not None:
        target["device"] = args.cuda_device
    elif args.device is not None:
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
    if args.sched_policy is not None:
        target["sched_policy"] = args.sched_policy
    if getattr(args, "cuda_graph_max_bs", None) is not None:
        target["cuda_graph_max_bs"] = args.cuda_graph_max_bs
        target.pop("cuda_graph", None)
    if getattr(args, "cuda_graph_bs", None) is not None:
        target["cuda_graph_bs"] = args.cuda_graph_bs
        target.pop("cuda_graph", None)
    if getattr(args, "disable_overlap_scheduling", False):
        target["disable_overlap_scheduling"] = True
    if args.max_seq_len is not None:
        target["max_seq_len"] = args.max_seq_len
    if args.memory_ratio is not None:
        target["memory_ratio"] = args.memory_ratio
    if args.model_quantization is not None:
        target["model_quantization"] = {"method": args.model_quantization}
    if args.kv_quantization is not None:
        target["kv_cache_quantization"] = {"method": args.kv_quantization}
    if args.parallelism is not None:
        target["parallelism"] = {"type": args.parallelism}
    if mode == "serving":
        if args.host is not None:
            target["host"] = args.host
        if args.port is not None:
            target["port"] = args.port

    corr = dict(profile.correctness or {})
    if getattr(args, "correctness_check", None) is not None:
        corr["mode"] = args.correctness_check
    for attr, key in (
        ("correctness_limit", "limit"),
        ("correctness_max_tokens", "max_tokens"),
        ("correctness_concurrency", "concurrency"),
        ("correctness_timeout", "timeout_s"),
        ("correctness_logits_tol", "logits_tolerance"),
        ("correctness_golden_path", "golden_path"),
        ("correctness_offline_model", "offline_model"),
        ("correctness_offline_num_pages", "offline_num_pages"),
        ("correctness_offline_device", "offline_device"),
        ("correctness_offline_dtype", "offline_dtype"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            corr[key] = value
    if getattr(args, "force_bench", False):
        corr["force_bench"] = True
    if corr:
        profile.correctness = corr

    opt_updates: dict[str, Any] = {}
    if getattr(args, "optimization_module", None) is not None:
        opt_updates["module"] = args.optimization_module
    if getattr(args, "optimization_variant", None) is not None:
        opt_updates["variant"] = args.optimization_variant
    if getattr(args, "optimization_pair_id", None) is not None:
        opt_updates["pair_id"] = args.optimization_pair_id
    if getattr(args, "optimization_switch", None) is not None:
        opt_updates["switch"] = parse_optimization_switch(args.optimization_switch)
    if opt_updates:
        merged_opt = dict(profile.optimization or {})
        if "switch" in opt_updates:
            base_switch = merged_opt.get("switch")
            merged_switch = dict(base_switch) if isinstance(base_switch, dict) else {}
            merged_switch.update(opt_updates.pop("switch"))
            merged_opt["switch"] = merged_switch
        merged_opt.update(opt_updates)
        profile.optimization = normalize_optimization(merged_opt) or {}
    elif profile.optimization:
        profile.optimization = normalize_optimization(profile.optimization) or {}


def _parse_cuda_device(value: str) -> str:
    text = str(value).strip()
    if text.isdigit():
        return f"cuda:{text}"
    if text == "cuda" or (text.startswith("cuda:") and text.split(":", 1)[1].strip().isdigit()):
        return text
    if text == "cpu":
        return text
    raise argparse.ArgumentTypeError(
        f"invalid --cuda-device {value!r}; use a card index like 1 or cuda:1"
    )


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
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument(
        "--optimization-module", default=None, help="优化模块标识，如 overlap_scheduling"
    )
    parser.add_argument("--optimization-variant", default=None, help="on/off 等变体")
    parser.add_argument(
        "--optimization-pair-id",
        "--ablation-id",
        dest="optimization_pair_id",
        default=None,
        help="成对 on/off 实验的配对组标识",
    )
    parser.add_argument(
        "--optimization-switch",
        default=None,
        help="目标开关 KEY=VALUE（如 disable_overlap_scheduling=false）",
    )
    parser.add_argument("--baseline", default=None, help="baseline run_id 或 latest")
    parser.add_argument(
        "--baseline-experiment",
        default=None,
        help="baseline experiment_id 或 latest[:profile]（按 case 匹配整个实验）",
    )
    parser.add_argument("--latency-threshold", type=float, default=0.10)
    parser.add_argument("--throughput-threshold", type=float, default=0.10)
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-source", choices=("modelscope", "huggingface"), default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--cuda-device",
        "--gpu",
        dest="cuda_device",
        type=_parse_cuda_device,
        default=None,
        help="指定使用的 CUDA 卡（卡号如 1 或 cuda:1），等价于 --device cuda:1",
    )
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default=None)
    parser.add_argument("--page-size", type=int, default=None)
    parser.add_argument("--cache-type", choices=("naive", "radix"), default=None)
    parser.add_argument("--max-running-requests", type=int, default=None)
    parser.add_argument("--attention-backend", "--attn", dest="attention_backend", default=None)
    parser.add_argument("--max-extend-tokens", type=int, default=None)
    parser.add_argument("--num-pages", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--memory-ratio", type=float, default=None)
    parser.add_argument(
        "--sched-policy",
        "--scheduler-policy",
        dest="sched_policy",
        choices=SCHEDULER_POLICIES[:-1],
        default=None,
    )
    parser.add_argument("--cuda-graph-max-bs", type=_parse_graph_max_bs_arg, default=None)
    parser.add_argument(
        "--cuda-graph-bs",
        type=_parse_graph_bs_arg,
        default=None,
        help="逗号分隔的捕获 batch size 列表",
    )
    parser.add_argument(
        "--disable-overlap-scheduling",
        action="store_true",
        help="关闭重叠调度（默认开启；与服务端起参数一致）",
    )
    parser.add_argument("--model-quantization", choices=MODEL_QUANT_METHODS, default=None)
    parser.add_argument("--kv-quantization", choices=KV_QUANT_METHODS, default=None)
    parser.add_argument("--parallelism", choices=PARALLELISM_TYPES, default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--num-requests", type=int, default=None)
    parser.add_argument("--concurrency", default=None, help="整数或逗号分隔的矩阵")
    parser.add_argument("--input-len", default=None, help="整数或逗号分隔的矩阵")
    parser.add_argument("--output-len", default=None, help="整数或逗号分隔的矩阵")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--shared-prefix", type=int, default=None)
    parser.add_argument("--scenario", choices=WORKLOAD_SCENARIOS, default=None)
    parser.add_argument("--cache-state", choices=CACHE_STATES, default=None)
    parser.add_argument("--arrival-pattern", choices=ARRIVAL_PATTERNS, default=None)
    parser.add_argument("--requests-per-concurrency", type=int, default=None)
    parser.add_argument("--exact-input", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--slo", default=None)
    parser.add_argument("--sample-interval", type=float, default=None)
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument(
        "--correctness-check",
        choices=correctness.CORRECTNESS_MODES,
        default=None,
        help="正确性门禁：golden / serving-offline / outputs / none",
    )
    parser.add_argument("--correctness-limit", type=int, default=None)
    parser.add_argument("--correctness-max-tokens", type=int, default=None)
    parser.add_argument("--correctness-concurrency", type=int, default=None)
    parser.add_argument("--correctness-timeout", type=float, default=None)
    parser.add_argument("--correctness-logits-tol", type=float, default=None)
    parser.add_argument("--correctness-golden-path", default=None)
    parser.add_argument("--correctness-offline-model", default=None)
    parser.add_argument("--correctness-offline-num-pages", type=int, default=None)
    parser.add_argument("--correctness-offline-device", default=None)
    parser.add_argument("--correctness-offline-dtype", default=None)
    parser.add_argument("--force-bench", action="store_true")
    parser.add_argument(
        "--profile-trace-dir",
        default=None,
        help="服务化压测时对首个 case 启停 scheduler profiler 并导出 trace",
    )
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
            baseline_experiment=args.baseline_experiment,
            latency_threshold=args.latency_threshold,
            throughput_threshold=args.throughput_threshold,
            append_log=args.append_log,
            log_path=args.log_path,
            log_stage=args.log_stage,
            log_note=args.log_note,
            experiment_id=args.experiment_id,
            profile_trace_dir=args.profile_trace_dir,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
