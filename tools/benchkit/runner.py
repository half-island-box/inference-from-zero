"""统一压测入口（schema v2）：profile 展开、服务启停、执行、落库与基线对比。"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from tools.benchkit import aggregate, compare, datasets, offline
from tools.benchkit.profiles import Profile, available_profiles, load_profile
from tools.benchkit.sampler import StatsSampler, peak_memory_gb
from tools.benchkit.schema import RunMeta, RunRecord, format_utc, make_run_id, utc_now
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
    validate_specs,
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


def _case_id(params: dict[str, Any], sweep_keys: list[str], repeat_index: int, repeats: int) -> str:
    if sweep_keys:
        parts = [f"{key}_{_slug(str(params.get(key)))}" for key in sweep_keys]
        case = "-".join(parts)
    else:
        case = (
            f"c{params.get('concurrency')}-in{params.get('input_len')}"
            f"-out{params.get('output_len')}-n{params.get('num_requests')}"
        )
    if repeats > 1:
        case += f"-r{repeat_index}"
    return case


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


def _server_cli_config(engine_config: dict[str, Any]) -> dict[str, Any]:
    allowed = set(SERVER_ARG_FLAGS) | _ENGINE_SPEC_ONLY_KEYS
    unknown = set(engine_config) - allowed
    if unknown:
        raise ValueError(f"unknown engine config keys for serving: {sorted(unknown)}")
    return {key: value for key, value in engine_config.items() if key in SERVER_ARG_FLAGS}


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
        case_id=case_id or _case_id(params, sweep_keys or [], repeat_index, repeats),
        workload=workload_spec,
        engine=engine_spec,
        environment=environment,
    )
    store.save(record)
    return record


def build_offline_config(
    engine_config: dict[str, Any],
    params: dict[str, Any],
) -> offline.OfflineConfig:
    merged = dict(engine_config)
    for spec_key in _ENGINE_SPEC_ONLY_KEYS:
        merged.pop(spec_key, None)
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
            "pd_separation": {"enabled": False},
        },
        "parallelism": {
            "type": "single",
            "tp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "world_size": 1,
        },
        "cuda_graph": {
            "enabled": False,
            "captured_batch_sizes": [],
            "max_capture_batch_size": None,
        },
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
        case_id=case_id or _case_id(params, sweep_keys or [], repeat_index, repeats),
        workload=workload_spec,
        engine=engine_spec,
        environment=environment,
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
    if summary.failed:
        first_error = next((req.error for req in record.requests if not req.ok), None)
        if first_error:
            lines.append(f"- 首个错误: `{first_error}`")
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
    sweep_keys = [key for key, value in profile.workload.items() if isinstance(value, list)]
    experiment_id = experiment_id or f"exp-{utc_now().strftime('%Y%m%dT%H%M%SZ')}-{_slug(label)}"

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
        engine_config = dict(profile.engine)
        if offline_llm is None:
            base_engine_check = build_engine_spec_dict(engine_config)
            ensure_supported_engine_features(base_engine_check)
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
                    experiment_id=experiment_id,
                    case_id=_case_id(params, sweep_keys, repeat_index, repeats),
                )
                records.append(record)
                printer(f"[offline] {format_run_summary(record)}")
                maybe_compare(record)
    else:
        server_config = dict(profile.engine)
        controller: ServerController | None = None
        server_log: str | None = None
        resolved_base_url = base_url
        cli_config = _server_cli_config(server_config)
        preflight_engine = build_engine_spec_dict(server_config)
        ensure_supported_engine_features(preflight_engine)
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
                        runtime_info=runtime_info,
                        experiment_id=experiment_id,
                        case_id=_case_id(params, sweep_keys, repeat_index, repeats),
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
    if args.sched_policy is not None:
        target["sched_policy"] = args.sched_policy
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
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--memory-ratio", type=float, default=None)
    parser.add_argument(
        "--sched-policy",
        "--scheduler-policy",
        dest="sched_policy",
        choices=SCHEDULER_POLICIES[:-1],
        default=None,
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
            experiment_id=args.experiment_id,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
