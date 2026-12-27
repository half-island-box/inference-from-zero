"""Legacy JSON 产物只读适配器：统一转换为控制台可渲染的 RunRecord 形态。"""

from __future__ import annotations

import dataclasses
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from tools.benchkit import aggregate
from tools.benchkit.compare import CompareResult, RegressionThresholds, compare_runs
from tools.benchkit.schema import (
    MetricSummary,
    RequestRecord,
    RunMeta,
    RunRecord,
    format_utc,
)
from tools.benchkit.spec import EngineSpec

_OK_STOP_REASONS = {"length", "eos", "stop", "max_tokens"}

_TIMING_LEVELS = {"none": 0, "partial": 1, "decode_only": 1, "full": 2}


def resolve_store_dir(root: str | Path) -> Path:
    """解析 bench store 目录：rooot 本身或 root/bench。"""
    path = Path(root)
    if (path / "runs.sqlite3").exists():
        return path
    nested = path / "bench"
    if (nested / "runs.sqlite3").exists():
        return nested
    return path


def _rel_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return cleaned or "artifact"


def _path_slug(rel_parent: str) -> str:
    parts = [part for part in Path(rel_parent).parts if part not in ("", ".")]
    if not parts:
        return "root"
    return "__".join(_slug(part) for part in parts)


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _num_list(value: Any) -> list[float]:
    if not isinstance(value, list):
        return []
    result: list[float] = []
    for item in value:
        number = _num(item)
        if number is not None:
            result.append(number)
    return result


def _created_at(data: Mapping[str, Any], path: Path) -> str:
    value = data.get("created_at")
    if isinstance(value, str) and value:
        return value
    mtime = path.stat().st_mtime
    return format_utc(datetime.fromtimestamp(mtime, tz=timezone.utc))


def _is_ok(stop_reason: Any, output_ids: list[int] | None = None, output_tokens: int = 0) -> bool:
    if stop_reason in {"error", "aborted", "oom"}:
        return False
    if stop_reason is None:
        return bool(output_ids) or output_tokens > 0
    return True


def _case_entry(case: Mapping[str, Any], index: int) -> dict[str, Any]:
    input_ids = [int(token) for token in (case.get("input_ids") or [])]
    output_ids = [int(token) for token in (case.get("output_ids") or [])]
    return {
        "id": str(case.get("id") or f"p{index:02d}"),
        "prompt": case.get("prompt"),
        "input_tokens": len(input_ids),
        "output_tokens": len(output_ids),
        "stop_reason": case.get("stop_reason"),
        "input_ids": input_ids,
        "output_ids": output_ids,
    }


def _infer_timing_mode(cases: list[dict[str, Any]]) -> str:
    keys: set[str] = set()
    for case in cases:
        timing = case.get("timing")
        if isinstance(timing, dict):
            keys.update(timing.keys())
    if not keys:
        return "none"
    if "ttft_ms" in keys or "prefill_ms" in keys:
        return "full"
    if "decode_ms" in keys:
        return "decode_only"
    return "partial"


def _extract_timing(case: Mapping[str, Any], timing_mode: str) -> tuple[float | None, list[float]]:
    timing = case.get("timing")
    if not isinstance(timing, dict):
        return None, []
    if timing_mode == "full":
        ttft = _num(timing.get("ttft_ms"))
        if ttft is None:
            ttft = _num(timing.get("prefill_ms"))
        itl = _num_list(timing.get("itl_ms"))
        if not itl:
            itl = _num_list(timing.get("decode_ms"))
        return ttft, itl
    if timing_mode == "decode_only":
        return None, _num_list(timing.get("decode_ms"))
    return None, []


def _logits_meta(
    data: Mapping[str, Any], path: Path, root: Path
) -> tuple[dict[str, Any] | None, int | None]:
    logits_file = data.get("logits_file")
    if not isinstance(logits_file, str) or not logits_file:
        return None, None
    logits_path = (path.parent / logits_file).resolve()
    rel = _rel_path(logits_path, root)
    info: dict[str, Any] = {"file": logits_file, "path": rel, "exists": logits_path.exists()}
    if logits_path.exists():
        size = logits_path.stat().st_size
        info["size_bytes"] = size
        return info, size
    return info, None


def _legacy_engine_spec(
    meta_raw: Mapping[str, Any], *, label: str, kind: str, model: str
) -> dict[str, Any]:
    page_size = meta_raw.get("page_size")
    num_pages = meta_raw.get("num_pages")
    token_capacity = (
        int(num_pages) * int(page_size)
        if isinstance(num_pages, int) and isinstance(page_size, int)
        else None
    )
    cache_type = meta_raw.get("cache_type")
    if isinstance(cache_type, str) and cache_type in ("naive", "radix"):
        prefix_type = cache_type
    elif "radix" in label:
        prefix_type = "radix"
    elif kind == "paged":
        prefix_type = "naive"
    else:
        prefix_type = "unknown"
    if prefix_type == "radix":
        management = "radix"
    elif prefix_type == "naive":
        management = "paged"
    else:
        management = "unknown"
    backend = meta_raw.get("attn_backend")
    if not isinstance(backend, str) or not backend:
        backend = "unknown"
    if "," in backend:
        pre, dec = [part.strip() for part in backend.split(",", 1)]
        backend_name = "hybrid" if pre != dec else pre
    else:
        pre = dec = backend
        backend_name = backend
    policy = meta_raw.get("sched_policy")
    if not isinstance(policy, str) or not policy:
        policy = "unknown"
    max_running = meta_raw.get("max_running_req", meta_raw.get("max_running_requests"))
    max_extend = meta_raw.get("max_extend_tokens")
    sched_mode = "continuous_batching" if kind in ("continuous", "naive", "paged") else "unknown"
    engine = EngineSpec.from_dict(
        {
            "model": {
                "id": model,
                "dtype": str(meta_raw.get("dtype") or "unknown"),
                "quantization": {"method": "none", "bits": None, "group_size": None},
            },
            "attention": {
                "backend": (
                    backend_name if backend_name in ("torch", "fi", "fa", "hybrid") else "unknown"
                ),
                "prefill_backend": pre if pre in ("torch", "fi", "fa") else "unknown",
                "decode_backend": dec if dec in ("torch", "fi", "fa") else "unknown",
                "page_size": int(page_size) if isinstance(page_size, int) else None,
                "extra": {},
            },
            "kv_cache": {
                "management": management,
                "prefix_cache_type": prefix_type,
                "page_size": int(page_size) if isinstance(page_size, int) else None,
                "num_pages": int(num_pages) if isinstance(num_pages, int) else None,
                "token_capacity": token_capacity,
                "memory_ratio": None,
                "gpu_memory_utilization": None,
                "quantization": {"method": "none", "bits": None},
            },
            "scheduler": {
                "mode": sched_mode,
                "policy": policy,
                "chunked_prefill": bool(max_extend) if isinstance(max_extend, int) else False,
                "max_extend_tokens": int(max_extend) if isinstance(max_extend, int) else None,
                "max_running_req": int(max_running) if isinstance(max_running, int) else None,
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
    )
    engine.validate()
    return engine.to_dict()


def _legacy_workload_spec(
    *,
    num_requests: int,
    input_len: int | None = None,
    output_len: int | None = None,
    shared_prefix_len: int = 0,
) -> dict[str, Any]:
    return {
        "scenario": "custom",
        "num_requests": int(num_requests),
        "concurrency": None,
        "input_len": int(input_len) if input_len is not None else None,
        "output_len": int(output_len) if output_len is not None else None,
        "shared_prefix_len": int(shared_prefix_len),
        "cache_state": "none",
        "arrival_pattern": "closed_loop",
        "seed": 0,
        "warmup": 0,
        "sweep_axis": None,
        "requests_per_concurrency": None,
        "extra": {},
    }


def _legacy_environment(meta_raw: Mapping[str, Any]) -> dict[str, Any]:
    cuda_device = meta_raw.get("cuda_device")
    return {
        "gpu_model": str(cuda_device) if cuda_device else "unknown",
        "gpu_count": 1 if cuda_device else None,
        "gpu_total_memory_gb": None,
        "driver_version": "unknown",
        "torch_version": str(meta_raw.get("torch_version") or "unknown"),
        "transformers_version": str(meta_raw.get("transformers_version") or "unknown"),
    }


def _normalize_golden_json(data: Mapping[str, Any], path: Path, root: Path) -> dict[str, Any]:
    raw_kind = str(data.get("kind") or "golden")
    if raw_kind not in {"golden", "paged", "continuous", "naive"}:
        raw_kind = "golden"
    artifact_kind = raw_kind
    meta_raw = dict(data.get("meta") or {})
    cases_raw = [case for case in (data.get("cases") or []) if isinstance(case, dict)]
    timing_mode = _infer_timing_mode(cases_raw)
    if artifact_kind == "golden" and timing_mode == "full":
        timing_mode = "none"

    rel = _rel_path(path, root)
    parent = Path(rel).parent
    label = parent.parts[0] if parent.parts else path.parent.name
    run_id = f"legacy-{artifact_kind}-{_path_slug(parent.as_posix())}"
    logits_info, logits_size = _logits_meta(data, path, root)

    cases_entries: list[dict[str, Any]] = []
    requests: list[RequestRecord] = []
    for index, case in enumerate(cases_raw):
        entry = _case_entry(case, index)
        cases_entries.append(entry)
        ttft, itl = _extract_timing(case, timing_mode)
        stop_reason = case.get("stop_reason")
        ok = _is_ok(stop_reason, entry["output_ids"], entry["output_tokens"])
        if timing_mode in ("full", "decode_only"):
            latency_ms = (ttft or 0.0) + sum(itl)
            requests.append(
                RequestRecord(
                    index=index,
                    ok=ok,
                    start_s=0.0,
                    end_s=latency_ms / 1000.0,
                    latency_ms=latency_ms,
                    ttft_ms=ttft,
                    itl_ms=itl,
                    output_tokens=entry["output_tokens"],
                    input_tokens=entry["input_tokens"],
                    finish_reason=stop_reason,
                    error=None if ok else f"stop_reason={stop_reason}",
                )
            )
        else:
            requests.append(
                RequestRecord(
                    index=index,
                    ok=ok,
                    output_tokens=entry["output_tokens"],
                    input_tokens=entry["input_tokens"],
                    finish_reason=stop_reason,
                    error=None if ok else f"stop_reason={stop_reason}",
                )
            )

    derived: list[str] = []
    ok_count = sum(1 for record in requests if record.ok)
    total = len(requests)
    if timing_mode == "none" or total == 0:
        summary = MetricSummary(
            ok=ok_count,
            failed=total - ok_count,
            total=total,
            wall_time_s=0.0,
            ttft_ms={},
            itl_ms={},
            tpot_ms={},
            e2el_ms={},
            input_tokens=sum(record.input_tokens for record in requests if record.ok),
            output_tokens=sum(record.output_tokens for record in requests if record.ok),
            output_throughput_tok_s=0.0,
            total_throughput_tok_s=0.0,
            request_throughput_rps=0.0,
        )
    else:
        wall_time_s = max((record.end_s for record in requests if record.ok), default=0.0)
        summary = aggregate.summarize(requests, wall_time_s, slo_ms=None)
        derived = [
            "wall_time_s",
            "output_throughput_tok_s",
            "total_throughput_tok_s",
            "request_throughput_rps",
            "steady_state_output_throughput_tok_s",
            "e2el_ms",
            "tpot_ms",
        ]
        if timing_mode == "decode_only":
            # decode_ms 是 batch 级 decode 步耗时：不伪造 TTFT/TPOT/E2EL
            summary.ttft_ms = {}
            summary.tpot_ms = {}
            summary.e2el_ms = {}
            summary.steady_state_output_throughput_tok_s = None
            summary.steady_state_duration_s = None
            summary.steady_state_tokens = None
        elif timing_mode == "partial":
            summary.ttft_ms = {}
            summary.tpot_ms = {}
            summary.steady_state_output_throughput_tok_s = None
            summary.steady_state_duration_s = None
            summary.steady_state_tokens = None

    has_outputs = any(case.get("output_ids") for case in cases_raw)
    capabilities = {
        "timing": timing_mode,
        "correctness": has_outputs,
        "derived_metrics": derived if timing_mode != "none" else [],
        "has_server_stats": False,
        "has_logits": bool(logits_info and logits_info.get("exists")),
    }
    meta = RunMeta(
        run_id=run_id,
        created_at=_created_at(data, path),
        label=label,
        mode=artifact_kind,
        model=str(meta_raw.get("model") or "unknown"),
        git_commit="unknown",
        tags=list(dict.fromkeys(["legacy", artifact_kind, label])),
        notes=f"由 {rel} 只读适配（{timing_mode} timing）",
        source="legacy_json",
        source_path=rel,
    )
    config = {
        "source_path": rel,
        "meta": meta_raw,
        "sampling": data.get("sampling"),
        "prompt_source": data.get("prompt_source"),
        "logits_file": data.get("logits_file"),
        "logits_size_bytes": logits_size,
    }
    return {
        "schema_version": 1,
        "source": "legacy_json",
        "artifact_kind": artifact_kind,
        "source_path": rel,
        "meta": meta.to_dict(),
        "config": config,
        "summary": summary.to_dict(),
        "requests": [record.to_dict() for record in requests],
        "server_stats": [],
        "correctness": None,
        "cases": cases_entries,
        "capabilities": capabilities,
        "logits": logits_info,
        "workload": _legacy_workload_spec(
            num_requests=total,
            input_len=(cases_entries[0]["input_tokens"] if cases_entries else None),
            output_len=(cases_entries[0]["output_tokens"] if cases_entries else None),
        ),
        "engine": _legacy_engine_spec(
            meta_raw,
            label=label,
            kind=artifact_kind,
            model=str(meta_raw.get("model") or "unknown"),
        ),
        "environment": _legacy_environment(meta_raw),
    }


def _normalize_hf_bench_json(data: Mapping[str, Any], path: Path, root: Path) -> dict[str, Any]:
    summary_raw = dict(data.get("summary") or {})
    load = dict(summary_raw.get("load") or {})
    meta_raw = dict(data.get("meta") or {})
    per_request = [item for item in (data.get("per_request") or []) if isinstance(item, dict)]
    load_name = str(load.get("name") or path.stem)
    input_lens = [int(item) for item in (load.get("input_lens") or []) if isinstance(item, int)]
    raw_output_lens = load.get("output_lens")
    output_lens = (
        [int(item) for item in raw_output_lens if isinstance(item, int)]
        if isinstance(raw_output_lens, list)
        else []
    )

    requests: list[RequestRecord] = []
    for index, item in enumerate(per_request):
        ttft = _num(item.get("ttft_ms"))
        itl = _num_list(item.get("itl_ms"))
        output_tokens = int(item.get("output_tokens") or 0)
        stop_reason = item.get("stop_reason")
        ok = _is_ok(stop_reason, output_tokens=output_tokens)
        latency_ms = (ttft or 0.0) + sum(itl)
        requests.append(
            RequestRecord(
                index=index,
                ok=ok,
                start_s=0.0,
                end_s=latency_ms / 1000.0,
                latency_ms=latency_ms,
                ttft_ms=ttft,
                itl_ms=itl,
                output_tokens=output_tokens,
                input_tokens=input_lens[index] if index < len(input_lens) else 0,
                finish_reason=stop_reason,
                error=None if ok else f"stop_reason={stop_reason}",
            )
        )

    wall_time_s = _num(summary_raw.get("wall_s"))
    if wall_time_s is None or wall_time_s <= 0:
        wall_time_s = max((record.end_s for record in requests if record.ok), default=0.0)
    summary = aggregate.summarize(requests, wall_time_s, slo_ms=None)
    throughput = _num(summary_raw.get("throughput_output_tokens_per_s"))
    if throughput is not None:
        summary.output_throughput_tok_s = throughput
    peak_memory = _num(summary_raw.get("peak_memory_gb"))
    if peak_memory is not None:
        summary.peak_memory_gb = peak_memory
    summary.steady_state_output_throughput_tok_s = None
    summary.steady_state_duration_s = None
    summary.steady_state_tokens = None

    rel = _rel_path(path, root)
    run_id = f"legacy-bench-hf-{_path_slug(Path(rel).with_suffix('').as_posix())}"
    created_at = _created_at(data, path)
    meta = RunMeta(
        run_id=run_id,
        created_at=created_at,
        label=load_name,
        mode="bench-hf",
        model=str(meta_raw.get("model") or "unknown"),
        git_commit="unknown",
        tags=list(dict.fromkeys(["legacy", "bench-hf", load_name])),
        notes=f"由 {rel}（HF 基线）只读适配",
        source="legacy_json",
        source_path=rel,
    )
    capabilities = {
        "timing": "full",
        "correctness": False,
        "derived_metrics": ["e2el_ms", "tpot_ms"],
        "has_server_stats": False,
        "has_logits": False,
    }
    config = {
        "source_path": rel,
        "backend": data.get("backend"),
        "meta": meta_raw,
        "config": data.get("config"),
        "load": load,
    }
    return {
        "schema_version": 1,
        "source": "legacy_json",
        "artifact_kind": "bench-hf",
        "source_path": rel,
        "meta": meta.to_dict(),
        "config": config,
        "summary": summary.to_dict(),
        "requests": [record.to_dict() for record in requests],
        "server_stats": [],
        "correctness": None,
        "cases": [],
        "capabilities": capabilities,
        "logits": None,
        "workload": _legacy_workload_spec(
            num_requests=len(per_request),
            input_len=(input_lens[0] if input_lens and len(set(input_lens)) == 1 else None),
            output_len=(output_lens[0] if output_lens and len(set(output_lens)) == 1 else None),
        ),
        "engine": _legacy_engine_spec(
            meta_raw,
            label=load_name,
            kind="bench-hf",
            model=str(meta_raw.get("model") or "unknown"),
        ),
        "environment": _legacy_environment(meta_raw),
    }


def normalize_artifact(
    path: Path, root: Path, data: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    if data is None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    if not isinstance(data, dict):
        return None
    if path.name == "golden.json" or ("cases" in data and "meta" in data):
        if isinstance(data.get("cases"), list):
            return _normalize_golden_json(data, path, root)
        return None
    if "summary" in data and "per_request" in data:
        return _normalize_hf_bench_json(data, path, root)
    return None


def scan_legacy_artifacts(
    root: str | Path,
    *,
    cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    root_path = Path(root)
    store_dir = resolve_store_dir(root_path)
    candidates: list[Path] = []
    json_dirs = {store_dir}
    if (root_path / "bench").is_dir():
        json_dirs.add(root_path / "bench")
    for directory in sorted(json_dirs):
        if directory.is_dir():
            candidates.extend(sorted(directory.glob("*.json")))
    if root_path.is_dir():
        candidates.extend(path for path in sorted(root_path.rglob("golden.json")) if path.is_file())

    artifacts: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen_paths or not path.is_file():
            continue
        seen_paths.add(resolved)
        try:
            stat = path.stat()
        except OSError:
            continue
        key = str(resolved)
        signature = (stat.st_mtime_ns, stat.st_size)
        artifact: dict[str, Any] | None = None
        if cache is not None:
            cached = cache.get(key)
            if cached is not None and cached[0] == signature:
                artifact = cached[1]
        if artifact is None:
            artifact = normalize_artifact(path, root_path)
            if artifact is not None and cache is not None:
                cache[key] = (signature, artifact)
        if artifact is not None:
            artifacts.append(artifact)
    artifacts.sort(
        key=lambda item: (item["meta"].get("created_at") or "", item["meta"]["run_id"]),
        reverse=True,
    )
    return artifacts


def artifact_dimensions(artifact: Mapping[str, Any]) -> dict[str, Any]:
    workload = artifact.get("workload") or {}
    engine = artifact.get("engine") or {}
    model = engine.get("model") or {}
    attention = engine.get("attention") or {}
    kv_cache = engine.get("kv_cache") or {}
    scheduler = engine.get("scheduler") or {}
    parallelism = engine.get("parallelism") or {}
    cuda_graph = engine.get("cuda_graph") or {}
    model_quant = model.get("quantization") or {}
    kv_quant = kv_cache.get("quantization") or {}
    optimization = artifact.get("optimization") or {}
    optimization_switch = optimization.get("switch") or {}
    meta = artifact.get("meta") or {}
    return {
        "experiment_id": artifact.get("experiment_id"),
        "case_id": artifact.get("case_id"),
        "scenario": workload.get("scenario"),
        "concurrency": workload.get("concurrency"),
        "input_len": workload.get("input_len"),
        "output_len": workload.get("output_len"),
        "shared_prefix_len": workload.get("shared_prefix_len"),
        "cache_state": workload.get("cache_state"),
        "attention_backend": attention.get("backend"),
        "kv_management": kv_cache.get("management"),
        "prefix_cache_type": kv_cache.get("prefix_cache_type"),
        "scheduler_mode": scheduler.get("mode"),
        "scheduler_policy": scheduler.get("policy"),
        "parallelism_type": parallelism.get("type"),
        "model_quant": model_quant.get("method"),
        "kv_quant": kv_quant.get("method"),
        "cuda_graph_enabled": (int(bool(cuda_graph.get("enabled"))) if cuda_graph else None),
        "overlap_scheduling": (
            int(bool(scheduler.get("overlap_scheduling")))
            if scheduler.get("overlap_scheduling") is not None
            else None
        ),
        "page_size": kv_cache.get("page_size") or attention.get("page_size"),
        "memory_ratio": kv_cache.get("memory_ratio") or kv_cache.get("gpu_memory_utilization"),
        "num_pages": kv_cache.get("num_pages"),
        "token_capacity": kv_cache.get("token_capacity"),
        "optimization_module": optimization.get("module"),
        "optimization_variant": optimization.get("variant"),
        "optimization_pair_id": optimization.get("pair_id"),
        "optimization_switch_key": optimization_switch.get("key"),
        "optimization_switch_value": optimization_switch.get("value"),
        "source": artifact.get("source"),
        "artifact_kind": artifact.get("artifact_kind"),
        "source_path": artifact.get("source_path"),
        "meta_labels": meta.get("label"),
    }


def artifact_to_list_row(artifact: Mapping[str, Any]) -> dict[str, Any]:
    meta = artifact.get("meta") or {}
    summary = artifact.get("summary") or {}
    ttft = summary.get("ttft_ms") or {}
    itl = summary.get("itl_ms") or {}
    tpot = summary.get("tpot_ms") or {}
    e2el = summary.get("e2el_ms") or {}
    dimensions = artifact_dimensions(artifact)
    return {
        "run_id": meta.get("run_id"),
        "created_at": meta.get("created_at"),
        "label": meta.get("label"),
        "mode": meta.get("mode"),
        "model": meta.get("model"),
        "git_commit": meta.get("git_commit"),
        "tags": list(meta.get("tags") or []),
        "ok": summary.get("ok", 0),
        "failed": summary.get("failed", 0),
        "total": summary.get("total", 0),
        "ttft_p50_ms": ttft.get("p50"),
        "ttft_p99_ms": ttft.get("p99"),
        "itl_p50_ms": itl.get("p50"),
        "itl_p99_ms": itl.get("p99"),
        "tpot_p50_ms": tpot.get("p50"),
        "e2el_p50_ms": e2el.get("p50"),
        "output_throughput_tok_s": summary.get("output_throughput_tok_s"),
        "request_throughput_rps": summary.get("request_throughput_rps"),
        "wall_time_s": summary.get("wall_time_s"),
        "peak_memory_gb": summary.get("peak_memory_gb"),
        "steady_state_output_throughput_tok_s": summary.get("steady_state_output_throughput_tok_s"),
        "steady_state_duration_s": summary.get("steady_state_duration_s"),
        "steady_state_tokens": summary.get("steady_state_tokens"),
        "summary": summary,
        "artifact_dir": artifact.get("source_path"),
        "source": artifact.get("source"),
        "artifact_kind": artifact.get("artifact_kind"),
        "source_path": artifact.get("source_path"),
        "capabilities": artifact.get("capabilities"),
        "experiment_id": dimensions["experiment_id"],
        "case_id": dimensions["case_id"],
        "scenario": dimensions["scenario"],
        "concurrency": dimensions["concurrency"],
        "input_len": dimensions["input_len"],
        "output_len": dimensions["output_len"],
        "shared_prefix_len": dimensions["shared_prefix_len"],
        "cache_state": dimensions["cache_state"],
        "attention_backend": dimensions["attention_backend"],
        "kv_management": dimensions["kv_management"],
        "prefix_cache_type": dimensions["prefix_cache_type"],
        "scheduler_mode": dimensions["scheduler_mode"],
        "scheduler_policy": dimensions["scheduler_policy"],
        "parallelism_type": dimensions["parallelism_type"],
        "model_quant": dimensions["model_quant"],
        "kv_quant": dimensions["kv_quant"],
        "cuda_graph_enabled": dimensions["cuda_graph_enabled"],
        "overlap_scheduling": dimensions["overlap_scheduling"],
        "page_size": dimensions["page_size"],
        "memory_ratio": dimensions["memory_ratio"],
        "num_pages": dimensions["num_pages"],
        "token_capacity": dimensions["token_capacity"],
        "optimization_module": dimensions["optimization_module"],
        "optimization_variant": dimensions["optimization_variant"],
        "optimization_pair_id": dimensions["optimization_pair_id"],
        "optimization_switch_key": dimensions["optimization_switch_key"],
        "optimization_switch_value": dimensions["optimization_switch_value"],
        "optimization": artifact.get("optimization"),
        "workload": artifact.get("workload") or {},
        "engine": artifact.get("engine") or {},
        "environment": artifact.get("environment") or {},
    }


def artifact_to_run_record(
    artifact: Mapping[str, Any], *, mode_override: str | None = None
) -> RunRecord:
    meta = RunMeta.from_dict(artifact.get("meta") or {})
    if mode_override is not None:
        meta = dataclasses.replace(meta, mode=mode_override)
    return RunRecord(
        meta=meta,
        config=dict(artifact.get("config") or {}),
        summary=MetricSummary.from_dict(artifact.get("summary") or {}),
        requests=[RequestRecord.from_dict(item) for item in (artifact.get("requests") or [])],
        server_stats=list(artifact.get("server_stats") or []),
        correctness=artifact.get("correctness"),
        experiment_id=artifact.get("experiment_id"),
        case_id=artifact.get("case_id"),
        workload=dict(artifact.get("workload") or {}),
        engine=dict(artifact.get("engine") or {}),
        environment=dict(artifact.get("environment") or {}),
        repeat_index=int(artifact.get("repeat_index", 0) or 0),
        repeat_count=int(artifact.get("repeat_count", 1) or 1),
        variance_warnings=[str(item) for item in artifact.get("variance_warnings") or []],
        correctness_outputs=list(artifact.get("correctness_outputs") or []),
        optimization=(
            dict(artifact["optimization"])
            if isinstance(artifact.get("optimization"), Mapping)
            else None
        ),
    )


def compare_cases(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    base_cases = {
        str(case.get("id")): case
        for case in (baseline.get("cases") or [])
        if isinstance(case, dict) and case.get("output_ids")
    }
    cand_cases = {
        str(case.get("id")): case
        for case in (candidate.get("cases") or [])
        if isinstance(case, dict) and case.get("output_ids")
    }
    if not base_cases or not cand_cases:
        return {
            "comparable": False,
            "matched": 0,
            "total": 0,
            "mismatches": [],
            "missing_in_baseline": [],
            "missing_in_candidate": [],
        }
    common_ids = sorted(set(base_cases) & set(cand_cases))
    matched = 0
    mismatches: list[dict[str, Any]] = []
    for case_id in common_ids:
        base_ids = [int(token) for token in base_cases[case_id].get("output_ids") or []]
        cand_ids = [int(token) for token in cand_cases[case_id].get("output_ids") or []]
        if base_ids == cand_ids:
            matched += 1
            continue
        first_diff = next(
            (
                index
                for index, (left, right) in enumerate(zip(base_ids, cand_ids, strict=False))
                if left != right
            ),
            min(len(base_ids), len(cand_ids)),
        )
        mismatches.append(
            {
                "id": case_id,
                "first_diff": first_diff,
                "baseline_len": len(base_ids),
                "candidate_len": len(cand_ids),
            }
        )
    return {
        "comparable": True,
        "matched": matched,
        "total": len(common_ids),
        "mismatches": mismatches,
        "missing_in_baseline": sorted(set(cand_cases) - set(base_cases)),
        "missing_in_candidate": sorted(set(base_cases) - set(cand_cases)),
    }


def _nested_get(data: Mapping[str, Any] | None, path: str) -> Any:
    current: Any = data or {}
    for key in path.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _component_diff(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> list[dict[str, Any]]:
    base_workload = baseline.get("workload") or {}
    cand_workload = candidate.get("workload") or {}
    base_engine = baseline.get("engine") or {}
    cand_engine = candidate.get("engine") or {}
    base_meta = baseline.get("meta") or {}
    cand_meta = candidate.get("meta") or {}

    group_specs: list[
        tuple[str, str, list[tuple[str, str]], Mapping[str, Any], Mapping[str, Any]]
    ] = [
        (
            "workload",
            "工作负载",
            [
                ("scenario", "场景"),
                ("concurrency", "并发"),
                ("input_len", "输入长度"),
                ("output_len", "输出长度"),
                ("num_requests", "请求数"),
                ("shared_prefix_len", "共享前缀长度"),
                ("cache_state", "Cache 状态"),
            ],
            base_workload,
            cand_workload,
        ),
        (
            "model",
            "模型与量化",
            [
                ("id", "模型"),
                ("dtype", "dtype"),
                ("quantization.method", "模型量化方法"),
                ("quantization.bits", "模型量化位宽"),
            ],
            base_engine.get("model") or {},
            cand_engine.get("model") or {},
        ),
        (
            "attention",
            "注意力后端",
            [
                ("backend", "有效后端"),
                ("prefill_backend", "Prefill 后端"),
                ("decode_backend", "Decode 后端"),
                ("page_size", "Page Size"),
            ],
            base_engine.get("attention") or {},
            cand_engine.get("attention") or {},
        ),
        (
            "kv_cache",
            "KV Cache / 显存预算",
            [
                ("management", "KV 管理"),
                ("prefix_cache_type", "前缀缓存类型"),
                ("page_size", "Page Size"),
                ("num_pages", "页数"),
                ("token_capacity", "Token 容量"),
                ("memory_ratio", "Memory Ratio"),
                ("quantization.method", "KV 量化方法"),
                ("quantization.bits", "KV 量化位宽"),
            ],
            base_engine.get("kv_cache") or {},
            cand_engine.get("kv_cache") or {},
        ),
        (
            "scheduler",
            "调度器",
            [
                ("mode", "模式"),
                ("policy", "策略"),
                ("chunked_prefill", "Chunked Prefill"),
                ("max_running_req", "max_running_req"),
                ("max_extend_tokens", "max_extend_tokens"),
                ("overlap_scheduling", "重叠调度"),
                ("pd_separation.enabled", "PD 分离"),
            ],
            base_engine.get("scheduler") or {},
            cand_engine.get("scheduler") or {},
        ),
        (
            "parallelism",
            "并行方式",
            [
                ("type", "类型"),
                ("tp_size", "TP"),
                ("dp_size", "DP"),
                ("pp_size", "PP"),
                ("world_size", "World Size"),
            ],
            base_engine.get("parallelism") or {},
            cand_engine.get("parallelism") or {},
        ),
        (
            "cuda_graph",
            "CUDA Graph",
            [
                ("enabled", "是否开启"),
                ("max_capture_batch_size", "最大捕获 Batch Size"),
            ],
            base_engine.get("cuda_graph") or {},
            cand_engine.get("cuda_graph") or {},
        ),
    ]
    result: list[dict[str, Any]] = []
    for group, group_label, field_defs, base_data, cand_data in group_specs:
        items = []
        for path, label in field_defs:
            base_value = _nested_get(base_data, path)
            cand_value = _nested_get(cand_data, path)
            items.append(
                {
                    "key": path,
                    "label": label,
                    "baseline": base_value,
                    "candidate": cand_value,
                    "same": base_value == cand_value,
                }
            )
        result.append({"group": group, "label": group_label, "items": items})

    base_opt = baseline.get("optimization") or {}
    cand_opt = candidate.get("optimization") or {}
    harness_pairs = [
        ("label", "Label", base_meta.get("label"), cand_meta.get("label")),
        (
            "optimization.module",
            "优化模块",
            base_opt.get("module"),
            cand_opt.get("module"),
        ),
        (
            "optimization.variant",
            "优化变体",
            base_opt.get("variant"),
            cand_opt.get("variant"),
        ),
        (
            "optimization.pair_id",
            "配对组",
            base_opt.get("pair_id"),
            cand_opt.get("pair_id"),
        ),
        ("source", "来源", baseline.get("source"), candidate.get("source")),
        (
            "artifact_kind",
            "类型",
            baseline.get("artifact_kind") or base_meta.get("mode"),
            candidate.get("artifact_kind") or cand_meta.get("mode"),
        ),
        ("git_commit", "Commit", base_meta.get("git_commit"), cand_meta.get("git_commit")),
        (
            "source_path",
            "来源路径",
            base_meta.get("source_path") or baseline.get("source_path"),
            cand_meta.get("source_path") or candidate.get("source_path"),
        ),
    ]
    result.append(
        {
            "group": "harness",
            "label": "实验归类",
            "items": [
                {
                    "key": key,
                    "label": label,
                    "baseline": base_value,
                    "candidate": cand_value,
                    "same": base_value == cand_value,
                }
                for key, label, base_value, cand_value in harness_pairs
            ],
        }
    )
    return result


def _fairness_warning(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> str | None:
    base_meta = baseline.get("meta") or {}
    cand_meta = candidate.get("meta") or {}
    reasons: list[str] = []
    if base_meta.get("model") != cand_meta.get("model"):
        reasons.append("模型不同")
    base_workload = baseline.get("workload") or {}
    cand_workload = candidate.get("workload") or {}
    labels = {
        "scenario": "场景",
        "concurrency": "并发",
        "input_len": "输入长度",
        "output_len": "输出长度",
        "shared_prefix_len": "共享前缀长度",
        "cache_state": "Cache 状态",
    }
    for key, label in labels.items():
        if base_workload.get(key) != cand_workload.get(key):
            reasons.append(f"{label}不同")
    if not reasons:
        return None
    return "工作负载/模型不一致（" + "；".join(reasons) + "），性能差异不能直接归因于引擎优化"


def compare_artifacts(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    thresholds: RegressionThresholds | None = None,
) -> dict[str, Any]:
    base_source = baseline.get("source")
    cand_source = candidate.get("source")
    both_legacy = base_source == "legacy_json" and cand_source == "legacy_json"
    cross_source = base_source != cand_source
    if both_legacy:
        mode_override = "legacy"
    elif cross_source:
        # 同模型跨来源（如 bench_store serving vs legacy continuous/bench-hf）允许按性能对比
        mode_override = "comparable"
    else:
        mode_override = None
    base_record = artifact_to_run_record(baseline, mode_override=mode_override)
    cand_record = artifact_to_run_record(candidate, mode_override=mode_override)
    result: CompareResult = compare_runs(base_record, cand_record, thresholds)
    data = result.to_dict()
    base_meta_data = baseline.get("meta") or {}
    cand_meta_data = candidate.get("meta") or {}
    data["baseline_meta"] = base_meta_data
    data["candidate_meta"] = cand_meta_data
    data["baseline_correctness"] = baseline.get("correctness")
    data["candidate_correctness"] = candidate.get("correctness")
    data["component_diff"] = _component_diff(baseline, candidate)
    data["fairness_warning"] = _fairness_warning(baseline, candidate)

    def _dim(base_value: Any, cand_value: Any) -> dict[str, Any]:
        return {"baseline": base_value, "candidate": cand_value, "same": base_value == cand_value}

    data["dimension_diff"] = {
        "model": _dim(base_meta_data.get("model"), cand_meta_data.get("model")),
        "label": _dim(base_meta_data.get("label"), cand_meta_data.get("label")),
        "mode": _dim(base_meta_data.get("mode"), cand_meta_data.get("mode")),
        "source": _dim(baseline.get("source"), candidate.get("source")),
        "artifact_kind": _dim(
            baseline.get("artifact_kind") or base_meta_data.get("mode"),
            candidate.get("artifact_kind") or cand_meta_data.get("mode"),
        ),
    }

    base_cap = baseline.get("capabilities") or {"timing": "full", "correctness": False}
    cand_cap = candidate.get("capabilities") or {"timing": "full", "correctness": False}
    data["capabilities"] = {"baseline": base_cap, "candidate": cand_cap}
    base_timing = _TIMING_LEVELS.get(str(base_cap.get("timing", "full")), 2)
    cand_timing = _TIMING_LEVELS.get(str(cand_cap.get("timing", "full")), 2)
    timing_comparable = min(base_timing, cand_timing) >= 1

    from tools.benchkit.correctness import compare_outputs

    outputs_correctness = compare_outputs(
        baseline.get("correctness_outputs") or [],
        candidate.get("correctness_outputs") or [],
    )
    correctness = (
        outputs_correctness
        if outputs_correctness.get("comparable")
        else compare_cases(baseline, candidate)
    )
    data["correctness"] = correctness
    internal_failures: list[str] = []
    for side, artifact in (("baseline", baseline), ("candidate", candidate)):
        item = artifact.get("correctness")
        if isinstance(item, Mapping) and item.get("passed") is False:
            internal_failures.append(side)
    data["correctness_failures"] = internal_failures
    if not timing_comparable:
        data["regressions"] = []
    perf_ok = not data.get("regressions", []) if timing_comparable else True
    correctness_ok = not internal_failures
    if correctness.get("comparable"):
        correctness_ok = correctness_ok and (
            correctness["matched"] == correctness["total"]
            and not correctness.get("mismatches")
            and not correctness.get("missing_in_baseline")
            and not correctness.get("missing_in_candidate")
        )
    if timing_comparable and correctness.get("comparable"):
        comparison_mode = "performance+correctness"
    elif timing_comparable:
        comparison_mode = "performance"
    elif correctness.get("comparable"):
        comparison_mode = "correctness_only"
    else:
        comparison_mode = "none"
    has_comparable_dimension = timing_comparable or bool(correctness.get("comparable"))
    if not has_comparable_dimension:
        comparison_mode = "none"
        data["compatible"] = False
        message = "no comparable metrics or correctness outputs (missing timing or token outputs)"
        if message not in data.get("incompatibilities", []):
            data.setdefault("incompatibilities", []).append(message)
    data["timing_comparable"] = timing_comparable
    data["comparison_mode"] = comparison_mode
    data["passed"] = bool(data.get("compatible", True) and perf_ok and correctness_ok)
    return data
