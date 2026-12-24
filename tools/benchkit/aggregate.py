"""把逐请求记录汇总为指标：百分位、吞吐、TPOT、goodput。"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from tools.benchkit.schema import MetricSummary, RequestRecord

PERCENTILES = (50, 90, 95, 99)
SLO_KEYS = ("ttft", "tpot", "e2el")


def percentile(values: Iterable[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if not 0 <= q <= 100:
        raise ValueError(f"percentile out of range: {q}")
    index = int(round((q / 100.0) * (len(ordered) - 1)))
    return ordered[min(len(ordered) - 1, max(0, index))]


def percentile_map(values: Iterable[float]) -> dict[str, float]:
    items = list(values)
    return {f"p{p}": percentile(items, p) for p in PERCENTILES}


def parse_slo(spec: str) -> dict[str, float]:
    """解析 ``ttft=500,tpot=50,e2el=3000``（单位 ms）。"""
    slo: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"invalid SLO item: {part!r}")
        name, raw = part.split("=", 1)
        name = name.strip().lower()
        if name not in SLO_KEYS:
            raise ValueError(f"unknown SLO metric: {name!r}, expected one of {SLO_KEYS}")
        value = float(raw)
        if value <= 0:
            raise ValueError(f"SLO value must be positive: {part!r}")
        slo[name] = value
    if not slo:
        raise ValueError("empty SLO spec")
    return slo


def _tpot_ms(record: RequestRecord) -> float:
    # 单 token 响应没有 token 间隔，按官方 sglang 口径计 0
    if record.output_tokens <= 1 or record.ttft_ms is None:
        return 0.0
    return (record.latency_ms - record.ttft_ms) / (record.output_tokens - 1)


def _goodput(
    ok_records: list[RequestRecord],
    total: int,
    wall_time_s: float,
    slo_ms: Mapping[str, float],
) -> dict[str, object]:
    good = 0
    met_counts = dict.fromkeys(slo_ms, 0)
    for record in ok_records:
        observed = {
            "ttft": record.ttft_ms or 0.0,
            "tpot": _tpot_ms(record),
            "e2el": record.latency_ms,
        }
        met = [name for name, limit in slo_ms.items() if observed[name] <= limit]
        for name in met:
            met_counts[name] += 1
        if len(met) == len(slo_ms):
            good += 1
    denominator = total if total > 0 else 1
    return {
        "goodput_slos_ms": dict(slo_ms),
        "good_requests": good,
        "request_goodput_rps": good / wall_time_s if wall_time_s > 0 else 0.0,
        "slo_attainment": good / denominator,
        "slo_attainment_by_metric": {k: v / denominator for k, v in met_counts.items()},
    }


def steady_state_throughput(
    requests: list[RequestRecord],
) -> tuple[float | None, float | None, float | None]:
    """满 batch 稳态解码吞吐：最后一个请求首 token → 第一个请求末 token。

    需要全部成功请求都有流式 token 时间（至少 2 个 token），否则返回 None。
    """
    ok_records = [record for record in requests if record.ok]
    if not ok_records:
        return None, None, None
    times_per_req: list[tuple[list[float], int]] = []
    for record in ok_records:
        if record.ttft_ms is None:
            return None, None, None
        times = [record.start_s + record.ttft_ms / 1000.0]
        for gap in record.itl_ms:
            times.append(times[-1] + gap / 1000.0)
        if len(times) < 2:
            return None, None, None
        times_per_req.append((times, record.output_tokens))
    start = max(times[0] for times, _ in times_per_req)
    end = min(times[-1] for times, _ in times_per_req)
    duration = end - start
    if duration <= 0:
        return None, None, None
    tokens = 0.0
    for times, output_tokens in times_per_req:
        weight = output_tokens / len(times) if output_tokens > 0 else 1.0
        tokens += sum(weight for t in times if start < t <= end)
    if tokens <= 0:
        return None, None, None
    return tokens / duration, duration, tokens


def summarize(
    requests: list[RequestRecord],
    wall_time_s: float,
    slo_ms: Mapping[str, float] | None = None,
) -> MetricSummary:
    ok_records = [r for r in requests if r.ok]
    total = len(requests)
    failed = total - len(ok_records)

    ttfts = [r.ttft_ms or 0.0 for r in ok_records]
    itls = [value for r in ok_records for value in r.itl_ms]
    tpots = [_tpot_ms(r) for r in ok_records]
    e2els = [r.latency_ms for r in ok_records]

    input_tokens = sum(r.input_tokens for r in ok_records)
    output_tokens = sum(r.output_tokens for r in ok_records)
    wall = wall_time_s if wall_time_s > 0 else 0.0

    steady_tput, steady_duration, steady_tokens = steady_state_throughput(requests)

    goodput = None
    if slo_ms:
        unknown = set(slo_ms) - set(SLO_KEYS)
        if unknown:
            raise ValueError(f"unknown SLO metrics: {sorted(unknown)}")
        goodput = _goodput(ok_records, total, wall, slo_ms)

    summary = MetricSummary(
        ok=len(ok_records),
        failed=failed,
        total=total,
        wall_time_s=wall,
        ttft_ms=percentile_map(ttfts),
        itl_ms=percentile_map(itls),
        tpot_ms=percentile_map(tpots),
        e2el_ms=percentile_map(e2els),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        output_throughput_tok_s=output_tokens / wall if wall > 0 else 0.0,
        total_throughput_tok_s=(input_tokens + output_tokens) / wall if wall > 0 else 0.0,
        request_throughput_rps=len(ok_records) / wall if wall > 0 else 0.0,
        goodput=goodput,
        steady_state_output_throughput_tok_s=steady_tput,
        steady_state_duration_s=steady_duration,
        steady_state_tokens=steady_tokens,
        prompt_throughput_tok_s=input_tokens / wall if wall > 0 else 0.0,
    )
    _attach_prefix_cache_metrics(summary, ok_records)
    return summary


def _attach_prefix_cache_metrics(summary: MetricSummary, ok_records: list[RequestRecord]) -> None:
    cold_ttfts = [
        record.ttft_ms
        for record in ok_records
        if record.cache_phase == "cold" and record.ttft_ms is not None
    ]
    warm_ttfts = [
        record.ttft_ms
        for record in ok_records
        if record.cache_phase == "warm" and record.ttft_ms is not None
    ]
    cached_total = sum(record.cached_tokens for record in ok_records)
    prompt_total = sum(record.input_tokens for record in ok_records)
    if prompt_total > 0 and cached_total > 0:
        summary.kv.setdefault("prefix_cache_hit_rate", cached_total / prompt_total)
    if not cold_ttfts and not warm_ttfts and cached_total == 0:
        return
    cold_p50 = percentile(cold_ttfts, 50) if cold_ttfts else None
    cold_p95 = percentile(cold_ttfts, 95) if cold_ttfts else None
    warm_p50 = percentile(warm_ttfts, 50) if warm_ttfts else None
    warm_p95 = percentile(warm_ttfts, 95) if warm_ttfts else None
    speedup = (
        cold_p50 / warm_p50
        if cold_p50 is not None and warm_p50 is not None and warm_p50 > 0
        else None
    )
    summary.prefix_cache = {
        "cold_ttft_p50_ms": cold_p50,
        "cold_ttft_p95_ms": cold_p95,
        "warm_ttft_p50_ms": warm_p50,
        "warm_ttft_p95_ms": warm_p95,
        "ttft_speedup": speedup,
        "hit_rate": summary.kv.get("prefix_cache_hit_rate"),
    }


def enrich_summary_with_stats(
    summary: MetricSummary, samples: list[dict[str, Any]]
) -> MetricSummary:
    """从 server_stats / sampler 样本提炼 KV 利用率、显存与 prefill 吞吐。"""
    if not samples:
        return summary
    ordered = sorted(samples, key=lambda item: item.get("t_s", 0.0))
    kv_utils: list[float] = []
    used_tokens: list[float] = []
    cache_pages: list[float] = []
    token_capacity: int | None = None
    prefix_hit: float | None = None
    gpu_peak_used_gb: float | None = None
    gpu_total_gb: float | None = None
    gpu_min_free_gb: float | None = None
    gpu_util_peak: float | None = None
    torch_alloc_peak: float | None = None
    torch_reserved_peak: float | None = None

    def _max(current: float | None, value: Any) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            return number if current is None else max(current, number)
        return current

    def _min(current: float | None, value: Any) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            return number if current is None else min(current, number)
        return current

    for sample in ordered:
        page_size = sample.get("page_size")
        total_pages = sample.get("kv_total_pages")
        used_pages = sample.get("kv_used_pages")
        if isinstance(total_pages, int):
            cap = sample.get("token_capacity") or sample.get("kv_token_capacity")
            if isinstance(cap, int):
                token_capacity = cap
            elif isinstance(page_size, int):
                token_capacity = total_pages * page_size
        if isinstance(page_size, int) and isinstance(used_pages, int):
            used_tokens.append(float(used_pages * page_size))
        elif isinstance(sample.get("kv_used_tokens"), (int, float)):
            used_tokens.append(float(sample["kv_used_tokens"]))
        if isinstance(sample.get("kv_cache_pages"), (int, float)):
            cache_pages.append(float(sample["kv_cache_pages"]))
        util = sample.get("kv_utilization")
        if not isinstance(util, (int, float)):
            if isinstance(sample.get("kv_token_usage"), (int, float)):
                util = sample["kv_token_usage"]
            elif (
                isinstance(total_pages, (int, float))
                and total_pages > 0
                and isinstance(used_pages, (int, float))
            ):
                util = used_pages / total_pages
        if isinstance(util, (int, float)):
            kv_utils.append(float(util))
        if isinstance(sample.get("prefix_cache_hit_rate"), (int, float)):
            prefix_hit = float(sample["prefix_cache_hit_rate"])

        total_bytes = sample.get("gpu_memory_total_bytes")
        if isinstance(total_bytes, (int, float)) and total_bytes > 0:
            gpu_total_gb = max(gpu_total_gb or 0.0, total_bytes / 1024**3)
        if isinstance(sample.get("gpu_mem_total_mb"), (int, float)):
            gpu_total_gb = max(gpu_total_gb or 0.0, sample["gpu_mem_total_mb"] / 1024.0)
        free_bytes = sample.get("gpu_memory_free_bytes")
        if isinstance(free_bytes, (int, float)):
            gpu_min_free_gb = _min(gpu_min_free_gb, free_bytes / 1024**3)
        headroom_bytes = sample.get("gpu_memory_headroom_bytes")
        if isinstance(headroom_bytes, (int, float)):
            gpu_min_free_gb = _min(gpu_min_free_gb, headroom_bytes / 1024**3)
        for key_factory in (
            lambda: sample.get("gpu_memory_used_bytes"),
            lambda: (
                sample.get("gpu_mem_used_mb", 0) * 1024**2
                if isinstance(sample.get("gpu_mem_used_mb"), (int, float))
                else None
            ),
            lambda: sample.get("gpu_memory_reserved_bytes"),
        ):
            value = key_factory()
            if isinstance(value, (int, float)) and value > 0:
                gpu_peak_used_gb = _max(gpu_peak_used_gb, value / 1024**3)
        if isinstance(sample.get("gpu_memory_allocated_bytes"), (int, float)):
            torch_alloc_peak = _max(
                torch_alloc_peak, sample["gpu_memory_allocated_bytes"] / 1024**3
            )
        if isinstance(sample.get("gpu_memory_reserved_bytes"), (int, float)):
            torch_reserved_peak = _max(
                torch_reserved_peak, sample["gpu_memory_reserved_bytes"] / 1024**3
            )
        if isinstance(sample.get("gpu_util_percent"), (int, float)):
            gpu_util_peak = _max(gpu_util_peak, sample["gpu_util_percent"])

    kv: dict[str, Any] = dict(summary.kv)
    if token_capacity is not None:
        kv["token_capacity"] = token_capacity
    if used_tokens:
        kv["used_tokens_peak"] = max(used_tokens)
    if kv_utils:
        kv["utilization_peak"] = max(kv_utils)
        kv["utilization_avg"] = sum(kv_utils) / len(kv_utils)
    if cache_pages:
        kv["cache_pages_peak"] = max(cache_pages)
    if prefix_hit is not None:
        kv["prefix_cache_hit_rate"] = prefix_hit
    summary.kv = kv

    headroom_value = gpu_min_free_gb
    if headroom_value is None and gpu_total_gb is not None and gpu_peak_used_gb is not None:
        headroom_value = max(gpu_total_gb - gpu_peak_used_gb, 0.0)
    memory = {
        "gpu_total_memory_gb": gpu_total_gb,
        "gpu_peak_used_gb": gpu_peak_used_gb,
        "gpu_headroom_gb": headroom_value,
        "gpu_utilization_pct_peak": gpu_util_peak,
        "torch_peak_allocated_gb": torch_alloc_peak,
        "torch_peak_reserved_gb": torch_reserved_peak,
    }
    summary.memory = {key: value for key, value in memory.items() if value is not None}
    if summary.peak_memory_gb is None:
        candidate = torch_reserved_peak or gpu_peak_used_gb
        if candidate is not None:
            summary.peak_memory_gb = candidate

    first_tokens = None
    first_time = None
    last_tokens = None
    last_time = None
    for sample in ordered:
        tokens = sample.get("prefill_tokens_total")
        time_ms = sample.get("prefill_time_ms_total")
        if not isinstance(tokens, (int, float)) or not isinstance(time_ms, (int, float)):
            continue
        if first_tokens is None:
            first_tokens, first_time = float(tokens), float(time_ms)
        last_tokens, last_time = float(tokens), float(time_ms)
    if last_tokens is not None and last_time is not None:
        delta_tokens = last_tokens - (first_tokens or 0.0)
        delta_time_ms = last_time - (first_time or 0.0)
        if delta_tokens > 0 and delta_time_ms > 0:
            summary.prefill_throughput_tok_s = delta_tokens / (delta_time_ms / 1000.0)
        elif last_tokens > 0 and last_time > 0:
            summary.prefill_throughput_tok_s = last_tokens / (last_time / 1000.0)
    if prefix_hit is not None and summary.prefix_cache is not None:
        summary.prefix_cache["hit_rate"] = prefix_hit
    return summary
