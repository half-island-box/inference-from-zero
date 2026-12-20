"""把逐请求记录汇总为指标：百分位、吞吐、TPOT、goodput。"""

from __future__ import annotations

from typing import Iterable, Mapping

from tools.benchkit.schema import MetricSummary, RequestRecord

PERCENTILES = (50, 90, 99)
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

    return MetricSummary(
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
    )
