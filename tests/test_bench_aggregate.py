"""Bench 汇总指标：百分位、TPOT、吞吐、goodput。"""

from __future__ import annotations

import pytest

from tools.benchkit.aggregate import (
    enrich_summary_with_stats,
    parse_slo,
    percentile,
    percentile_map,
    summarize,
)
from tools.benchkit.schema import RequestRecord


def test_percentile() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 50) == 3.0
    assert percentile(values, 99) == 5.0
    assert percentile(values, 0) == 1.0
    assert percentile([], 50) == 0.0
    with pytest.raises(ValueError):
        percentile([1.0], 101.0)


def test_percentile_map_keys() -> None:
    assert percentile_map([1.0, 2.0, 3.0]) == {"p50": 2.0, "p90": 3.0, "p95": 3.0, "p99": 3.0}
    assert percentile_map([]) == {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0}


def test_parse_slo() -> None:
    assert parse_slo("ttft=500, tpot=50,e2el=3000") == {
        "ttft": 500.0,
        "tpot": 50.0,
        "e2el": 3000.0,
    }
    for bad in ("", "ttft", "foo=1", "ttft=0", "ttft=-1", "ttft=abc"):
        with pytest.raises(ValueError):
            parse_slo(bad)


def test_summarize_metrics_and_goodput() -> None:
    requests = [
        RequestRecord(
            index=0,
            ok=True,
            latency_ms=100.0,
            ttft_ms=20.0,
            itl_ms=[10.0, 10.0, 10.0],
            output_tokens=4,
            input_tokens=10,
        ),
        RequestRecord(
            index=1,
            ok=True,
            latency_ms=200.0,
            ttft_ms=50.0,
            itl_ms=[30.0],
            output_tokens=2,
        ),
        RequestRecord(index=2, ok=False, error="boom"),
    ]
    slo = {"ttft": 30.0, "tpot": 100.0, "e2el": 150.0}
    summary = summarize(requests, wall_time_s=2.0, slo_ms=slo)

    assert (summary.ok, summary.failed, summary.total) == (2, 1, 3)
    assert summary.wall_time_s == 2.0
    assert summary.ttft_ms["p50"] == percentile([20.0, 50.0], 50)
    assert summary.itl_ms["p50"] == percentile([10.0, 10.0, 10.0, 30.0], 50)
    # tpot: (100-20)/3, (200-50)/1
    assert summary.tpot_ms["p99"] == pytest.approx(150.0)
    assert summary.e2el_ms["p99"] == pytest.approx(200.0)
    assert summary.input_tokens == 10
    assert summary.output_tokens == 6
    assert summary.output_throughput_tok_s == pytest.approx(3.0)
    assert summary.total_throughput_tok_s == pytest.approx(8.0)
    assert summary.request_throughput_rps == pytest.approx(1.0)

    assert summary.goodput is not None
    assert summary.goodput["goodput_slos_ms"] == slo
    assert summary.goodput["good_requests"] == 1
    assert summary.goodput["request_goodput_rps"] == pytest.approx(0.5)
    assert summary.goodput["slo_attainment"] == pytest.approx(1 / 3)
    assert summary.goodput["slo_attainment_by_metric"] == pytest.approx(
        {"ttft": 1 / 3, "tpot": 1 / 3, "e2el": 1 / 3}
    )


def test_single_token_tpot_is_zero_and_no_slo() -> None:
    requests = [RequestRecord(index=0, ok=True, latency_ms=100.0, ttft_ms=10.0, output_tokens=1)]
    summary = summarize(requests, wall_time_s=0.5)
    assert summary.tpot_ms == {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0}
    assert summary.goodput is None


def test_zero_wall_time_and_unknown_slo() -> None:
    requests = [RequestRecord(index=0, ok=True, latency_ms=10.0, ttft_ms=5.0, output_tokens=2)]
    summary = summarize(requests, wall_time_s=0.0)
    assert summary.output_throughput_tok_s == 0.0
    assert summary.request_throughput_rps == 0.0

    with pytest.raises(ValueError, match="unknown SLO"):
        summarize(requests, wall_time_s=1.0, slo_ms={"bogus": 1.0})


def test_steady_state_single_request() -> None:
    record = RequestRecord(
        index=0,
        ok=True,
        start_s=0.0,
        end_s=0.3,
        latency_ms=300.0,
        ttft_ms=100.0,
        itl_ms=[50.0, 50.0, 50.0, 50.0],
        output_tokens=5,
    )
    summary = summarize([record], wall_time_s=0.3)
    assert summary.steady_state_duration_s == pytest.approx(0.2)
    assert summary.steady_state_tokens == pytest.approx(4.0)
    assert summary.steady_state_output_throughput_tok_s == pytest.approx(20.0)


def test_steady_state_multi_request_window() -> None:
    records = [
        RequestRecord(
            index=0,
            ok=True,
            start_s=0.0,
            end_s=0.4,
            latency_ms=400.0,
            ttft_ms=100.0,
            itl_ms=[100.0, 100.0, 100.0],
            output_tokens=4,
        ),
        RequestRecord(
            index=1,
            ok=True,
            start_s=0.0,
            end_s=0.2,
            latency_ms=200.0,
            ttft_ms=50.0,
            itl_ms=[50.0, 50.0, 50.0],
            output_tokens=4,
        ),
        RequestRecord(index=2, ok=False, error="boom"),
    ]
    summary = summarize(records, wall_time_s=0.4)
    # 窗口：max(首 token)=0.1 -> min(末 token)=0.2；区间内 token 数 1 + 2 = 3
    assert summary.steady_state_duration_s == pytest.approx(0.1)
    assert summary.steady_state_tokens == pytest.approx(3.0)
    assert summary.steady_state_output_throughput_tok_s == pytest.approx(30.0)


def test_steady_state_unavailable_cases() -> None:
    non_stream = RequestRecord(
        index=0,
        ok=True,
        start_s=0.0,
        end_s=0.2,
        latency_ms=200.0,
        ttft_ms=200.0,
        itl_ms=[],
        output_tokens=4,
    )
    single = RequestRecord(
        index=0,
        ok=True,
        start_s=0.0,
        end_s=0.1,
        latency_ms=100.0,
        ttft_ms=100.0,
        itl_ms=[],
        output_tokens=1,
    )
    same_time = [
        RequestRecord(
            index=i,
            ok=True,
            start_s=0.0,
            end_s=0.1,
            latency_ms=100.0,
            ttft_ms=100.0,
            itl_ms=[0.0],
            output_tokens=2,
        )
        for i in range(2)
    ]
    for records in ([non_stream], [single], same_time, []):
        summary = summarize(records, wall_time_s=0.2)
        assert summary.steady_state_output_throughput_tok_s is None
        assert summary.steady_state_duration_s is None
        assert summary.steady_state_tokens is None


def test_prompt_throughput_and_prefix_cache_metrics() -> None:
    requests = [
        RequestRecord(
            index=0,
            ok=True,
            latency_ms=100.0,
            ttft_ms=50.0,
            itl_ms=[10.0, 10.0],
            output_tokens=3,
            input_tokens=100,
            cached_tokens=0,
            cache_phase="cold",
        ),
        RequestRecord(
            index=1,
            ok=True,
            latency_ms=80.0,
            ttft_ms=20.0,
            itl_ms=[10.0, 10.0],
            output_tokens=3,
            input_tokens=100,
            cached_tokens=64,
            cache_phase="warm",
        ),
    ]
    summary = summarize(requests, wall_time_s=2.0)
    assert summary.prompt_throughput_tok_s == pytest.approx(100.0)
    assert summary.kv["prefix_cache_hit_rate"] == pytest.approx(64 / 200)
    assert summary.prefix_cache is not None
    assert summary.prefix_cache["cold_ttft_p50_ms"] == pytest.approx(50.0)
    assert summary.prefix_cache["warm_ttft_p50_ms"] == pytest.approx(20.0)
    assert summary.prefix_cache["cold_ttft_p95_ms"] == pytest.approx(50.0)
    assert summary.prefix_cache["warm_ttft_p95_ms"] == pytest.approx(20.0)
    assert summary.prefix_cache["ttft_speedup"] == pytest.approx(2.5)
    assert summary.prefix_cache["hit_rate"] == pytest.approx(0.32)


def test_enrich_summary_with_stats() -> None:
    requests = [
        RequestRecord(
            index=0,
            ok=True,
            latency_ms=100.0,
            ttft_ms=20.0,
            itl_ms=[10.0],
            output_tokens=2,
            input_tokens=50,
        )
    ]
    summary = summarize(requests, wall_time_s=1.0)
    samples = [
        {
            "t_s": 0.0,
            "kv_total_pages": 100,
            "kv_used_pages": 10,
            "kv_cache_pages": 5,
            "kv_utilization": 0.1,
            "page_size": 16,
            "prefix_cache_hit_rate": 0.0,
            "prefill_tokens_total": 0,
            "prefill_time_ms_total": 0.0,
            "gpu_memory_total_bytes": 24 * 1024**3,
            "gpu_memory_free_bytes": 20 * 1024**3,
            "gpu_memory_used_bytes": 4 * 1024**3,
            "gpu_memory_allocated_bytes": 3 * 1024**3,
            "gpu_memory_reserved_bytes": 4 * 1024**3,
            "gpu_util_percent": 85.0,
        },
        {
            "t_s": 0.5,
            "kv_total_pages": 100,
            "kv_used_pages": 60,
            "kv_cache_pages": 30,
            "kv_utilization": 0.6,
            "page_size": 16,
            "prefix_cache_hit_rate": 0.5,
            "prefill_tokens_total": 1000,
            "prefill_time_ms_total": 200.0,
            "gpu_memory_total_bytes": 24 * 1024**3,
            "gpu_memory_free_bytes": 12 * 1024**3,
            "gpu_memory_used_bytes": 12 * 1024**3,
            "gpu_memory_allocated_bytes": 8 * 1024**3,
            "gpu_memory_reserved_bytes": 10 * 1024**3,
            "gpu_util_percent": 95.0,
        },
    ]
    enriched = enrich_summary_with_stats(summary, samples)
    assert enriched.kv["token_capacity"] == 1600
    assert enriched.kv["used_tokens_peak"] == 960.0
    assert enriched.kv["utilization_peak"] == pytest.approx(0.6)
    assert enriched.kv["utilization_avg"] == pytest.approx(0.35)
    assert enriched.kv["cache_pages_peak"] == 30.0
    assert enriched.kv["prefix_cache_hit_rate"] == pytest.approx(0.5)
    assert enriched.prefill_throughput_tok_s == pytest.approx(5000.0)
    assert enriched.memory["gpu_peak_used_gb"] == pytest.approx(12.0)
    assert enriched.memory["gpu_headroom_gb"] == pytest.approx(12.0)
    assert enriched.memory["gpu_total_memory_gb"] == pytest.approx(24.0)
    assert enriched.memory["torch_peak_allocated_gb"] == pytest.approx(8.0)
    assert enriched.memory["torch_peak_reserved_gb"] == pytest.approx(10.0)
    assert enriched.memory["gpu_utilization_pct_peak"] == pytest.approx(95.0)
    assert enriched.peak_memory_gb == pytest.approx(10.0)
