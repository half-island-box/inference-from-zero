"""P2：调度器统计累加、快照计算与 Prometheus 导出（CPU）。"""

from __future__ import annotations

import pytest
from minisgl.metrics import SchedulerStats, render_prometheus


def test_counters_and_snapshot() -> None:
    stats = SchedulerStats()
    stats.record_request_added()
    stats.record_request_added()
    stats.record_request_finished()
    stats.record_request_aborted()
    stats.record_prefill_admission(prompt_tokens=100, cached_tokens=40)
    # cached_tokens 不超过 prompt_tokens
    stats.record_prefill_admission(prompt_tokens=10, cached_tokens=99)
    stats.record_step(phase="prefill", batch_size=2, num_tokens=16, elapsed_ms=10.0)
    stats.record_step(phase="decode", batch_size=3, num_tokens=3, elapsed_ms=5.0)

    snap = stats.snapshot(
        num_running_reqs=2,
        num_waiting_reqs=1,
        kv_total_pages=100,
        kv_free_pages=70,
        kv_cache_pages=20,
        kv_evictable_pages=15,
        kv_protected_pages=5,
        gpu_memory_allocated_bytes=None,
        gpu_memory_reserved_bytes=1024,
        extra={"page_size": 16, "cache_type": "radix"},
    )

    assert snap["available"] is True
    assert snap["uptime_s"] >= 0
    assert snap["num_running_reqs"] == 2
    assert snap["num_waiting_reqs"] == 1
    assert snap["requests_added_total"] == 2
    assert snap["requests_finished_total"] == 1
    assert snap["requests_aborted_total"] == 1
    assert snap["prompt_tokens_total"] == 110
    assert snap["cache_hit_tokens_total"] == 50
    assert snap["prefix_cache_hit_rate"] == pytest.approx(50 / 110)
    assert snap["steps_total"] == 2
    assert snap["prefill_steps_total"] == 1
    assert snap["decode_steps_total"] == 1
    assert snap["prefill_tokens_total"] == 16
    assert snap["prefill_time_ms_total"] == 10.0
    assert snap["decode_tokens_total"] == 3
    assert snap["last_step_ms"] == 5.0
    assert snap["avg_step_ms"] == pytest.approx(7.5)
    assert snap["max_step_ms"] == 10.0
    assert snap["last_phase"] == "decode"
    assert snap["last_batch_size"] == 3
    assert snap["last_prefill_tokens"] == 0
    assert snap["last_decode_tokens"] == 3
    assert snap["kv_total_pages"] == 100
    assert snap["kv_free_pages"] == 70
    assert snap["kv_used_pages"] == 30
    assert snap["kv_cache_pages"] == 20
    assert snap["kv_evictable_pages"] == 15
    assert snap["kv_protected_pages"] == 5
    assert snap["kv_token_usage"] == pytest.approx(0.3)
    assert snap["gpu_memory_allocated_bytes"] is None
    assert snap["gpu_memory_reserved_bytes"] == 1024
    assert snap["page_size"] == 16
    assert snap["cache_type"] == "radix"


def test_snapshot_zero_guards() -> None:
    snap = SchedulerStats().snapshot(
        num_running_reqs=0,
        num_waiting_reqs=0,
        kv_total_pages=0,
        kv_free_pages=0,
        kv_cache_pages=0,
    )
    assert snap["avg_step_ms"] == 0.0
    assert snap["prefix_cache_hit_rate"] == 0.0
    assert snap["kv_token_usage"] == 0.0
    assert snap["last_phase"] is None


def test_render_prometheus() -> None:
    stats = SchedulerStats()
    stats.record_step(phase="decode", batch_size=1, num_tokens=1, elapsed_ms=2.5)
    snap = stats.snapshot(
        num_running_reqs=3,
        num_waiting_reqs=1,
        kv_total_pages=10,
        kv_free_pages=8,
        kv_cache_pages=1,
        gpu_memory_allocated_bytes=None,
        gpu_memory_reserved_bytes=2048,
    )
    text = render_prometheus(snap)
    assert "# HELP minisgl_num_running_reqs" in text
    assert "# TYPE minisgl_num_running_reqs gauge" in text
    assert "minisgl_num_running_reqs 3" in text
    assert "minisgl_kv_used_pages 2" in text
    assert "minisgl_kv_token_usage 0.2" in text
    assert "minisgl_last_step_ms 2.5\n" in text
    assert "minisgl_gpu_memory_reserved_bytes 2048" in text
    # None 字段跳过
    assert "minisgl_gpu_memory_allocated_bytes" not in text

    assert render_prometheus(None) == "# no scheduler stats available\n"
    assert render_prometheus({"available": False}) == "# no scheduler stats available\n"
