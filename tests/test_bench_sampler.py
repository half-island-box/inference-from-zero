"""P2：压测期间的服务端/GPU 采样器（CPU，无 GPU 自动降级）。"""

from __future__ import annotations

import time

import pytest
from fake_openai_server import fake_openai_server

from tools.benchkit.sampler import (
    StatsSampler,
    fetch_server_stats,
    parse_nvidia_smi_csv,
    peak_memory_gb,
)


def test_parse_nvidia_smi_csv() -> None:
    parsed = parse_nvidia_smi_csv("12, 345, 24576, 20000, 120.5\n")
    assert parsed == {
        "gpu_util_percent": 12.0,
        "gpu_mem_used_mb": 345.0,
        "gpu_mem_total_mb": 24576.0,
        "gpu_mem_free_mb": 20000.0,
        "gpu_power_w": 120.5,
    }
    partial = parse_nvidia_smi_csv("\n10, [N/A], 100, [N/A], N/A\n")
    assert partial == {"gpu_util_percent": 10.0, "gpu_mem_total_mb": 100.0}
    assert parse_nvidia_smi_csv("") == {}


def test_peak_memory_gb() -> None:
    assert peak_memory_gb([]) is None
    assert peak_memory_gb([{"t_s": 0.0}]) is None
    samples = [
        {"gpu_memory_reserved_bytes": 2 * 1024**3},
        {"gpu_memory_allocated_bytes": 1 * 1024**3},
        {"gpu_mem_used_mb": 512.0},
    ]
    # 每个样本取最高优先级字段，再跨样本取最大值
    assert peak_memory_gb(samples) == pytest.approx(2.0)
    assert peak_memory_gb([{"gpu_mem_used_mb": 512.0}]) == pytest.approx(0.5)
    assert peak_memory_gb([{"gpu_memory_allocated_bytes": 3 * 1024**3}]) == pytest.approx(3.0)


def test_fetch_server_stats() -> None:
    with fake_openai_server(stats={"num_running_reqs": 3, "kv_used_pages": 5}) as server:
        stats = fetch_server_stats(server.base_url)
    assert stats is not None
    assert stats["available"] is True
    assert stats["num_running_reqs"] == 3
    assert stats["kv_used_pages"] == 5

    with fake_openai_server(stats=None) as server:
        assert fetch_server_stats(server.base_url) is None


def test_stats_sampler_collects_and_merges() -> None:
    calls = {"server": 0, "gpu": 0}

    def fetcher(url: str, timeout: float):
        calls["server"] += 1
        return {"available": True, "num_running_reqs": 3, "kv_used_pages": 7}

    def gpu_sampler():
        calls["gpu"] += 1
        return {"gpu_util_percent": 55.0}

    sampler = StatsSampler(
        "http://unused", interval_s=0.02, server_fetcher=fetcher, gpu_sampler=gpu_sampler
    )
    sampler.start()
    time.sleep(0.08)
    samples = sampler.stop()

    assert len(samples) >= 2
    assert calls["server"] == calls["gpu"] >= len(samples)
    first = samples[0]
    assert first["available"] is True
    assert first["num_running_reqs"] == 3
    assert first["gpu_util_percent"] == 55.0
    assert first["t_s"] >= 0
    assert first["sampled_at"] > 0
    # 重复 stop 不报错且结果稳定
    assert sampler.stop() == samples


def test_stats_sampler_skips_empty_samples() -> None:
    sampler = StatsSampler(
        "http://unused",
        interval_s=0.02,
        server_fetcher=lambda url, timeout: None,
        gpu_sampler=lambda: {},
    )
    sampler.start()
    time.sleep(0.04)
    assert sampler.stop() == []
