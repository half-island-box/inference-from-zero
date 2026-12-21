"""压测期间采集服务端 /stats 与本地 GPU 资源（纯标准库，缺 GPU 时自动降级）。"""

from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.request
from typing import Any, Callable

_NVIDIA_QUERY = "utilization.gpu,memory.used,memory.total,memory.free,power.draw"


def fetch_server_stats(base_url: str, timeout_s: float = 1.0) -> dict[str, Any] | None:
    url = base_url.rstrip("/") + "/stats"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not data.get("available", True):
        return None
    return data


def parse_nvidia_smi_csv(text: str) -> dict[str, float]:
    """解析 `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw`。"""
    line = next((item.strip() for item in text.splitlines() if item.strip()), "")
    if not line:
        return {}
    parts = [part.strip() for part in line.split(",")]
    keys = (
        "gpu_util_percent",
        "gpu_mem_used_mb",
        "gpu_mem_total_mb",
        "gpu_mem_free_mb",
        "gpu_power_w",
    )
    result: dict[str, float] = {}
    for key, raw in zip(keys, parts):
        try:
            result[key] = float(raw)
        except ValueError:
            continue
    return result


def _sample_with_nvml() -> dict[str, float]:
    import pynvml  # type: ignore[import-not-found]

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    result: dict[str, float] = {
        "gpu_util_percent": float(util.gpu),
        "gpu_mem_used_mb": mem.used / (1024 * 1024),
        "gpu_mem_total_mb": mem.total / (1024 * 1024),
        "gpu_mem_free_mb": mem.free / (1024 * 1024),
    }
    try:
        result["gpu_power_w"] = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
    except Exception:
        pass
    return result


def _sample_with_nvidia_smi() -> dict[str, float]:
    proc = subprocess.run(
        ["nvidia-smi", f"--query-gpu={_NVIDIA_QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=1.0,
        check=True,
    )
    return parse_nvidia_smi_csv(proc.stdout)


def sample_gpu_resources() -> dict[str, float]:
    try:
        return _sample_with_nvml()
    except Exception:
        pass
    try:
        return _sample_with_nvidia_smi()
    except Exception:
        return {}


def peak_memory_gb(samples: list[dict[str, Any]]) -> float | None:
    """优先用服务端 torch 显存（reserved/allocated），否则回退外部 GPU 已用显存。"""
    peak: float | None = None
    for sample in samples:
        value: float | None = None
        reserved = sample.get("gpu_memory_reserved_bytes")
        allocated = sample.get("gpu_memory_allocated_bytes")
        mem_used_mb = sample.get("gpu_mem_used_mb")
        if isinstance(reserved, (int, float)) and reserved > 0:
            value = reserved / (1024**3)
        elif isinstance(allocated, (int, float)) and allocated > 0:
            value = allocated / (1024**3)
        elif isinstance(mem_used_mb, (int, float)) and mem_used_mb > 0:
            value = mem_used_mb / 1024.0
        if value is not None and (peak is None or value > peak):
            peak = value
    return peak


class StatsSampler:
    """后台线程：定时拉取 /stats 并采样本地 GPU 资源。"""

    def __init__(
        self,
        base_url: str,
        *,
        interval_s: float = 0.2,
        timeout_s: float = 1.0,
        server_fetcher: Callable[[str, float], dict[str, Any] | None] = fetch_server_stats,
        gpu_sampler: Callable[[], dict[str, float]] | None = sample_gpu_resources,
    ) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be > 0")
        self.base_url = base_url
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self.server_fetcher = server_fetcher
        self.gpu_sampler = gpu_sampler
        self.samples: list[dict[str, Any]] = []
        self.started_at: float = 0.0
        self._start_mono = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> None:
        try:
            server = self.server_fetcher(self.base_url, self.timeout_s)
        except Exception:
            server = None
        try:
            gpu = self.gpu_sampler() if self.gpu_sampler is not None else {}
        except Exception:
            gpu = {}
        entry: dict[str, Any] = {}
        if server:
            entry.update(server)
        if gpu:
            entry.update(gpu)
        if not entry:
            return
        entry["t_s"] = time.perf_counter() - self._start_mono
        entry["sampled_at"] = time.time()
        self.samples.append(entry)

    def _run(self) -> None:
        self._sample_once()
        while not self._stop.wait(self.interval_s):
            self._sample_once()

    def start(self) -> None:
        if self._thread is not None:
            return
        self.samples = []
        self.started_at = time.time()
        self._start_mono = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="bench-stats-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, Any]]:
        thread = self._thread
        if thread is not None:
            self._stop.set()
            thread.join(timeout=max(self.timeout_s + 1.0, 2.0))
            self._thread = None
        return list(self.samples)
