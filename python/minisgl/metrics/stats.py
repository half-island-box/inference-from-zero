"""调度器统计（P2）：进程内计数器 + 可序列化快照 + Prometheus 导出。

只记录低开销的整数与累加量，快照按需生成，不持有请求级历史。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

# (Prometheus 指标名, 类型, 说明, 快照字段)
_PROM_METRICS: tuple[tuple[str, str, str, str], ...] = (
    ("minisgl_stats_timestamp_seconds", "gauge", "Unix timestamp of stats snapshot", "timestamp"),
    ("minisgl_uptime_seconds", "gauge", "Scheduler uptime in seconds", "uptime_s"),
    ("minisgl_num_running_reqs", "gauge", "Number of running decode requests", "num_running_reqs"),
    ("minisgl_num_waiting_reqs", "gauge", "Number of pending prefill requests", "num_waiting_reqs"),
    ("minisgl_requests_added_total", "counter", "Total admitted requests", "requests_added_total"),
    (
        "minisgl_requests_finished_total",
        "counter",
        "Total normally finished requests",
        "requests_finished_total",
    ),
    (
        "minisgl_requests_aborted_total",
        "counter",
        "Total aborted requests",
        "requests_aborted_total",
    ),
    ("minisgl_steps_total", "counter", "Total scheduler steps", "steps_total"),
    (
        "minisgl_prefill_steps_total",
        "counter",
        "Total prefill scheduler steps",
        "prefill_steps_total",
    ),
    ("minisgl_decode_steps_total", "counter", "Total decode scheduler steps", "decode_steps_total"),
    (
        "minisgl_prefill_tokens_total",
        "counter",
        "Total tokens processed in prefill steps",
        "prefill_tokens_total",
    ),
    (
        "minisgl_prefill_time_ms_total",
        "counter",
        "Total prefill step time in ms",
        "prefill_time_ms_total",
    ),
    (
        "minisgl_decode_tokens_total",
        "counter",
        "Total tokens processed in decode steps",
        "decode_tokens_total",
    ),
    ("minisgl_last_step_ms", "gauge", "Last scheduler step latency in ms", "last_step_ms"),
    ("minisgl_avg_step_ms", "gauge", "Average scheduler step latency in ms", "avg_step_ms"),
    ("minisgl_max_step_ms", "gauge", "Max scheduler step latency in ms", "max_step_ms"),
    ("minisgl_last_batch_size", "gauge", "Batch size of last step", "last_batch_size"),
    ("minisgl_kv_total_pages", "gauge", "Total KV pages", "kv_total_pages"),
    ("minisgl_kv_free_pages", "gauge", "Free KV pages", "kv_free_pages"),
    ("minisgl_kv_used_pages", "gauge", "Used KV pages (total - free)", "kv_used_pages"),
    ("minisgl_kv_cache_pages", "gauge", "Pages held by prefix cache", "kv_cache_pages"),
    ("minisgl_kv_token_usage", "gauge", "Used KV pages ratio", "kv_token_usage"),
    (
        "minisgl_prompt_tokens_total",
        "counter",
        "Total prompt tokens admitted to prefill",
        "prompt_tokens_total",
    ),
    (
        "minisgl_cache_hit_tokens_total",
        "counter",
        "Total prompt tokens matched by prefix cache",
        "cache_hit_tokens_total",
    ),
    (
        "minisgl_prefix_cache_hit_rate",
        "gauge",
        "Prefix cache hit ratio over admitted prompt tokens",
        "prefix_cache_hit_rate",
    ),
    (
        "minisgl_gpu_memory_allocated_bytes",
        "gauge",
        "Torch CUDA allocated memory bytes",
        "gpu_memory_allocated_bytes",
    ),
    (
        "minisgl_gpu_memory_reserved_bytes",
        "gauge",
        "Torch CUDA reserved memory bytes",
        "gpu_memory_reserved_bytes",
    ),
)


@dataclass
class SchedulerStats:
    created_at: float = field(default_factory=time.time)
    requests_added: int = 0
    requests_finished: int = 0
    requests_aborted: int = 0
    prompt_tokens_total: int = 0
    cache_hit_tokens_total: int = 0
    steps_total: int = 0
    prefill_steps: int = 0
    decode_steps: int = 0
    prefill_tokens_total: int = 0
    prefill_time_ms_total: float = 0.0
    decode_tokens_total: int = 0
    step_time_ms_sum: float = 0.0
    step_time_ms_max: float = 0.0
    last_step_ms: float = 0.0
    last_phase: str | None = None
    last_batch_size: int = 0
    last_prefill_tokens: int = 0
    last_decode_tokens: int = 0

    def record_request_added(self) -> None:
        self.requests_added += 1

    def record_request_finished(self) -> None:
        self.requests_finished += 1

    def record_request_aborted(self) -> None:
        self.requests_aborted += 1

    def record_prefill_admission(self, *, prompt_tokens: int, cached_tokens: int) -> None:
        self.prompt_tokens_total += prompt_tokens
        self.cache_hit_tokens_total += max(0, min(cached_tokens, prompt_tokens))

    def record_step(
        self, *, phase: str, batch_size: int, num_tokens: int, elapsed_ms: float
    ) -> None:
        self.steps_total += 1
        if phase == "prefill":
            self.prefill_steps += 1
            self.prefill_tokens_total += num_tokens
            self.prefill_time_ms_total += elapsed_ms
            self.last_prefill_tokens = num_tokens
            self.last_decode_tokens = 0
        else:
            self.decode_steps += 1
            self.decode_tokens_total += num_tokens
            self.last_decode_tokens = num_tokens
            self.last_prefill_tokens = 0
        self.last_step_ms = elapsed_ms
        self.step_time_ms_sum += elapsed_ms
        self.step_time_ms_max = max(self.step_time_ms_max, elapsed_ms)
        self.last_phase = phase
        self.last_batch_size = batch_size

    def snapshot(
        self,
        *,
        num_running_reqs: int,
        num_waiting_reqs: int,
        kv_total_pages: int,
        kv_free_pages: int,
        kv_cache_pages: int,
        kv_evictable_pages: int = 0,
        kv_protected_pages: int = 0,
        gpu_memory_allocated_bytes: int | None = None,
        gpu_memory_reserved_bytes: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        total_pages = max(int(kv_total_pages), 0)
        free_pages = max(int(kv_free_pages), 0)
        used_pages = max(total_pages - free_pages, 0)
        avg_step_ms = self.step_time_ms_sum / self.steps_total if self.steps_total else 0.0
        hit_rate = (
            self.cache_hit_tokens_total / self.prompt_tokens_total
            if self.prompt_tokens_total > 0
            else 0.0
        )
        data: dict[str, Any] = {
            "available": True,
            "timestamp": now,
            "uptime_s": max(now - self.created_at, 0.0),
            "num_running_reqs": int(num_running_reqs),
            "num_waiting_reqs": int(num_waiting_reqs),
            "requests_added_total": self.requests_added,
            "requests_finished_total": self.requests_finished,
            "requests_aborted_total": self.requests_aborted,
            "steps_total": self.steps_total,
            "prefill_steps_total": self.prefill_steps,
            "decode_steps_total": self.decode_steps,
            "prefill_tokens_total": self.prefill_tokens_total,
            "prefill_time_ms_total": self.prefill_time_ms_total,
            "decode_tokens_total": self.decode_tokens_total,
            "last_step_ms": self.last_step_ms,
            "avg_step_ms": avg_step_ms,
            "max_step_ms": self.step_time_ms_max,
            "last_phase": self.last_phase,
            "last_batch_size": self.last_batch_size,
            "last_prefill_tokens": self.last_prefill_tokens,
            "last_decode_tokens": self.last_decode_tokens,
            "kv_total_pages": total_pages,
            "kv_free_pages": free_pages,
            "kv_used_pages": used_pages,
            "kv_cache_pages": int(kv_cache_pages),
            "kv_evictable_pages": int(kv_evictable_pages),
            "kv_protected_pages": int(kv_protected_pages),
            "kv_token_usage": used_pages / total_pages if total_pages > 0 else 0.0,
            "prompt_tokens_total": self.prompt_tokens_total,
            "cache_hit_tokens_total": self.cache_hit_tokens_total,
            "prefix_cache_hit_rate": hit_rate,
            "gpu_memory_allocated_bytes": gpu_memory_allocated_bytes,
            "gpu_memory_reserved_bytes": gpu_memory_reserved_bytes,
        }
        if extra:
            data.update(extra)
        return data


def _fmt_number(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text or "0"


def render_prometheus(snapshot: dict[str, Any] | None) -> str:
    if not snapshot or not snapshot.get("available", True):
        return "# no scheduler stats available\n"
    lines: list[str] = []
    for name, metric_type, help_text, key in _PROM_METRICS:
        value = snapshot.get(key)
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {metric_type}")
        lines.append(f"{name} {_fmt_number(value)}")
    return "\n".join(lines) + ("\n" if lines else "")
