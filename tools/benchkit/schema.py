"""压测结果的数据协议：RequestRecord / MetricSummary / RunRecord。"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

SCHEMA_VERSION = 2


@dataclass
class RequestRecord:
    """单个请求的客户端观测记录。时间相对本轮压测起点，单位秒。"""

    index: int
    ok: bool
    start_s: float = 0.0
    end_s: float = 0.0
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    itl_ms: list[float] = field(default_factory=list)
    output_tokens: int = 0
    input_tokens: int = 0
    finish_reason: str | None = None
    error: str | None = None
    cached_tokens: int = 0
    cache_phase: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RequestRecord:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class BenchOutput:
    requests: list[RequestRecord]
    wall_time_s: float


@dataclass
class MetricSummary:
    """一轮压测的汇总指标。"""

    ok: int = 0
    failed: int = 0
    total: int = 0
    wall_time_s: float = 0.0
    ttft_ms: dict[str, float] = field(default_factory=dict)
    itl_ms: dict[str, float] = field(default_factory=dict)
    tpot_ms: dict[str, float] = field(default_factory=dict)
    e2el_ms: dict[str, float] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    output_throughput_tok_s: float = 0.0
    total_throughput_tok_s: float = 0.0
    request_throughput_rps: float = 0.0
    goodput: dict[str, Any] | None = None
    peak_memory_gb: float | None = None
    steady_state_output_throughput_tok_s: float | None = None
    steady_state_duration_s: float | None = None
    steady_state_tokens: float | None = None
    prompt_throughput_tok_s: float = 0.0
    prefill_throughput_tok_s: float | None = None
    kv: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    prefix_cache: dict[str, Any] | None = None
    one_batch: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetricSummary:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class RunMeta:
    run_id: str
    created_at: str
    label: str = "serving"
    mode: str = "serving"
    model: str = ""
    git_commit: str = "unknown"
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    source: str = "bench_store"
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunMeta:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class RunRecord:
    meta: RunMeta
    config: dict[str, Any] = field(default_factory=dict)
    summary: MetricSummary = field(default_factory=MetricSummary)
    requests: list[RequestRecord] = field(default_factory=list)
    server_stats: list[dict[str, Any]] = field(default_factory=list)
    correctness: dict[str, Any] | None = None
    experiment_id: str | None = None
    case_id: str | None = None
    workload: dict[str, Any] = field(default_factory=dict)
    engine: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    repeat_index: int = 0
    repeat_count: int = 1
    variance_warnings: list[str] = field(default_factory=list)
    correctness_outputs: list[dict[str, Any]] = field(default_factory=list)
    optimization: dict[str, Any] | None = None
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.meta.run_id,
            "experiment_id": self.experiment_id,
            "case_id": self.case_id,
            "meta": self.meta.to_dict(),
            "config": self.config,
            "workload": self.workload,
            "engine": self.engine,
            "environment": self.environment,
            "summary": self.summary.to_dict(),
            "requests": [req.to_dict() for req in self.requests],
            "server_stats": self.server_stats,
            "correctness": self.correctness,
            "repeat_index": self.repeat_index,
            "repeat_count": self.repeat_count,
            "variance_warnings": list(self.variance_warnings),
            "correctness_outputs": list(self.correctness_outputs),
            "optimization": self.optimization,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunRecord:
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {version!r}, expected {SCHEMA_VERSION}")
        return cls(
            schema_version=SCHEMA_VERSION,
            meta=RunMeta.from_dict(data.get("meta") or {}),
            config=dict(data.get("config") or {}),
            summary=MetricSummary.from_dict(data.get("summary") or {}),
            requests=[RequestRecord.from_dict(item) for item in data.get("requests") or []],
            server_stats=list(data.get("server_stats") or []),
            correctness=data.get("correctness"),
            experiment_id=data.get("experiment_id"),
            case_id=data.get("case_id"),
            workload=dict(data.get("workload") or {}),
            engine=dict(data.get("engine") or {}),
            environment=dict(data.get("environment") or {}),
            repeat_index=int(data.get("repeat_index", 0) or 0),
            repeat_count=int(data.get("repeat_count", 1) or 1),
            variance_warnings=[str(item) for item in data.get("variance_warnings") or []],
            correctness_outputs=list(data.get("correctness_outputs") or []),
            optimization=(
                dict(data["optimization"])
                if isinstance(data.get("optimization"), Mapping)
                else None
            ),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> RunRecord:
        return cls.from_dict(json.loads(text))


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower())
    return cleaned.strip("-") or "run"


def make_run_id(
    created_at: datetime,
    label: str,
    commit: str = "unknown",
    params: Mapping[str, Any] | None = None,
) -> str:
    """生成 run_id：UTC 时间 + 短 commit + label + 关键参数。"""
    stamp = created_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_commit = _slug(commit.split()[0] if commit else "unknown")[:12]
    parts = [stamp, short_commit, _slug(label)]
    for key, value in (params or {}).items():
        parts.append(f"{_slug(str(key))}{_slug(str(value))}")
    return "-".join(parts)
