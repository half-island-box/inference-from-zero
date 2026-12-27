"""重复实验聚合：对同一 case 的多次 RunRecord 计算 median/mean/min/max/std/cv。"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from tools.benchkit.schema import MetricSummary, RunRecord

VARIANCE_CV_THRESHOLD = 0.10
_VARIANCE_METRICS = (
    "ttft_ms.p50",
    "ttft_ms.p95",
    "ttft_ms.p99",
    "itl_ms.p50",
    "itl_ms.p99",
    "tpot_ms.p50",
    "e2el_ms.p50",
    "output_throughput_tok_s",
    "request_throughput_rps",
    "steady_state_output_throughput_tok_s",
)


@dataclass(frozen=True)
class StatSummary:
    n: int
    median: float
    mean: float
    min: float
    max: float
    std: float
    cv: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "median": self.median,
            "mean": self.mean,
            "min": self.min,
            "max": self.max,
            "std": self.std,
            "cv": self.cv,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StatSummary:
        return cls(
            n=int(data.get("n", 0)),
            median=float(data.get("median", 0.0)),
            mean=float(data.get("mean", 0.0)),
            min=float(data.get("min", 0.0)),
            max=float(data.get("max", 0.0)),
            std=float(data.get("std", 0.0)),
            cv=float(data.get("cv", 0.0)),
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def summarize_values(values: Iterable[Any]) -> StatSummary | None:
    numeric = [
        float(value) for value in values if _is_number(value) and math.isfinite(float(value))
    ]
    if not numeric:
        return None
    mean = statistics.fmean(numeric)
    median = statistics.median(numeric)
    std = statistics.stdev(numeric) if len(numeric) > 1 else 0.0
    cv = std / abs(mean) if mean else 0.0
    return StatSummary(
        n=len(numeric),
        median=float(median),
        mean=float(mean),
        min=float(min(numeric)),
        max=float(max(numeric)),
        std=float(std),
        cv=float(cv),
    )


def _flatten_numeric(data: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in (data or {}).items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            result.update(_flatten_numeric(value, path))
        elif _is_number(value) and math.isfinite(float(value)):
            result[path] = float(value)
    return result


def flatten_summary(summary: MetricSummary) -> dict[str, float]:
    return _flatten_numeric(dataclasses.asdict(summary))


def _merge_median_dict(dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted({key for item in dicts for key in item})
    result: dict[str, Any] = {}
    for key in keys:
        present = [item[key] for item in dicts if key in item]
        non_none = [value for value in present if value is not None]
        if not non_none:
            result[key] = None
        elif all(isinstance(value, Mapping) for value in non_none):
            result[key] = _merge_median_dict(non_none)
        elif all(_is_number(value) for value in non_none):
            stat = summarize_values(non_none)
            assert stat is not None
            if all(isinstance(value, int) for value in non_none):
                result[key] = int(round(stat.median))
            else:
                result[key] = float(stat.median)
        else:
            result[key] = non_none[0]
    return result


@dataclass
class RepeatAggregate:
    experiment_id: str | None
    case_id: str | None
    run_ids: list[str] = field(default_factory=list)
    repeat_count: int = 0
    successful_runs: int = 0
    failed_runs: int = 0
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    variance_warnings: list[str] = field(default_factory=list)
    correctness: dict[str, Any] | None = None

    @property
    def median_summary(self) -> MetricSummary:
        return MetricSummary.from_dict(self.summary)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "case_id": self.case_id,
            "run_ids": list(self.run_ids),
            "repeat_count": self.repeat_count,
            "successful_runs": self.successful_runs,
            "failed_runs": self.failed_runs,
            "metrics": self.metrics,
            "summary": self.summary,
            "variance_warnings": list(self.variance_warnings),
            "correctness": self.correctness,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RepeatAggregate:
        return cls(
            experiment_id=data.get("experiment_id"),
            case_id=data.get("case_id"),
            run_ids=[str(item) for item in data.get("run_ids") or []],
            repeat_count=int(data.get("repeat_count", 0)),
            successful_runs=int(data.get("successful_runs", 0)),
            failed_runs=int(data.get("failed_runs", 0)),
            metrics={
                str(key): dict(value)
                for key, value in (data.get("metrics") or {}).items()
                if isinstance(value, Mapping)
            },
            summary=dict(data.get("summary") or {}),
            variance_warnings=[str(item) for item in data.get("variance_warnings") or []],
            correctness=data.get("correctness"),
        )


def _merge_correctness(records: Sequence[RunRecord]) -> dict[str, Any] | None:
    present = [record.correctness for record in records if isinstance(record.correctness, Mapping)]
    if not present:
        return None
    passed = True
    for item in present:
        if "passed" in item:
            passed = passed and bool(item["passed"])
        elif "comparable" in item:
            passed = passed and bool(
                item.get("comparable")
                and item.get("matched") == item.get("total")
                and not item.get("missing_in_baseline")
                and not item.get("missing_in_candidate")
            )
    return {
        "passed": passed,
        "runs_checked": len(present),
        "repeat_count": len(records),
        "details": present,
    }


def aggregate_case(
    records: Sequence[RunRecord],
    *,
    cv_threshold: float = VARIANCE_CV_THRESHOLD,
) -> RepeatAggregate:
    if not records:
        raise ValueError("records must not be empty")
    ordered = sorted(
        records,
        key=lambda record: (record.repeat_index, record.meta.created_at, record.meta.run_id),
    )
    first = ordered[0]
    flat = [flatten_summary(record.summary) for record in ordered]
    metrics: dict[str, dict[str, float]] = {}
    for key in sorted({k for item in flat for k in item}):
        stat = summarize_values(item[key] for item in flat if key in item)
        if stat is not None:
            metrics[key] = stat.to_dict()
    warnings: list[str] = []
    for key in _VARIANCE_METRICS:
        stat = metrics.get(key)
        if stat and stat.get("n", 0) >= 2 and stat.get("cv", 0.0) > cv_threshold:
            warnings.append(f"{key} cv={stat['cv'] * 100:.1f}%")
    summary = _merge_median_dict([record.summary.to_dict() for record in ordered])
    successful = sum(1 for record in ordered if record.summary.failed == 0)
    return RepeatAggregate(
        experiment_id=first.experiment_id,
        case_id=first.case_id or first.meta.run_id,
        run_ids=[record.meta.run_id for record in ordered],
        repeat_count=len(ordered),
        successful_runs=successful,
        failed_runs=len(ordered) - successful,
        metrics=metrics,
        summary=summary,
        variance_warnings=warnings,
        correctness=_merge_correctness(ordered),
    )


def aggregate_to_record(aggregate: RepeatAggregate, records: Sequence[RunRecord]) -> RunRecord:
    """生成用于 Compare 的中位数合成 RunRecord（run_id 带 aggregate 前缀）。"""
    if not records:
        raise ValueError("records must not be empty")
    first = sorted(
        records,
        key=lambda record: (record.repeat_index, record.meta.created_at, record.meta.run_id),
    )[0]
    outputs: list[dict[str, Any]] = []
    for record in records:
        if record.correctness_outputs:
            outputs = list(record.correctness_outputs)
            break
    run_id = f"aggregate:{aggregate.experiment_id or 'adhoc'}:{aggregate.case_id or 'case'}"
    meta = dataclasses.replace(first.meta, run_id=run_id, source="bench_store", source_path=None)
    return RunRecord(
        meta=meta,
        config=dict(first.config),
        summary=MetricSummary.from_dict(aggregate.summary),
        requests=[],
        server_stats=[],
        correctness=aggregate.correctness,
        experiment_id=aggregate.experiment_id,
        case_id=aggregate.case_id,
        workload=dict(first.workload),
        engine=dict(first.engine),
        environment=dict(first.environment),
        repeat_index=0,
        repeat_count=aggregate.repeat_count,
        variance_warnings=list(aggregate.variance_warnings),
        correctness_outputs=outputs,
        optimization=dict(first.optimization) if first.optimization else None,
    )


def _safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    return cleaned.strip("-") or "case"


def aggregate_path(root: str | Path, experiment_id: str | None, case_id: str | None) -> Path:
    base = Path(root) / "aggregates" / _safe_filename(experiment_id or "adhoc")
    return base / f"{_safe_filename(case_id or 'case')}.json"


def write_aggregate(
    root: str | Path,
    aggregate: RepeatAggregate,
) -> Path:
    path = aggregate_path(root, aggregate.experiment_id, aggregate.case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(aggregate.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def scan_aggregates(root: str | Path) -> list[RepeatAggregate]:
    base = Path(root) / "aggregates"
    if not base.exists():
        return []
    result: list[RepeatAggregate] = []
    for path in sorted(base.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, Mapping):
            result.append(RepeatAggregate.from_dict(data))
    return result


def _fmt(value: Any, digits: int = 2) -> str:
    if not _is_number(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def format_aggregate_summary(aggregate: RepeatAggregate) -> str:
    metrics = aggregate.metrics

    def med(key: str) -> float | None:
        item = metrics.get(key)
        return float(item["median"]) if item else None

    def cv(key: str) -> float | None:
        item = metrics.get(key)
        return float(item["cv"]) if item else None

    ttft = med("ttft_ms.p95")
    tput = med("output_throughput_tok_s")
    parts = [
        f"[aggregate] case={aggregate.case_id} n={aggregate.repeat_count}",
        f"success={aggregate.successful_runs} failed={aggregate.failed_runs}",
        f"TTFT p95={_fmt(ttft)}ms",
        f"output_tput={_fmt(tput)} tok/s",
    ]
    ttft_cv = cv("ttft_ms.p95")
    if ttft_cv is not None:
        parts.append(f"ttft_cv={ttft_cv * 100:.1f}%")
    if aggregate.variance_warnings:
        parts.append("variance_warnings=" + ";".join(aggregate.variance_warnings))
    return " ".join(parts)
