"""基线对比与回归判定（P3）：指标 delta、方向性回归阈值与退出码。"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from tools.benchkit.schema import MetricSummary, RunRecord

if TYPE_CHECKING:
    from tools.benchkit.store import RunStore

# 这些配置只影响运行位置/输出路径，不参与基线匹配
VOLATILE_CONFIG_KEYS = frozenset({"base_url", "server_log", "repeat_index"})
_SERVER_VOLATILE_KEYS = frozenset({"host", "port", "startup_timeout", "silent_output", "log_level"})


@dataclass(frozen=True)
class RegressionThresholds:
    """回归阈值（比例，0.1 表示 10%）。"""

    latency_pct: float = 0.10
    throughput_pct: float = 0.10


@dataclass(frozen=True)
class MetricSpec:
    name: str
    kind: str  # latency / throughput / failure / info
    direction: str  # lower / higher
    getter: Callable[[MetricSummary], float | None]


def _pct_metric(field_name: str, percentile: str) -> Callable[[MetricSummary], float | None]:
    def getter(summary: MetricSummary) -> float | None:
        values = getattr(summary, field_name)
        return float(values[percentile]) if percentile in values else None

    return getter


def _scalar_metric(field_name: str) -> Callable[[MetricSummary], float | None]:
    def getter(summary: MetricSummary) -> float | None:
        value = getattr(summary, field_name)
        return float(value) if value is not None else None

    return getter


def _goodput_rps(summary: MetricSummary) -> float | None:
    if not summary.goodput:
        return None
    value = summary.goodput.get("request_goodput_rps")
    return float(value) if value is not None else None


METRIC_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("ttft_p50_ms", "latency", "lower", _pct_metric("ttft_ms", "p50")),
    MetricSpec("ttft_p99_ms", "latency", "lower", _pct_metric("ttft_ms", "p99")),
    MetricSpec("itl_p50_ms", "latency", "lower", _pct_metric("itl_ms", "p50")),
    MetricSpec("itl_p99_ms", "latency", "lower", _pct_metric("itl_ms", "p99")),
    MetricSpec("tpot_p50_ms", "latency", "lower", _pct_metric("tpot_ms", "p50")),
    MetricSpec("e2el_p50_ms", "latency", "lower", _pct_metric("e2el_ms", "p50")),
    MetricSpec("e2el_p99_ms", "latency", "lower", _pct_metric("e2el_ms", "p99")),
    MetricSpec(
        "output_throughput_tok_s",
        "throughput",
        "higher",
        _scalar_metric("output_throughput_tok_s"),
    ),
    MetricSpec(
        "total_throughput_tok_s",
        "throughput",
        "higher",
        _scalar_metric("total_throughput_tok_s"),
    ),
    MetricSpec(
        "request_throughput_rps",
        "throughput",
        "higher",
        _scalar_metric("request_throughput_rps"),
    ),
    MetricSpec(
        "steady_state_output_throughput_tok_s",
        "throughput",
        "higher",
        _scalar_metric("steady_state_output_throughput_tok_s"),
    ),
    MetricSpec("goodput_request_goodput_rps", "throughput", "higher", _goodput_rps),
    MetricSpec(
        "failed",
        "failure",
        "lower",
        lambda summary: float(summary.failed),
    ),
    MetricSpec("peak_memory_gb", "info", "lower", _scalar_metric("peak_memory_gb")),
)


@dataclass
class MetricComparison:
    name: str
    kind: str
    direction: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    delta_pct: float | None
    regressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "direction": self.direction,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "delta": self.delta,
            "delta_pct": self.delta_pct,
            "regressed": self.regressed,
        }


@dataclass
class CompareResult:
    baseline_run_id: str
    candidate_run_id: str
    compatible: bool = True
    incompatibilities: list[str] = field(default_factory=list)
    metrics: list[MetricComparison] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)
    config_diff: dict[str, dict[str, Any]] = field(default_factory=dict)
    thresholds: RegressionThresholds = field(default_factory=RegressionThresholds)

    @property
    def passed(self) -> bool:
        return self.compatible and not self.regressions

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "passed": self.passed,
            "compatible": self.compatible,
            "incompatibilities": self.incompatibilities,
            "regressions": self.regressions,
            "thresholds": {
                "latency_pct": self.thresholds.latency_pct,
                "throughput_pct": self.thresholds.throughput_pct,
            },
            "config_diff": self.config_diff,
            "metrics": [metric.to_dict() for metric in self.metrics],
        }


def config_diff(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    exclude: frozenset[str] = VOLATILE_CONFIG_KEYS,
) -> dict[str, dict[str, Any]]:
    keys = (set(baseline) | set(candidate)) - set(exclude)
    diff: dict[str, dict[str, Any]] = {}
    for key in sorted(keys):
        base_value = baseline.get(key)
        cand_value = candidate.get(key)
        if base_value != cand_value:
            diff[key] = {"baseline": base_value, "candidate": cand_value}
    return diff


def config_signature(config: dict[str, Any], *, exclude: frozenset[str] = frozenset()) -> str:
    excluded = VOLATILE_CONFIG_KEYS | exclude
    filtered = {key: value for key, value in config.items() if key not in excluded}
    if isinstance(filtered.get("server"), dict):
        filtered = dict(filtered)
        filtered["server"] = {
            key: value
            for key, value in filtered["server"].items()
            if key not in _SERVER_VOLATILE_KEYS
        }
    return json.dumps(filtered, sort_keys=True, ensure_ascii=False, default=str)


def _is_regressed(
    spec: MetricSpec,
    baseline: float | None,
    candidate: float | None,
    thresholds: RegressionThresholds,
) -> bool:
    if baseline is None or candidate is None:
        return False
    if spec.kind == "failure":
        return candidate > baseline
    if baseline <= 0:
        return False
    if spec.kind == "latency":
        return candidate > baseline * (1.0 + thresholds.latency_pct)
    if spec.kind == "throughput":
        return candidate < baseline * (1.0 - thresholds.throughput_pct)
    return False


def compare_runs(
    baseline: RunRecord,
    candidate: RunRecord,
    thresholds: RegressionThresholds | None = None,
) -> CompareResult:
    thresholds = thresholds or RegressionThresholds()
    result = CompareResult(
        baseline_run_id=baseline.meta.run_id,
        candidate_run_id=candidate.meta.run_id,
        thresholds=thresholds,
    )
    if baseline.meta.model != candidate.meta.model:
        result.compatible = False
        result.incompatibilities.append(
            f"model mismatch: baseline={baseline.meta.model!r} candidate={candidate.meta.model!r}"
        )
    if baseline.meta.mode != candidate.meta.mode:
        result.compatible = False
        result.incompatibilities.append(
            f"mode mismatch: baseline={baseline.meta.mode!r} candidate={candidate.meta.mode!r}"
        )
    result.config_diff = config_diff(baseline.config, candidate.config)

    for spec in METRIC_SPECS:
        base_value = spec.getter(baseline.summary)
        cand_value = spec.getter(candidate.summary)
        delta = (
            cand_value - base_value if base_value is not None and cand_value is not None else None
        )
        delta_pct = (
            delta / abs(base_value) if delta is not None and base_value not in (None, 0) else None
        )
        regressed = _is_regressed(spec, base_value, cand_value, thresholds)
        result.metrics.append(
            MetricComparison(
                name=spec.name,
                kind=spec.kind,
                direction=spec.direction,
                baseline=base_value,
                candidate=cand_value,
                delta=delta,
                delta_pct=delta_pct,
                regressed=regressed,
            )
        )
        if regressed:
            result.regressions.append(spec.name)
    return result


def resolve_baseline(
    store: RunStore,
    candidate: RunRecord,
    selector: str,
    *,
    exclude_ids: set[str] | None = None,
) -> RunRecord | None:
    if selector != "latest":
        return store.get(selector)
    exclude = set(exclude_ids or ())
    exclude.add(candidate.meta.run_id)
    signature = config_signature(candidate.config)
    rows = store.list_runs(model=candidate.meta.model, label=candidate.meta.label, limit=None)
    for row in rows:
        if row["run_id"] in exclude:
            continue
        if row.get("mode") != candidate.meta.mode:
            continue
        baseline = store.get(row["run_id"])
        if baseline is None:
            continue
        if config_signature(baseline.config) != signature:
            continue
        return baseline
    return None


def _fmt_value(value: float | None) -> str:
    if value is None:
        return "-"
    if abs(value) >= 1000:
        return f"{value:.2f}"
    return f"{value:.4g}"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:+.2f}%"


def format_compare_table(result: CompareResult) -> str:
    lines = [
        f"Compare candidate={result.candidate_run_id} vs baseline={result.baseline_run_id}",
    ]
    if not result.compatible:
        lines.append("INCOMPATIBLE: " + "; ".join(result.incompatibilities))
    if result.config_diff:
        lines.append(f"Config diff keys: {', '.join(sorted(result.config_diff))}")
    lines.append(f"{'metric':<42}{'baseline':>14}{'candidate':>14}{'delta%':>12}  status")
    for metric in result.metrics:
        if metric.kind == "info":
            status = "info"
        elif metric.regressed:
            status = "REGRESSED"
        else:
            status = "ok"
        lines.append(
            f"{metric.name:<42}{_fmt_value(metric.baseline):>14}"
            f"{_fmt_value(metric.candidate):>14}{_fmt_pct(metric.delta_pct):>12}  {status}"
        )
    if result.regressions:
        lines.append(f"REGRESSED metrics: {', '.join(result.regressions)}")
    lines.append("PASS" if result.passed else "FAIL")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="对比两个 bench run 并判定回归")
    parser.add_argument("--bench-dir", type=Path, default=Path("out/bench"))
    parser.add_argument("--baseline", required=True, help="baseline run_id 或 latest")
    parser.add_argument("--candidate", required=True, help="candidate run_id")
    parser.add_argument("--latency-threshold", type=float, default=0.10)
    parser.add_argument("--throughput-threshold", type=float, default=0.10)
    args = parser.parse_args(argv)

    from tools.benchkit.store import RunStore

    store = RunStore(args.bench_dir)
    candidate = store.get(args.candidate)
    if candidate is None:
        print(f"candidate run not found: {args.candidate}")
        return 1
    if args.baseline == "latest":
        baseline = resolve_baseline(store, candidate, "latest")
    else:
        baseline = store.get(args.baseline)
    if baseline is None:
        print(f"baseline run not found: {args.baseline}")
        return 1
    result = compare_runs(
        baseline,
        candidate,
        RegressionThresholds(args.latency_threshold, args.throughput_threshold),
    )
    print(format_compare_table(result))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
