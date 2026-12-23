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
VOLATILE_CONFIG_KEYS = frozenset({"base_url", "server_log", "repeat_index", "repeats"})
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


def _one_batch_stat(key: str, stat: str = "median") -> Callable[[MetricSummary], float | None]:
    def getter(summary: MetricSummary) -> float | None:
        data = summary.one_batch or {}
        value = (data.get(key) or {}).get(stat)
        return float(value) if isinstance(value, (int, float)) else None

    return getter


def _one_batch_scalar(key: str) -> Callable[[MetricSummary], float | None]:
    def getter(summary: MetricSummary) -> float | None:
        value = (summary.one_batch or {}).get(key)
        return float(value) if isinstance(value, (int, float)) else None

    return getter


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
    MetricSpec(
        "one_batch_prefill_ms",
        "latency",
        "lower",
        _one_batch_stat("prefill_ms", "median"),
    ),
    MetricSpec(
        "one_batch_prefill_tokens_per_s",
        "throughput",
        "higher",
        _one_batch_scalar("prefill_tokens_per_s"),
    ),
    MetricSpec(
        "one_batch_decode_step_ms",
        "latency",
        "lower",
        _one_batch_stat("decode_step_ms", "median"),
    ),
    MetricSpec(
        "one_batch_decode_tokens_per_s",
        "throughput",
        "higher",
        _one_batch_scalar("decode_tokens_per_s"),
    ),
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
    baseline_repeats: int = 1
    candidate_repeats: int = 1
    variance_warnings: list[str] = field(default_factory=list)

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
            "baseline_repeats": self.baseline_repeats,
            "candidate_repeats": self.candidate_repeats,
            "variance_warnings": list(self.variance_warnings),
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
    result.baseline_repeats = int(getattr(baseline, "repeat_count", 1) or 1)
    result.candidate_repeats = int(getattr(candidate, "repeat_count", 1) or 1)
    warnings: list[str] = []
    for label, record in (("baseline", baseline), ("candidate", candidate)):
        for item in getattr(record, "variance_warnings", []) or []:
            warnings.append(f"{label}: {item}")
    result.variance_warnings = warnings

    has_one_batch = bool(baseline.summary.one_batch or candidate.summary.one_batch)
    for spec in METRIC_SPECS:
        if spec.name.startswith("one_batch_") and not has_one_batch:
            continue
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
    parser = argparse.ArgumentParser(description="对比两个 bench run / experiment 并判定回归")
    parser.add_argument("--bench-dir", type=Path, default=Path("out/bench"))
    parser.add_argument("--baseline", default=None, help="baseline run_id 或 latest")
    parser.add_argument("--candidate", default=None, help="candidate run_id")
    parser.add_argument(
        "--baseline-experiment", default=None, help="baseline experiment_id 或 latest"
    )
    parser.add_argument("--candidate-experiment", default=None, help="candidate experiment_id")
    parser.add_argument("--list-experiments", action="store_true")
    parser.add_argument("--latency-threshold", type=float, default=0.10)
    parser.add_argument("--throughput-threshold", type=float, default=0.10)
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--log-path", type=Path, default=Path("experiments/log.md"))
    parser.add_argument("--log-stage", type=int, default=6)
    parser.add_argument("--log-note", default="待填")
    args = parser.parse_args(argv)

    from tools.benchkit import experiments
    from tools.benchkit.store import RunStore
    from tools.logbook import git_commit, insert_log_entry

    store = RunStore(args.bench_dir)
    thresholds = RegressionThresholds(args.latency_threshold, args.throughput_threshold)
    if args.list_experiments:
        items = experiments.list_experiments(store)
        if not items:
            print("no experiments found")
            return 0
        for item in items:
            print(
                f"{item['experiment_id']}  created={item['created_at']} "
                f"profile={item.get('profile') or '-'} mode={item.get('mode')} "
                f"cases={item.get('case_count')} runs={item.get('run_count')} "
                f"model={item.get('model')}"
            )
        return 0

    exp_mode = bool(args.baseline_experiment or args.candidate_experiment)
    run_mode = bool(args.baseline or args.candidate)
    if exp_mode and run_mode:
        print("error: run compare and experiment compare flags cannot be mixed")
        return 1
    if exp_mode:
        if not args.baseline_experiment or not args.candidate_experiment:
            print("error: both --baseline-experiment and --candidate-experiment are required")
            return 1
        baseline_id = (
            experiments.resolve_experiment_id(store, args.baseline_experiment)
            if args.baseline_experiment == "latest"
            or args.baseline_experiment.startswith("latest:")
            else args.baseline_experiment
        )
        if baseline_id is None:
            print(f"baseline experiment not found: {args.baseline_experiment}")
            return 1
        try:
            exp_result = experiments.compare_experiments(
                store, baseline_id, args.candidate_experiment, thresholds
            )
        except Exception as exc:
            print(f"experiment compare failed: {exc}")
            return 1
        print(experiments.format_experiment_compare(exp_result))
        if args.append_log:
            status = "PASS" if exp_result.get("passed") else "FAIL"
            entry = "\n".join(
                [
                    f"### {__import__('datetime').date.today().isoformat()} — Experiment Compare （阶段 {args.log_stage}）",
                    "",
                    f"- commit: `{git_commit()}`",
                    f"- baseline_experiment_id: `{exp_result.get('baseline_experiment_id')}`",
                    f"- candidate_experiment_id: `{exp_result.get('candidate_experiment_id')}`",
                    f"- matched_cases: {len(exp_result.get('matched_cases') or [])}",
                    f"- status: {status}",
                    "",
                    f"- 结论 / 下一步: {args.log_note}",
                    "",
                ]
            )
            insert_log_entry(Path(args.log_path), args.log_stage, entry)
        return int(exp_result.get("exit_code", 0 if exp_result.get("passed") else 1))

    if not args.baseline or not args.candidate:
        print("error: --baseline and --candidate are required for run compare")
        return 1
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
    result = compare_runs(baseline, candidate, thresholds)
    print(format_compare_table(result))
    if args.append_log:
        status = "PASS" if result.passed else "FAIL"
        entry = "\n".join(
            [
                f"### {__import__('datetime').date.today().isoformat()} — Bench Compare （阶段 {args.log_stage}）",
                "",
                f"- commit: `{git_commit()}`",
                f"- baseline_run_id: `{result.baseline_run_id}` candidate_run_id: `{result.candidate_run_id}`",
                f"- status: {status} regressions={result.regressions or 'none'}",
                "",
                f"- 结论 / 下一步: {args.log_note}",
                "",
            ]
        )
        insert_log_entry(Path(args.log_path), args.log_stage, entry)
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
