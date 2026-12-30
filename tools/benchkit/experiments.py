"""实验级 baseline 匹配：manifest 管理、按 case 对齐与实验级对比。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from tools.benchkit import repeats
from tools.benchkit.adapters import compare_artifacts
from tools.benchkit.compare import RegressionThresholds
from tools.benchkit.schema import RunRecord
from tools.benchkit.spec import flatten_optimization, infer_optimization

if TYPE_CHECKING:
    from tools.benchkit.store import RunStore

_WORKLOAD_FAIRNESS_KEYS = (
    "scenario",
    "concurrency",
    "input_len",
    "output_len",
    "num_requests",
    "shared_prefix_len",
    "cache_state",
)


def _safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    return cleaned.strip("-") or "experiment"


def experiments_dir(root: str | Path) -> Path:
    return Path(root) / "experiments"


def manifest_path(root: str | Path, experiment_id: str) -> Path:
    return experiments_dir(root) / f"{_safe_filename(experiment_id)}.json"


def write_experiment_manifest(root: str | Path, manifest: Mapping[str, Any]) -> Path:
    experiment_id = str(manifest.get("experiment_id") or "")
    if not experiment_id:
        raise ValueError("manifest requires experiment_id")
    path = manifest_path(root, experiment_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(manifest)
    payload.setdefault("experiment_id", experiment_id)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _read_manifests(root: str | Path) -> dict[str, dict[str, Any]]:
    base = experiments_dir(root)
    if not base.exists():
        return {}
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(base.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, Mapping) and data.get("experiment_id"):
            result[str(data["experiment_id"])] = dict(data)
    return result


def _experiment_records(store: RunStore, experiment_id: str) -> list[RunRecord]:
    rows = store.list_runs(experiment_id=experiment_id, limit=None)
    records: list[RunRecord] = []
    for row in rows:
        record = store.get(row["run_id"])
        if record is not None:
            records.append(record)
    records.sort(key=lambda record: (record.meta.created_at, record.meta.run_id))
    return records


def _group_by_case(records: list[RunRecord]) -> dict[str, list[RunRecord]]:
    groups: dict[str, list[RunRecord]] = {}
    for record in records:
        key = record.case_id or record.meta.run_id
        groups.setdefault(key, []).append(record)
    return groups


def aggregate_experiment(store: RunStore, experiment_id: str) -> dict[str, repeats.RepeatAggregate]:
    records = _experiment_records(store, experiment_id)
    return {
        case_id: repeats.aggregate_case(group)
        for case_id, group in sorted(_group_by_case(records).items())
    }


def list_experiments(store: RunStore) -> list[dict[str, Any]]:
    rows = store.list_runs(limit=None)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        experiment_id = row.get("experiment_id")
        if not experiment_id:
            continue
        grouped.setdefault(str(experiment_id), []).append(row)
    manifests = _read_manifests(store.root)
    experiments: list[dict[str, Any]] = []
    for experiment_id in set(grouped) | set(manifests):
        exp_rows = grouped.get(experiment_id, [])
        manifest = manifests.get(experiment_id, {})
        first_record: RunRecord | None = None
        if exp_rows:
            first_record = store.get(exp_rows[0]["run_id"])
        run_ids = [str(row["run_id"]) for row in exp_rows]
        case_ids = sorted({str(row.get("case_id")) for row in exp_rows if row.get("case_id")})
        created_at = manifest.get("created_at") or max(
            (str(row.get("created_at") or "") for row in exp_rows), default=""
        )
        model = manifest.get("model") or (
            first_record.meta.model if first_record is not None else ""
        )
        label = manifest.get("label") or (
            first_record.meta.label if first_record is not None else ""
        )
        mode = manifest.get("mode") or (first_record.meta.mode if first_record is not None else "")
        profile = manifest.get("profile") or (
            (first_record.config.get("profile") if first_record is not None else "") or ""
        )
        repeats_count = manifest.get("repeats") or max(
            (int(row.get("repeat_count") or 1) for row in exp_rows), default=1
        )
        first_optimization = None
        if first_record is not None:
            scheduler = first_record.engine.get("scheduler") or {}
            cuda_graph = first_record.engine.get("cuda_graph") or {}
            first_optimization = first_record.optimization or infer_optimization(
                {
                    "label": first_record.meta.label,
                    "experiment_id": first_record.experiment_id,
                    "overlap_scheduling": scheduler.get("overlap_scheduling"),
                    "cuda_graph_enabled": cuda_graph.get("enabled"),
                }
            )
        experiments.append(
            {
                "experiment_id": experiment_id,
                "created_at": created_at,
                "profile": profile,
                "mode": mode,
                "label": label,
                "model": model,
                "git_commit": manifest.get("git_commit")
                or (first_record.meta.git_commit if first_record is not None else "unknown"),
                "tags": list(manifest.get("tags") or []),
                "repeats": int(repeats_count),
                "run_count": len(run_ids),
                "case_count": len(case_ids),
                "run_ids": run_ids,
                "case_ids": case_ids,
                "baseline_experiment_id": manifest.get("baseline_experiment_id"),
                "optimization": manifest.get("optimization") or first_optimization,
                "has_manifest": bool(manifest),
            }
        )
    experiments.sort(
        key=lambda item: (str(item.get("created_at") or ""), item["experiment_id"]), reverse=True
    )
    return experiments


def get_experiment_detail(store: RunStore, experiment_id: str) -> dict[str, Any] | None:
    experiments = {item["experiment_id"]: item for item in list_experiments(store)}
    base = experiments.get(experiment_id)
    if base is None:
        return None
    manifest = _read_manifests(store.root).get(experiment_id, {})
    records = _experiment_records(store, experiment_id)
    groups = _group_by_case(records)
    cases = []
    for case_id, group in sorted(groups.items()):
        aggregate = repeats.aggregate_case(group)
        cases.append(
            {
                "case_id": case_id,
                "run_ids": aggregate.run_ids,
                "repeat_count": aggregate.repeat_count,
                "successful_runs": aggregate.successful_runs,
                "failed_runs": aggregate.failed_runs,
                "summary": aggregate.summary,
                "metrics": aggregate.metrics,
                "variance_warnings": aggregate.variance_warnings,
                "correctness": aggregate.correctness,
                "workload": group[0].workload,
                "engine": group[0].engine,
            }
        )
    result = dict(base)
    result["manifest"] = manifest
    result["cases"] = cases
    return result


def cleanup_experiment_after_delete(
    store: RunStore,
    experiment_id: str | None,
    case_id: str | None,
    run_id: str,
) -> None:
    """删除 run 后清理 manifest、case aggregate，并保留其它 run/aggregate 一致。"""
    if not experiment_id:
        return
    root = Path(store.root)
    rows = store.list_runs(experiment_id=experiment_id, limit=None)
    path = manifest_path(root, experiment_id)
    if path.exists():
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None
        if isinstance(manifest, dict):
            run_ids = [str(item) for item in manifest.get("run_ids") or [] if str(item) != run_id]
            if not run_ids:
                path.unlink(missing_ok=True)
            else:
                manifest["run_ids"] = run_ids
                manifest["case_ids"] = sorted(
                    {str(row.get("case_id")) for row in rows if row.get("case_id")}
                )
                path.write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
                )
    if case_id:
        case_rows = [row for row in rows if row.get("case_id") == case_id]
        records = [store.get(str(row["run_id"])) for row in case_rows]
        valid = [record for record in records if record is not None]
        agg_path = repeats.aggregate_path(root, experiment_id, case_id)
        if valid:
            repeats.write_aggregate(root, repeats.aggregate_case(valid))
        else:
            agg_path.unlink(missing_ok=True)


def _pair_run_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "run_id": row.get("run_id"),
        "created_at": row.get("created_at"),
        "label": row.get("label"),
        "experiment_id": row.get("experiment_id"),
        "repeat_index": int(row.get("repeat_index") or 0),
        "repeat_count": int(row.get("repeat_count") or 1),
        "model": row.get("model"),
        "ttft_p50_ms": row.get("ttft_p50_ms"),
        "output_throughput_tok_s": row.get("output_throughput_tok_s"),
    }


def group_optimization_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把带 optimization 元数据的 run 按 module/pair_id/case 分组，并给出 on/off 建议。"""
    groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for raw_row in rows:
        row = dict(raw_row)
        if row.get("optimization_module"):
            row.setdefault("optimization_inferred", False)
        else:
            inferred = infer_optimization(raw_row)
            if inferred is None:
                continue
            row.update(flatten_optimization(inferred))
            row["optimization_inferred"] = True
        module = row.get("optimization_module")
        if not module:
            continue
        key = (
            str(module),
            str(row.get("optimization_pair_id") or ""),
            str(row.get("case_id") or ""),
            str(row.get("model") or ""),
            str(row.get("mode") or ""),
        )
        groups.setdefault(key, []).append(row)

    def run_sort_key(row: Mapping[str, Any]) -> tuple[int, str, str]:
        return (
            int(row.get("repeat_index") or 0),
            str(row.get("created_at") or ""),
            str(row.get("run_id") or ""),
        )

    pairs: list[dict[str, Any]] = []
    for key in sorted(groups):
        module, pair_id, case_id, model, mode = key
        variant_map: dict[str, list[dict[str, Any]]] = {}
        for row in groups[key]:
            variant = str(row.get("optimization_variant") or "")
            variant_map.setdefault(variant, []).append(row)
        for items in variant_map.values():
            items.sort(key=run_sort_key)
        order: list[str] = []
        for preferred in ("off", "on"):
            if preferred in variant_map:
                order.append(preferred)
        for variant in sorted(variant_map):
            if variant not in order:
                order.append(variant)
        variants = [
            {
                "variant": variant,
                "runs": [_pair_run_row(row) for row in variant_map[variant]],
            }
            for variant in order
        ]
        off_runs = variant_map.get("off") or []
        on_runs = variant_map.get("on") or []
        baseline_row: dict[str, Any] | None = None
        candidate_row: dict[str, Any] | None = None
        if off_runs and on_runs:
            baseline_row, candidate_row = off_runs[0], on_runs[0]
        elif len(order) >= 2:
            baseline_row = variant_map[order[0]][0]
            candidate_row = variant_map[order[1]][0]
        elif order:
            baseline_row = variant_map[order[0]][0]
        pairs.append(
            {
                "group_id": "|".join(key),
                "module": module,
                "pair_id": pair_id or None,
                "case_id": case_id or None,
                "model": model or None,
                "mode": mode or None,
                "variants": variants,
                "suggested_baseline_run_id": baseline_row.get("run_id") if baseline_row else None,
                "suggested_candidate_run_id": (
                    candidate_row.get("run_id") if candidate_row else None
                ),
                "comparable": bool(baseline_row and candidate_row),
                "inferred": any(bool(row.get("optimization_inferred")) for row in groups[key]),
                "run_ids": [str(row.get("run_id")) for row in groups[key]],
            }
        )
    return pairs


def resolve_experiment_id(
    store: RunStore,
    selector: str,
    *,
    exclude_experiment_id: str | None = None,
) -> str | None:
    if not selector:
        return None
    if selector == "latest" or selector.startswith("latest:"):
        profile = selector.split(":", 1)[1] if ":" in selector else None
        for experiment in list_experiments(store):
            if experiment["experiment_id"] == exclude_experiment_id:
                continue
            if profile and experiment.get("profile") != profile:
                continue
            return str(experiment["experiment_id"])
        return None
    rows = store.list_runs(experiment_id=selector, limit=1)
    if rows:
        return selector
    if selector in _read_manifests(store.root):
        return selector
    return None


def _artifact_from_record(record: RunRecord) -> dict[str, Any]:
    data = record.to_dict()
    data["source"] = "bench_store"
    data["artifact_kind"] = record.meta.mode
    data["source_path"] = record.meta.source_path or (
        f"aggregates/{record.experiment_id}/{record.case_id}"
        if record.meta.run_id.startswith("aggregate:")
        else f"runs/{record.meta.run_id}"
    )
    data["capabilities"] = {
        "timing": "full",
        "correctness": bool(record.correctness or record.correctness_outputs),
        "derived_metrics": [],
        "has_server_stats": False,
        "has_logits": False,
    }
    data["cases"] = []
    data["logits"] = None
    return data


def _fairness_warnings(base_record: RunRecord, cand_record: RunRecord) -> list[str]:
    warnings: list[str] = []
    if base_record.meta.model != cand_record.meta.model:
        warnings.append(
            f"model mismatch: baseline={base_record.meta.model!r} candidate={cand_record.meta.model!r}"
        )
    for key in _WORKLOAD_FAIRNESS_KEYS:
        left = (base_record.workload or {}).get(key)
        right = (cand_record.workload or {}).get(key)
        if left != right:
            warnings.append(f"workload.{key} mismatch: baseline={left!r} candidate={right!r}")
    return warnings


def compare_experiments(
    store: RunStore,
    baseline_experiment_id: str,
    candidate_experiment_id: str,
    thresholds: RegressionThresholds | None = None,
) -> dict[str, Any]:
    base_records = _experiment_records(store, baseline_experiment_id)
    cand_records = _experiment_records(store, candidate_experiment_id)
    if not base_records:
        raise ValueError(f"baseline experiment not found or empty: {baseline_experiment_id}")
    if not cand_records:
        raise ValueError(f"candidate experiment not found or empty: {candidate_experiment_id}")
    base_groups = _group_by_case(base_records)
    cand_groups = _group_by_case(cand_records)
    base_cases = set(base_groups)
    cand_cases = set(cand_groups)
    matched_cases: list[dict[str, Any]] = []
    for case_id in sorted(base_cases & cand_cases):
        base_group = base_groups[case_id]
        cand_group = cand_groups[case_id]
        base_agg = repeats.aggregate_case(base_group)
        cand_agg = repeats.aggregate_case(cand_group)
        base_record = repeats.aggregate_to_record(base_agg, base_group)
        cand_record = repeats.aggregate_to_record(cand_agg, cand_group)
        compare_data = compare_artifacts(
            _artifact_from_record(base_record),
            _artifact_from_record(cand_record),
            thresholds,
        )
        matched_cases.append(
            {
                "case_id": case_id,
                "baseline_run_ids": base_agg.run_ids,
                "candidate_run_ids": cand_agg.run_ids,
                "baseline_repeat_count": base_agg.repeat_count,
                "candidate_repeat_count": cand_agg.repeat_count,
                "baseline_summary": base_agg.summary,
                "candidate_summary": cand_agg.summary,
                "variance_warnings": [f"baseline: {item}" for item in base_agg.variance_warnings]
                + [f"candidate: {item}" for item in cand_agg.variance_warnings],
                "fairness_warnings": _fairness_warnings(base_record, cand_record),
                "compare": compare_data,
                "passed": bool(compare_data.get("passed")),
            }
        )
    missing_in_baseline = sorted(cand_cases - base_cases)
    missing_in_candidate = sorted(base_cases - cand_cases)
    passed = (
        not missing_in_baseline
        and not missing_in_candidate
        and all(item["passed"] for item in matched_cases)
    )
    result = {
        "baseline_experiment_id": baseline_experiment_id,
        "candidate_experiment_id": candidate_experiment_id,
        "matched_cases": matched_cases,
        "missing_in_baseline": missing_in_baseline,
        "missing_in_candidate": missing_in_candidate,
        "passed": passed,
        "exit_code": 0 if passed else 1,
        "thresholds": {
            "latency_pct": (thresholds or RegressionThresholds()).latency_pct,
            "throughput_pct": (thresholds or RegressionThresholds()).throughput_pct,
        },
    }
    return result


def format_experiment_compare(result: Mapping[str, Any]) -> str:
    lines = [
        "Experiment Compare "
        f"candidate={result.get('candidate_experiment_id')} "
        f"vs baseline={result.get('baseline_experiment_id')}",
    ]
    for case in result.get("matched_cases") or []:
        compare_data = case.get("compare") or {}
        status = "PASS" if case.get("passed") else "FAIL"
        regressions = compare_data.get("regressions") or []
        lines.append(
            f"[{status}] case={case.get('case_id')} "
            f"repeats=({case.get('baseline_repeat_count')} vs {case.get('candidate_repeat_count')}) "
            f"regressions={','.join(regressions) if regressions else 'none'}"
        )
        if case.get("fairness_warnings"):
            lines.append("  fairness: " + "; ".join(case["fairness_warnings"]))
        if case.get("variance_warnings"):
            lines.append("  variance: " + "; ".join(case["variance_warnings"]))
        full_table = format_compare_table_from_data(compare_data)
        if full_table:
            lines.extend("  " + line for line in full_table.splitlines())
        correctness = compare_data.get("correctness") or {}
        if correctness.get("comparable"):
            lines.append(
                f"  correctness: {correctness.get('matched')}/{correctness.get('total')} matched"
            )
    if result.get("missing_in_baseline"):
        lines.append("missing_in_baseline: " + ", ".join(result["missing_in_baseline"]))
    if result.get("missing_in_candidate"):
        lines.append("missing_in_candidate: " + ", ".join(result["missing_in_candidate"]))
    lines.append("PASS" if result.get("passed") else "FAIL")
    return "\n".join(lines)


def format_compare_table_from_data(data: Mapping[str, Any]) -> str:
    metrics = data.get("metrics") or []
    if not metrics:
        return ""
    lines = [f"{'metric':<42}{'baseline':>14}{'candidate':>14}{'delta%':>12}  status"]
    for metric in metrics:
        name = str(metric.get("name"))
        base = metric.get("baseline")
        cand = metric.get("candidate")
        delta_pct = metric.get("delta_pct")
        if metric.get("kind") == "info":
            status = "info"
        elif metric.get("regressed"):
            status = "REGRESSED"
        else:
            status = "ok"
        base_text = f"{base:.4g}" if isinstance(base, (int, float)) else "-"
        cand_text = f"{cand:.4g}" if isinstance(cand, (int, float)) else "-"
        pct_text = f"{delta_pct * 100:+.2f}%" if isinstance(delta_pct, (int, float)) else "-"
        lines.append(f"{name:<42}{base_text:>14}{cand_text:>14}{pct_text:>12}  {status}")
    return "\n".join(lines)
