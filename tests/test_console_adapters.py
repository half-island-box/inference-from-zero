"""P4 扩展：legacy JSON（golden/paged/continuous/bench-hf）只读适配器测试。"""

from __future__ import annotations

import json
from pathlib import Path

from tools.benchkit.adapters import (
    artifact_to_run_record,
    compare_artifacts,
    compare_cases,
    scan_legacy_artifacts,
)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _golden_payload(
    kind: str,
    *,
    timing: str = "full",
    model: str = "Qwen/Qwen3-0.6B",
    outputs: list[list[int]] | None = None,
    itl_scale: float = 1.0,
) -> dict:
    defaults = [[10, 20, 30], [40, 50, 60]]
    case_outputs = outputs or defaults
    cases = []
    for index in range(len(case_outputs)):
        case = {
            "id": f"p{index:02d}",
            "prompt": f"prompt {index}",
            "input_ids": [1, 2, 3] if index == 0 else [4, 5],
            "output_ids": case_outputs[index],
            "stop_reason": "length",
        }
        if timing == "full":
            case["timing"] = {
                "ttft_ms": 10.0 if index == 0 else 8.0,
                "itl_ms": [2.0 * itl_scale, 3.0 * itl_scale],
            }
        elif timing == "decode":
            case["timing"] = {"decode_ms": [9.0, 3.0 + index]}
        cases.append(case)
    return {
        "kind": kind,
        "created_at": "2026-12-20T12:00:00Z",
        "meta": {"model": model, "page_size": 16},
        "sampling": {"max_tokens": 3, "ignore_eos": False},
        "prompt_source": "tests",
        "logits_file": "logits.npz",
        "cases": cases,
    }


def _hf_bench_payload() -> dict:
    return {
        "kind": "bench",
        "backend": "hf",
        "created_at": "2026-12-20T12:00:00Z",
        "meta": {"model": "Qwen/Qwen3-0.6B", "dtype": "bfloat16"},
        "config": {"seed": 0, "warmup": 1},
        "summary": {
            "load": {
                "name": "short",
                "input_lens": [8],
                "output_lens": [3],
                "shared_prefix": 0,
                "description": "test load",
            },
            "requests": 2,
            "total_output_tokens": 6,
            "wall_s": 2.0,
            "ttft_ms": {"p50": 99.0, "p95": 99.0},
            "itl_ms": {"p50": 99.0, "p95": 99.0, "p99": 99.0},
            "throughput_output_tokens_per_s": 6.0,
            "peak_memory_gb": 1.25,
        },
        "per_request": [
            {"ttft_ms": 10.0, "itl_ms": [2.0, 2.0], "output_tokens": 3, "stop_reason": "length"},
            {"ttft_ms": 20.0, "itl_ms": [4.0, 4.0], "output_tokens": 3, "stop_reason": "length"},
        ],
    }


def test_scan_continuous_full_timing(tmp_path: Path) -> None:
    path = tmp_path / "continuous" / "Qwen__M" / "golden.json"
    _write_json(path, _golden_payload("continuous", timing="full"))
    (path.parent / "logits.npz").write_bytes(b"not-real-npz")

    artifacts = scan_legacy_artifacts(tmp_path)
    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact["source"] == "legacy_json"
    assert artifact["artifact_kind"] == "continuous"
    assert artifact["source_path"] == "continuous/Qwen__M/golden.json"
    meta = artifact["meta"]
    assert meta["run_id"] == "legacy-continuous-continuous__Qwen__M"
    assert meta["mode"] == "continuous"
    assert meta["label"] == "continuous"
    assert meta["model"] == "Qwen/Qwen3-0.6B"
    assert meta["tags"] == ["legacy", "continuous"]

    summary = artifact["summary"]
    assert summary["ok"] == 2
    assert summary["failed"] == 0
    assert summary["total"] == 2
    assert summary["ttft_ms"]["p50"] > 0
    assert summary["itl_ms"]["p99"] > 0
    assert summary["input_tokens"] == 5
    assert summary["output_tokens"] == 6
    assert summary["output_throughput_tok_s"] > 0
    assert summary["steady_state_output_throughput_tok_s"] is not None

    capabilities = artifact["capabilities"]
    assert capabilities["timing"] == "full"
    assert capabilities["correctness"] is True
    assert capabilities["has_logits"] is True
    assert "wall_time_s" in capabilities["derived_metrics"]
    assert "output_throughput_tok_s" in capabilities["derived_metrics"]
    assert artifact["logits"] == {
        "file": "logits.npz",
        "path": "continuous/Qwen__M/logits.npz",
        "exists": True,
        "size_bytes": 12,
    }
    assert artifact["config"]["source_path"] == "continuous/Qwen__M/golden.json"
    assert artifact["config"]["sampling"]["max_tokens"] == 3
    assert artifact["config"]["logits_size_bytes"] == 12
    assert artifact["workload"]["scenario"] == "custom"
    assert artifact["engine"]["model"]["id"] == "Qwen/Qwen3-0.6B"
    assert artifact["engine"]["model"]["dtype"] == "unknown"
    assert artifact["environment"]["torch_version"]

    requests = artifact["requests"]
    assert [r["input_tokens"] for r in requests] == [3, 2]
    assert [r["output_tokens"] for r in requests] == [3, 3]
    assert requests[0]["ttft_ms"] == 10.0
    assert requests[0]["itl_ms"] == [2.0, 3.0]
    assert requests[0]["latency_ms"] == 15.0
    assert requests[0]["finish_reason"] == "length"
    assert artifact["cases"][0]["output_ids"] == [10, 20, 30]

    # 可还原为 RunRecord 并参与现有 compare
    record = artifact_to_run_record(artifact, mode_override="legacy")
    assert record.meta.mode == "legacy"
    assert record.summary.ok == 2


def test_scan_paged_decode_only(tmp_path: Path) -> None:
    path = tmp_path / "paged" / "Qwen__M" / "golden.json"
    _write_json(path, _golden_payload("paged", timing="decode"))
    artifact = scan_legacy_artifacts(tmp_path)[0]
    assert artifact["artifact_kind"] == "paged"
    assert artifact["meta"]["run_id"] == "legacy-paged-paged__Qwen__M"
    capabilities = artifact["capabilities"]
    assert capabilities["timing"] == "decode_only"
    assert capabilities["has_logits"] is False
    summary = artifact["summary"]
    assert summary["ttft_ms"] == {}
    assert summary["tpot_ms"] == {}
    assert summary["e2el_ms"] == {}
    assert summary["itl_ms"]["p50"] > 0
    assert summary["steady_state_output_throughput_tok_s"] is None
    assert artifact["requests"][0]["ttft_ms"] is None
    assert artifact["requests"][0]["itl_ms"] == [9.0, 3.0]


def test_scan_golden_without_timing(tmp_path: Path) -> None:
    path = tmp_path / "golden" / "Qwen__M" / "golden.json"
    _write_json(path, _golden_payload("golden", timing="none"))
    artifact = scan_legacy_artifacts(tmp_path)[0]
    assert artifact["artifact_kind"] == "golden"
    assert artifact["capabilities"]["timing"] == "none"
    assert artifact["capabilities"]["derived_metrics"] == []
    assert artifact["capabilities"]["correctness"] is True
    summary = artifact["summary"]
    assert summary["ok"] == 2 and summary["failed"] == 0
    assert summary["ttft_ms"] == {}
    assert summary["itl_ms"] == {}
    assert summary["output_throughput_tok_s"] == 0.0
    assert artifact["requests"][0]["ttft_ms"] is None


def test_scan_hf_bench_json(tmp_path: Path) -> None:
    path = tmp_path / "bench" / "short_hf.json"
    _write_json(path, _hf_bench_payload())
    artifacts = scan_legacy_artifacts(tmp_path)
    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact["artifact_kind"] == "bench-hf"
    assert artifact["meta"]["run_id"] == "legacy-bench-hf-bench__short_hf"
    assert artifact["meta"]["mode"] == "bench-hf"
    assert artifact["meta"]["label"] == "short"
    assert artifact["meta"]["tags"] == ["legacy", "bench-hf", "short"]
    summary = artifact["summary"]
    assert summary["ok"] == 2 and summary["failed"] == 0
    assert summary["ttft_ms"]["p99"] == 20.0
    assert summary["itl_ms"]["p99"] == 4.0
    assert summary["wall_time_s"] == 2.0
    assert summary["output_throughput_tok_s"] == 6.0
    assert summary["peak_memory_gb"] == 1.25
    assert summary["steady_state_output_throughput_tok_s"] is None
    capabilities = artifact["capabilities"]
    assert capabilities["timing"] == "full"
    assert capabilities["correctness"] is False
    assert "e2el_ms" in capabilities["derived_metrics"]
    assert artifact["requests"][0]["input_tokens"] == 8
    assert artifact["requests"][0]["output_tokens"] == 3
    assert artifact["cases"] == []


def test_scan_ignores_invalid_and_caches(tmp_path: Path) -> None:
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "bad.json").write_text("{not json", encoding="utf-8")
    _write_json(tmp_path / "bench" / "other.json", {"foo": 1})
    _write_json(
        tmp_path / "continuous" / "Qwen__M" / "golden.json",
        _golden_payload("continuous"),
    )
    (tmp_path / "bench" / "not_golden.json").write_text("[]", encoding="utf-8")
    cache: dict = {}
    first = scan_legacy_artifacts(tmp_path, cache=cache)
    second = scan_legacy_artifacts(tmp_path, cache=cache)
    assert len(first) == len(second) == 1
    assert first[0]["meta"]["run_id"] == second[0]["meta"]["run_id"]
    assert len(cache) == 1


def test_compare_cases_and_artifacts(tmp_path: Path) -> None:
    base_path = tmp_path / "continuous" / "Qwen__M" / "golden.json"
    _write_json(base_path, _golden_payload("continuous", timing="full"))
    cand_path = tmp_path / "radix_ps4" / "Qwen__M" / "golden.json"
    _write_json(
        cand_path,
        _golden_payload(
            "continuous",
            timing="full",
            outputs=[[10, 20, 30], [40, 99, 60]],
            itl_scale=10.0,
        ),
    )
    golden_path = tmp_path / "golden" / "Qwen__M" / "golden.json"
    _write_json(golden_path, _golden_payload("golden", timing="none"))

    artifacts = {item["meta"]["run_id"]: item for item in scan_legacy_artifacts(tmp_path)}
    base = artifacts["legacy-continuous-continuous__Qwen__M"]
    cand = artifacts["legacy-continuous-radix_ps4__Qwen__M"]
    golden = artifacts["legacy-golden-golden__Qwen__M"]

    cases = compare_cases(base, cand)
    assert cases["comparable"] is True
    assert cases["matched"] == 1
    assert cases["total"] == 2
    assert cases["mismatches"] == [
        {"id": "p01", "first_diff": 1, "baseline_len": 3, "candidate_len": 3}
    ]
    assert compare_cases(golden, base)["matched"] == 2
    assert compare_cases(golden, golden)["total"] == 2

    result = compare_artifacts(base, cand)
    assert result["compatible"] is True
    dims = result["dimension_diff"]
    assert set(dims) == {"model", "label", "mode", "source", "artifact_kind"}
    groups = {group["group"]: group for group in result["component_diff"]}
    assert {
        "workload",
        "model",
        "attention",
        "kv_cache",
        "scheduler",
        "parallelism",
        "cuda_graph",
        "harness",
    } <= set(groups)
    label_items = {item["key"]: item for item in groups["harness"]["items"]}
    assert label_items["label"]["same"] is False
    assert result["fairness_warning"] is None
    assert dims["model"] == {
        "baseline": "Qwen/Qwen3-0.6B",
        "candidate": "Qwen/Qwen3-0.6B",
        "same": True,
    }
    assert dims["label"] == {"baseline": "continuous", "candidate": "radix_ps4", "same": False}
    assert dims["mode"]["same"] is True
    assert dims["source"]["same"] is True
    assert dims["artifact_kind"]["same"] is True
    assert result["timing_comparable"] is True
    assert result["comparison_mode"] == "performance+correctness"
    assert result["passed"] is False
    assert "itl_p50_ms" in result["regressions"]
    assert result["correctness"]["matched"] == 1

    correctness_only = compare_artifacts(golden, base)
    assert correctness_only["dimension_diff"]["mode"] == {
        "baseline": "golden",
        "candidate": "continuous",
        "same": False,
    }
    assert correctness_only["dimension_diff"]["artifact_kind"]["same"] is False
    assert correctness_only["timing_comparable"] is False
    assert correctness_only["comparison_mode"] == "correctness_only"
    assert correctness_only["regressions"] == []
    assert correctness_only["correctness"]["matched"] == 2
    assert correctness_only["passed"] is True

    golden_cand_path = tmp_path / "golden2" / "Qwen__M" / "golden.json"
    _write_json(
        golden_cand_path,
        _golden_payload("golden", timing="none", outputs=[[10, 20, 30], [40, 50, 61]]),
    )
    golden2 = scan_legacy_artifacts(tmp_path)
    golden_cand = next(
        item for item in golden2 if item["meta"]["run_id"] == "legacy-golden-golden2__Qwen__M"
    )
    mismatch = compare_artifacts(golden, golden_cand)
    assert mismatch["comparison_mode"] == "correctness_only"
    assert mismatch["correctness"]["matched"] == 1
    assert mismatch["passed"] is False
