"""Gap 1/2/3 控制台：实验聚合 API、重复字段与输出级正确性对比。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from console.server import create_app
from tools.benchkit.schema import MetricSummary, RunMeta, RunRecord
from tools.benchkit.store import RunStore


def _record(
    run_id: str,
    *,
    experiment_id: str,
    case_id: str = "case-a",
    repeat_index: int = 0,
    repeat_count: int = 1,
    created_at: str = "2026-12-20T12:00:00Z",
    ttft: float = 10.0,
    output_tput: float = 100.0,
    attention_backend: str = "fi",
    output_text: str = "ab",
    output_tokens: list[int] | None = None,
) -> RunRecord:
    return RunRecord(
        meta=RunMeta(
            run_id=run_id,
            created_at=created_at,
            label="smoke",
            mode="serving",
            model="Qwen/Qwen3-0.6B",
            git_commit="abc1234",
        ),
        config={"profile": "smoke", "concurrency": 2, "input_len": 16},
        summary=MetricSummary(
            ok=2,
            failed=0,
            total=2,
            wall_time_s=1.0,
            ttft_ms={"p50": ttft, "p90": ttft, "p95": ttft, "p99": ttft},
            itl_ms={"p50": 2.0, "p90": 2.0, "p95": 2.0, "p99": 2.0},
            tpot_ms={"p50": 2.5, "p90": 2.5, "p95": 2.5, "p99": 2.5},
            e2el_ms={"p50": 20.0, "p90": 20.0, "p95": 20.0, "p99": 20.0},
            output_throughput_tok_s=output_tput,
            total_throughput_tok_s=output_tput * 1.5,
            request_throughput_rps=10.0,
        ),
        experiment_id=experiment_id,
        case_id=case_id,
        repeat_index=repeat_index,
        repeat_count=repeat_count,
        workload={
            "scenario": "custom",
            "concurrency": 2,
            "input_len": 16,
            "output_len": 4,
            "num_requests": 2,
            "shared_prefix_len": 0,
            "cache_state": "none",
        },
        engine={
            "model": {
                "id": "Qwen/Qwen3-0.6B",
                "dtype": "bfloat16",
                "quantization": {"method": "none"},
            },
            "attention": {
                "backend": attention_backend,
                "prefill_backend": attention_backend,
                "decode_backend": attention_backend,
            },
            "kv_cache": {"management": "radix", "prefix_cache_type": "radix", "page_size": 16},
            "scheduler": {"mode": "continuous_batching", "policy": "prefill_first"},
            "parallelism": {"type": "single"},
            "cuda_graph": {"enabled": False},
        },
        correctness={"passed": True, "mode": "outputs", "total": 1, "matched": 1},
        correctness_outputs=[
            {
                "id": "p00",
                "text": output_text,
                "token_ids": output_tokens if output_tokens is not None else [1, 2],
            }
        ],
    )


def test_experiment_endpoints_and_compare(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "bench")
    for index, ttft in enumerate([10.0, 14.0]):
        store.save(
            _record(
                f"base-r{index}",
                experiment_id="exp-base",
                case_id="case-a",
                repeat_index=index,
                repeat_count=2,
                created_at=f"2026-12-20T12:00:0{index}Z",
                ttft=ttft,
                output_tput=100.0,
            )
        )
        store.save(
            _record(
                f"cand-r{index}",
                experiment_id="exp-cand",
                case_id="case-a",
                repeat_index=index,
                repeat_count=2,
                created_at=f"2026-12-21T12:00:0{index}Z",
                ttft=ttft + 4.0,
                output_tput=80.0,
                attention_backend="fa",
            )
        )
    store.save(
        _record(
            "cand-only",
            experiment_id="exp-cand",
            case_id="case-b",
            created_at="2026-12-21T12:05:00Z",
        )
    )
    client = TestClient(create_app(tmp_path))

    experiments = client.get("/api/experiments")
    assert experiments.status_code == 200
    rows = experiments.json()
    assert [item["experiment_id"] for item in rows] == ["exp-cand", "exp-base"]
    base_item = next(item for item in rows if item["experiment_id"] == "exp-base")
    assert base_item["case_count"] == 1
    assert base_item["run_count"] == 2
    assert base_item["repeats"] == 2
    assert base_item["profile"] == "smoke"

    detail = client.get("/api/experiments/exp-base")
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["cases"][0]["case_id"] == "case-a"
    assert payload["cases"][0]["repeat_count"] == 2
    assert payload["cases"][0]["summary"]["ttft_ms"]["p50"] == 12.0
    assert client.get("/api/experiments/missing").status_code == 404

    compare_response = client.get(
        "/api/compare_experiments",
        params={"baseline_experiment": "exp-base", "candidate_experiment": "exp-cand"},
    )
    assert compare_response.status_code == 200
    data = compare_response.json()
    assert data["passed"] is False
    assert data["missing_in_baseline"] == ["case-b"]
    assert data["matched_cases"][0]["case_id"] == "case-a"
    assert "ttft_p50_ms" in data["matched_cases"][0]["compare"]["regressions"]
    groups = {
        group["group"]: group for group in data["matched_cases"][0]["compare"]["component_diff"]
    }
    attention = {item["key"]: item for item in groups["attention"]["items"]}
    assert attention["backend"]["baseline"] == "fi"
    assert attention["backend"]["candidate"] == "fa"

    missing = client.get(
        "/api/compare_experiments",
        params={"baseline_experiment": "missing", "candidate_experiment": "exp-cand"},
    )
    assert missing.status_code == 404

    runs = client.get("/api/runs", params={"experiment_id": "exp-base"}).json()
    assert len(runs) == 2
    assert all(row["repeat_count"] == 2 for row in runs)
    assert {row["repeat_index"] for row in runs} == {0, 1}

    detail_run = client.get("/api/runs/base-r0").json()
    assert detail_run["repeat_count"] == 2
    assert detail_run["correctness_outputs"][0]["text"] == "ab"


def test_store_compare_uses_correctness_outputs(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "bench")
    store.save(_record("base", experiment_id="exp-1", output_text="ab", output_tokens=[1, 2]))
    store.save(_record("cand-bad", experiment_id="exp-2", output_text="ac", output_tokens=[1, 3]))
    store.save(_record("cand-ok", experiment_id="exp-3", output_text="ab", output_tokens=[1, 2]))
    client = TestClient(create_app(tmp_path))

    bad = client.get("/api/compare", params={"baseline": "base", "candidate": "cand-bad"}).json()
    assert bad["correctness"]["comparable"] is True
    assert bad["correctness"]["matched"] == 0
    assert bad["comparison_mode"] == "performance+correctness"
    assert bad["passed"] is False

    ok = client.get("/api/compare", params={"baseline": "base", "candidate": "cand-ok"}).json()
    assert ok["correctness"]["matched"] == 1
    assert ok["passed"] is True


def test_frontend_experiment_compare_assets() -> None:
    root = Path(__file__).resolve().parents[1]
    html = (root / "console" / "static" / "index.html").read_text(encoding="utf-8")
    js = (root / "console" / "static" / "app.js").read_text(encoding="utf-8")
    assert 'id="compare-mode"' in html
    assert 'id="compare-baseline-experiment"' in html
    assert "renderExperimentCompare" in js
    assert "/api/compare_experiments" in js
    assert "/api/experiments" in js
