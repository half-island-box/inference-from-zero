"""控制台：Runs 分页、删除记录（含 manifest/aggregate 清理）与 profiler trace 下载。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from console.server import create_app
from tools.benchkit import experiments, repeats
from tools.benchkit.schema import MetricSummary, RunMeta, RunRecord
from tools.benchkit.store import RunStore


def _record(
    run_id: str,
    *,
    experiment_id: str = "exp-1",
    case_id: str = "case-a",
    repeat_index: int = 0,
    repeat_count: int = 1,
    created_at: str = "2026-12-20T12:00:00Z",
    model: str = "Qwen/Qwen3-0.6B",
    trace: str | None = None,
) -> RunRecord:
    return RunRecord(
        meta=RunMeta(
            run_id=run_id,
            created_at=created_at,
            label="smoke",
            mode="serving",
            model=model,
            git_commit="abc1234",
        ),
        config={
            "profile": "smoke",
            "concurrency": 2,
            "profile_trace": trace,
        },
        summary=MetricSummary(
            ok=2,
            failed=0,
            total=2,
            wall_time_s=1.0,
            ttft_ms={"p50": 10.0, "p90": 10.0, "p95": 10.0, "p99": 10.0},
            output_throughput_tok_s=100.0,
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
            "model": {"id": model, "dtype": "bfloat16"},
            "attention": {"backend": "fi"},
            "kv_cache": {"management": "radix", "page_size": 16},
            "scheduler": {"policy": "prefill_first"},
            "parallelism": {"type": "single"},
            "cuda_graph": {"enabled": False},
        },
    )


def test_runs_pagination_and_filters(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "bench")
    for index in range(5):
        store.save(
            _record(
                f"run-{index}",
                model="m1" if index < 3 else "m2",
                created_at=f"2026-12-20T12:00:0{index}Z",
            )
        )
    client = TestClient(create_app(tmp_path))

    first = client.get("/api/runs", params={"page": 1, "per_page": 2})
    assert first.status_code == 200
    assert first.headers["X-Total-Count"] == "5"
    assert [row["run_id"] for row in first.json()] == ["run-4", "run-3"]

    second = client.get("/api/runs", params={"page": 2, "per_page": 2})
    assert second.headers["X-Total-Count"] == "5"
    assert [row["run_id"] for row in second.json()] == ["run-2", "run-1"]

    third = client.get("/api/runs", params={"page": 3, "per_page": 2})
    assert third.headers["X-Total-Count"] == "5"
    assert [row["run_id"] for row in third.json()] == ["run-0"]

    beyond = client.get("/api/runs", params={"page": 4, "per_page": 2})
    assert beyond.headers["X-Total-Count"] == "5"
    assert beyond.json() == []

    filtered = client.get("/api/runs", params={"page": 1, "per_page": 2, "model": "m1"})
    assert filtered.headers["X-Total-Count"] == "3"
    assert [row["run_id"] for row in filtered.json()] == ["run-2", "run-1"]

    # 原 page_size 过滤参数仍表示 KV page size，不与分页参数冲突
    page_size_filter = client.get("/api/runs", params={"page": 1, "per_page": 10, "page_size": 16})
    assert page_size_filter.headers["X-Total-Count"] == "5"
    assert len(page_size_filter.json()) == 5
    no_match = client.get("/api/runs", params={"page_size": 32})
    assert no_match.json() == []


def test_delete_run_cleans_store_manifest_aggregate_and_trace(tmp_path: Path) -> None:
    store_dir = tmp_path / "bench"
    store = RunStore(store_dir)
    trace = tmp_path / "trace.json"
    trace.write_text('{"traceEvents": []}', encoding="utf-8")
    records = [
        _record(
            "run-a-r0",
            experiment_id="exp-1",
            case_id="case-a",
            repeat_index=0,
            repeat_count=2,
            created_at="2026-12-20T12:00:00Z",
            trace=str(trace),
        ),
        _record(
            "run-a-r1",
            experiment_id="exp-1",
            case_id="case-a",
            repeat_index=1,
            repeat_count=2,
            created_at="2026-12-20T12:01:00Z",
        ),
        _record(
            "run-b-r0",
            experiment_id="exp-1",
            case_id="case-b",
            repeat_index=0,
            repeat_count=1,
            created_at="2026-12-20T12:02:00Z",
        ),
    ]
    for record in records:
        store.save(record)
    experiments.write_experiment_manifest(
        store_dir,
        {
            "experiment_id": "exp-1",
            "created_at": "2026-12-20T12:00:00Z",
            "profile": "smoke",
            "mode": "serving",
            "label": "smoke",
            "model": "Qwen/Qwen3-0.6B",
            "run_ids": [record.meta.run_id for record in records],
            "case_ids": ["case-a", "case-b"],
        },
    )
    repeats.write_aggregate(
        store_dir,
        repeats.aggregate_case([store.get("run-a-r0"), store.get("run-a-r1")]),  # type: ignore[list-item]
    )
    repeats.write_aggregate(store_dir, repeats.aggregate_case([store.get("run-b-r0")]))  # type: ignore[list-item]

    client = TestClient(create_app(tmp_path))
    detail = client.get("/api/runs/run-a-r0").json()
    assert detail["profile_trace"]["exists"] is True
    assert detail["profile_trace"]["url"] == "/api/runs/run-a-r0/profile_trace"
    trace_response = client.get("/api/runs/run-a-r0/profile_trace")
    assert trace_response.status_code == 200
    assert trace_response.json() == {"traceEvents": []}
    assert client.get("/api/runs/missing/profile_trace").status_code == 404

    response = client.delete("/api/runs/run-a-r0")
    assert response.status_code == 200
    assert response.json()["deleted"] is True
    assert response.json()["experiment_id"] == "exp-1"
    assert RunStore(store_dir).get("run-a-r0") is None
    assert not (store_dir / "runs" / "run-a-r0").exists()
    manifest = json.loads((store_dir / "experiments" / "exp-1.json").read_text(encoding="utf-8"))
    assert manifest["run_ids"] == ["run-a-r1", "run-b-r0"]
    assert manifest["case_ids"] == ["case-a", "case-b"]
    aggregate_path = repeats.aggregate_path(store_dir, "exp-1", "case-a")
    aggregate = repeats.RepeatAggregate.from_dict(
        json.loads(aggregate_path.read_text(encoding="utf-8"))
    )
    assert aggregate.run_ids == ["run-a-r1"]
    assert aggregate.repeat_count == 1
    assert client.delete("/api/runs/run-a-r0").status_code == 404

    assert client.delete("/api/runs/run-a-r1").status_code == 200
    assert not aggregate_path.exists()
    manifest = json.loads((store_dir / "experiments" / "exp-1.json").read_text(encoding="utf-8"))
    assert manifest["run_ids"] == ["run-b-r0"]
    assert manifest["case_ids"] == ["case-b"]

    assert client.delete("/api/runs/run-b-r0").status_code == 200
    assert not (store_dir / "experiments" / "exp-1.json").exists()
    assert not repeats.aggregate_path(store_dir, "exp-1", "case-b").exists()
    assert client.get("/api/experiments/exp-1").status_code == 404
    assert client.get("/api/experiments").json() == []


def test_delete_legacy_is_forbidden_and_empty_store_not_created(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path))
    assert client.delete("/api/runs/missing").status_code == 404
    assert not (tmp_path / "bench" / "runs.sqlite3").exists()

    golden = {
        "kind": "golden",
        "created_at": "2026-12-20T12:00:00Z",
        "meta": {"model": "Qwen/Qwen3-0.6B"},
        "cases": [
            {
                "id": "p00",
                "prompt": "x",
                "input_ids": [1],
                "output_ids": [2],
                "stop_reason": "length",
            }
        ],
    }
    path = tmp_path / "golden" / "Qwen__Qwen3-0.6B" / "golden.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(golden), encoding="utf-8")
    rows = client.get("/api/runs", params={"source": "legacy_json"}).json()
    assert len(rows) == 1
    legacy_id = rows[0]["run_id"]
    response = client.delete("/api/runs/" + legacy_id)
    assert response.status_code == 403
    assert "legacy_json" in response.json()["detail"]
    assert path.exists()


def test_frontend_pagination_and_delete_assets() -> None:
    root = Path(__file__).resolve().parents[1]
    html = (root / "console" / "static" / "index.html").read_text(encoding="utf-8")
    js = (root / "console" / "static" / "app.js").read_text(encoding="utf-8")
    for element_id in ("runs-prev", "runs-next", "runs-page-info", "runs-page-size"):
        assert f'id="{element_id}"' in html
    assert "loadRunsPage" in js
    assert "per_page" in js
    assert 'method: "DELETE"' in js
    assert "profile_trace" in js
    assert "correctness_outputs" in js
    assert "resetRunSelection" in js
    assert 'previousView === "compare"' in js
