"""P4：Bench 控制台 API、静态前端与只读行为（CPU）。"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from console.server import create_app, parse_args
from tools.benchkit.schema import MetricSummary, RequestRecord, RunMeta, RunRecord
from tools.benchkit.store import RunStore

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "console" / "static"


def _run_record(
    run_id: str,
    *,
    model: str = "Qwen/Qwen3-0.6B",
    mode: str = "serving",
    label: str = "smoke",
    created_at: str = "2026-12-20T12:00:00Z",
    tags: list[str] | None = None,
    config: dict | None = None,
    ttft: float = 10.0,
    itl: float = 2.0,
    output_tput: float = 100.0,
    steady: float = 50.0,
    failed: int = 0,
) -> RunRecord:
    return RunRecord(
        meta=RunMeta(
            run_id=run_id,
            created_at=created_at,
            label=label,
            mode=mode,
            model=model,
            git_commit="abc1234",
            tags=tags or [],
            notes="note",
        ),
        config=config or {"concurrency": 2, "input_len": 16, "base_url": "http://a"},
        summary=MetricSummary(
            ok=4 - failed,
            failed=failed,
            total=4,
            wall_time_s=1.0,
            ttft_ms={"p50": ttft, "p90": ttft, "p99": ttft * 1.5},
            itl_ms={"p50": itl, "p90": itl, "p99": itl * 1.5},
            tpot_ms={"p50": 2.5, "p90": 3.0, "p99": 4.0},
            e2el_ms={"p50": 20.0, "p90": 25.0, "p99": 30.0},
            input_tokens=64,
            output_tokens=128,
            output_throughput_tok_s=output_tput,
            total_throughput_tok_s=output_tput * 1.5,
            request_throughput_rps=4.0,
            goodput={"good_requests": 4, "slo_attainment": 1.0, "request_goodput_rps": 4.0},
            peak_memory_gb=1.5,
            steady_state_output_throughput_tok_s=steady,
            steady_state_duration_s=0.5,
            steady_state_tokens=25.0,
        ),
        requests=[
            RequestRecord(
                index=0,
                ok=True,
                start_s=0.0,
                end_s=0.1,
                latency_ms=100.0,
                ttft_ms=ttft,
                itl_ms=[itl, itl],
                output_tokens=3,
                input_tokens=16,
                finish_reason="length",
            )
        ],
        server_stats=[
            {
                "t_s": 0.0,
                "num_running_reqs": 1,
                "num_waiting_reqs": 0,
                "kv_used_pages": 5,
                "kv_cache_pages": 2,
                "prefix_cache_hit_rate": 0.0,
                "gpu_memory_reserved_bytes": 1024**3,
            },
            {
                "t_s": 0.1,
                "num_running_reqs": 2,
                "num_waiting_reqs": 1,
                "kv_used_pages": 8,
                "kv_cache_pages": 4,
                "prefix_cache_hit_rate": 0.25,
                "gpu_memory_reserved_bytes": 2 * 1024**3,
            },
        ],
        correctness={"matched": 4, "total": 4},
    )


def test_health_runs_filters_and_detail(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.save(
        _run_record(
            "run-serving",
            tags=["smoke", "ci"],
            created_at="2026-12-20T12:00:00Z",
        )
    )
    store.save(
        _run_record(
            "run-offline",
            model="other-model",
            mode="offline",
            label="offline",
            tags=["offline"],
            created_at="2026-12-19T12:00:00Z",
        )
    )
    client = TestClient(create_app(tmp_path))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["has_store"] is True

    runs = client.get("/api/runs")
    assert runs.status_code == 200
    rows = runs.json()
    assert [row["run_id"] for row in rows] == ["run-serving", "run-offline"]
    assert rows[0]["summary"]["goodput"]["slo_attainment"] == 1.0
    assert rows[0]["tags"] == ["smoke", "ci"]

    assert [
        r["run_id"] for r in client.get("/api/runs", params={"model": "other-model"}).json()
    ] == ["run-offline"]
    assert [r["run_id"] for r in client.get("/api/runs", params={"label": "smoke"}).json()] == [
        "run-serving"
    ]
    assert [r["run_id"] for r in client.get("/api/runs", params={"mode": "offline"}).json()] == [
        "run-offline"
    ]
    assert [r["run_id"] for r in client.get("/api/runs", params={"commit": "abc1234"}).json()] == [
        "run-serving",
        "run-offline",
    ]
    assert [r["run_id"] for r in client.get("/api/runs", params={"commit": "none"}).json()] == []
    assert [r["run_id"] for r in client.get("/api/runs", params={"tag": "ci"}).json()] == [
        "run-serving"
    ]
    assert len(client.get("/api/runs", params={"limit": 1}).json()) == 1
    assert client.get("/api/runs", params={"limit": 0}).status_code == 422

    detail = client.get("/api/runs/run-serving")
    assert detail.status_code == 200
    payload = detail.json()
    assert payload["meta"]["run_id"] == "run-serving"
    assert payload["config"]["concurrency"] == 2
    assert len(payload["requests"]) == 1
    assert len(payload["server_stats"]) == 2
    assert payload["correctness"] == {"matched": 4, "total": 4}
    assert client.get("/api/runs/missing").status_code == 404


def test_compare_endpoint_and_thresholds(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.save(_run_record("base", ttft=10.0, output_tput=100.0))
    store.save(
        _run_record(
            "cand",
            ttft=12.0,
            output_tput=85.0,
            created_at="2026-12-20T13:00:00Z",
            config={"concurrency": 4, "input_len": 16, "base_url": "http://b"},
        )
    )
    store.save(
        _run_record(
            "other-model",
            model="other",
            ttft=10.0,
            created_at="2026-12-20T14:00:00Z",
        )
    )
    client = TestClient(create_app(tmp_path))

    response = client.get("/api/compare", params={"baseline": "base", "candidate": "cand"})
    assert response.status_code == 200
    data = response.json()
    assert data["passed"] is False
    assert data["compatible"] is True
    assert "ttft_p50_ms" in data["regressions"]
    assert "output_throughput_tok_s" in data["regressions"]
    assert data["baseline_meta"]["run_id"] == "base"
    assert data["candidate_meta"]["run_id"] == "cand"
    assert data["baseline_correctness"] == {"matched": 4, "total": 4}
    assert data["config_diff"]["concurrency"] == {"baseline": 2, "candidate": 4}

    relaxed = client.get(
        "/api/compare",
        params={
            "baseline": "base",
            "candidate": "cand",
            "latency_threshold": 0.5,
            "throughput_threshold": 0.5,
        },
    )
    assert relaxed.status_code == 200
    assert relaxed.json()["passed"] is True

    incompatible = client.get(
        "/api/compare", params={"baseline": "base", "candidate": "other-model"}
    )
    assert incompatible.status_code == 200
    assert incompatible.json()["compatible"] is False
    assert incompatible.json()["passed"] is False
    assert incompatible.json()["incompatibilities"]

    assert (
        client.get("/api/compare", params={"baseline": "missing", "candidate": "cand"}).status_code
        == 404
    )
    assert (
        client.get("/api/compare", params={"baseline": "base", "candidate": "missing"}).status_code
        == 404
    )
    assert client.get("/api/compare", params={"baseline": "base"}).status_code == 422


def test_default_root_resolves_out_and_nested_bench(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "bench")
    store.save(_run_record("run-nested"))
    client = TestClient(create_app(tmp_path))
    health = client.get("/api/health").json()
    assert health["has_store"] is True
    assert health["store_dir"] == str(tmp_path / "bench")
    assert [row["run_id"] for row in client.get("/api/runs").json()] == ["run-nested"]
    assert client.get("/api/runs/run-nested").status_code == 200

    direct = tmp_path / "direct"
    RunStore(direct).save(_run_record("run-direct"))
    direct_client = TestClient(create_app(direct))
    assert [row["run_id"] for row in direct_client.get("/api/runs").json()] == ["run-direct"]


def test_empty_bench_dir_is_readonly(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    client = TestClient(create_app(empty))
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["has_store"] is False
    assert client.get("/api/runs").json() == []
    assert client.get("/api/runs/x").status_code == 404
    assert client.get("/api/compare", params={"baseline": "a", "candidate": "b"}).status_code == 404
    assert not (empty / "runs.sqlite3").exists()


def test_static_frontend_assets() -> None:
    client = TestClient(create_app("out/bench"))
    index = client.get("/")
    assert index.status_code == 200
    assert "Bench Console" in index.text
    assert "/static/app.js" in index.text
    assert "/static/styles.css" in index.text

    script = client.get("/static/app.js")
    assert script.status_code == 200
    assert "createGroupedBarChart" in script.text
    assert "fetch(" in script.text

    styles = client.get("/static/styles.css")
    assert styles.status_code == 200
    assert "--series-1" in styles.text
    assert "prefers-color-scheme: dark" in styles.text


def test_frontend_js_syntax_and_dom_ids() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([^"]+)"', html))
    referenced = set(re.findall(r'\$\("#([a-zA-Z0-9_-]+)"\)', js))
    assert referenced <= ids, f"missing DOM ids: {sorted(referenced - ids)}"

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    subprocess.run([node, "--check", str(STATIC_DIR / "app.js")], check=True)


def test_cli_parse_args() -> None:
    defaults = parse_args([])
    assert defaults.bench_dir == Path("out")
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8000
    custom = parse_args(["--bench-dir", "/tmp/bench", "--host", "0.0.0.0", "--port", "9000"])
    assert custom.bench_dir == Path("/tmp/bench")
    assert custom.host == "0.0.0.0"
    assert custom.port == 9000
