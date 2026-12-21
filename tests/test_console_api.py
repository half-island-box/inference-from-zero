"""P4：Bench 控制台 API、静态前端与只读行为（CPU）。"""

from __future__ import annotations

import json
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


def _legacy_golden(
    kind: str,
    *,
    timing: str = "full",
    outputs: list[list[int]] | None = None,
    itl_scale: float = 1.0,
) -> dict:
    case_outputs = outputs or [[1, 2, 3], [4, 5, 6]]
    cases = []
    for index, output_ids in enumerate(case_outputs):
        case = {
            "id": f"p{index:02d}",
            "prompt": f"prompt {index}",
            "input_ids": [1, 2][: index + 1] + [3],
            "output_ids": output_ids,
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
        "created_at": "2026-12-20T13:00:00Z",
        "meta": {"model": "Qwen/Qwen3-0.6B", "page_size": 16},
        "sampling": {"max_tokens": 3},
        "prompt_source": "tests",
        "logits_file": "logits.npz",
        "cases": cases,
    }


def _legacy_hf_payload() -> dict:
    return {
        "kind": "bench",
        "backend": "hf",
        "created_at": "2026-12-20T12:30:00Z",
        "meta": {"model": "Qwen/Qwen3-0.6B"},
        "config": {"seed": 0},
        "summary": {
            "load": {"name": "short", "input_lens": [8], "output_lens": [3]},
            "requests": 1,
            "total_output_tokens": 3,
            "wall_s": 1.0,
            "ttft_ms": {"p50": 10.0, "p95": 10.0},
            "itl_ms": {"p50": 2.0, "p95": 2.0, "p99": 2.0},
            "throughput_output_tokens_per_s": 3.0,
            "peak_memory_gb": 0.5,
        },
        "per_request": [
            {"ttft_ms": 10.0, "itl_ms": [2.0, 2.0], "output_tokens": 3, "stop_reason": "length"}
        ],
    }


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_legacy_artifacts_listed_filtered_detailed_and_compared(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "bench")
    store.save(_run_record("run-store", created_at="2026-12-20T14:00:00Z"))

    continuous_path = tmp_path / "continuous" / "Qwen__M" / "golden.json"
    _write_json(continuous_path, _legacy_golden("continuous", timing="full"))
    (continuous_path.parent / "logits.npz").write_bytes(b"npz-bytes")
    _write_json(
        tmp_path / "radix_ps4" / "Qwen__M" / "golden.json",
        _legacy_golden("continuous", timing="full", itl_scale=10.0),
    )
    _write_json(
        tmp_path / "golden" / "Qwen__M" / "golden.json",
        _legacy_golden("golden", timing="none"),
    )
    _write_json(
        tmp_path / "paged" / "Qwen__M" / "golden.json",
        _legacy_golden("paged", timing="decode"),
    )
    _write_json(tmp_path / "bench" / "short_hf.json", _legacy_hf_payload())

    client = TestClient(create_app(tmp_path))
    rows = client.get("/api/runs", params={"limit": 200}).json()
    ids = {row["run_id"] for row in rows}
    assert "run-store" in ids
    assert {
        "legacy-continuous-continuous__Qwen__M",
        "legacy-continuous-radix_ps4__Qwen__M",
        "legacy-golden-golden__Qwen__M",
        "legacy-paged-paged__Qwen__M",
        "legacy-bench-hf-bench__short_hf",
    } <= ids
    assert len(rows) == 6

    legacy_rows = client.get("/api/runs", params={"source": "legacy_json"}).json()
    assert len(legacy_rows) == 5
    assert all(row["source"] == "legacy_json" for row in legacy_rows)
    bench_rows = client.get("/api/runs", params={"source": "bench_store"}).json()
    assert [row["run_id"] for row in bench_rows] == ["run-store"]

    assert len(client.get("/api/runs", params={"kind": "continuous"}).json()) == 2
    assert len(client.get("/api/runs", params={"kind": "golden"}).json()) == 1
    assert len(client.get("/api/runs", params={"kind": "paged"}).json()) == 1
    assert len(client.get("/api/runs", params={"kind": "bench-hf"}).json()) == 1
    assert len(client.get("/api/runs", params={"mode": "continuous"}).json()) == 2
    assert [
        row["run_id"] for row in client.get("/api/runs", params={"label": "radix_ps4"}).json()
    ] == ["legacy-continuous-radix_ps4__Qwen__M"]
    assert len(client.get("/api/runs", params={"tag": "legacy"}).json()) == 5
    assert len(client.get("/api/runs", params={"tag": "bench-hf"}).json()) == 1
    assert [
        row["run_id"] for row in client.get("/api/runs", params={"commit": "abc1234"}).json()
    ] == ["run-store"]

    detail = client.get("/api/runs/legacy-continuous-continuous__Qwen__M").json()
    assert detail["source"] == "legacy_json"
    assert detail["artifact_kind"] == "continuous"
    assert detail["capabilities"]["timing"] == "full"
    assert detail["capabilities"]["has_logits"] is True
    assert detail["logits"]["size_bytes"] == 9
    assert len(detail["cases"]) == 2
    assert detail["cases"][0]["output_ids"] == [1, 2, 3]
    assert len(detail["requests"]) == 2
    assert detail["config"]["source_path"] == "continuous/Qwen__M/golden.json"

    golden_detail = client.get("/api/runs/legacy-golden-golden__Qwen__M").json()
    assert golden_detail["capabilities"]["timing"] == "none"
    assert golden_detail["summary"]["ttft_ms"] == {}
    assert len(golden_detail["cases"]) == 2

    gold_vs_cont = client.get(
        "/api/compare",
        params={
            "baseline": "legacy-golden-golden__Qwen__M",
            "candidate": "legacy-continuous-continuous__Qwen__M",
        },
    )
    assert gold_vs_cont.status_code == 200
    data = gold_vs_cont.json()
    assert data["timing_comparable"] is False
    assert data["comparison_mode"] == "correctness_only"
    assert data["regressions"] == []
    assert data["correctness"]["matched"] == 2
    assert data["correctness"]["total"] == 2
    assert data["passed"] is True

    cont_vs_radix = client.get(
        "/api/compare",
        params={
            "baseline": "legacy-continuous-continuous__Qwen__M",
            "candidate": "legacy-continuous-radix_ps4__Qwen__M",
        },
    ).json()
    assert cont_vs_radix["timing_comparable"] is True
    assert cont_vs_radix["comparison_mode"] == "performance+correctness"
    assert cont_vs_radix["compatible"] is True
    assert cont_vs_radix["passed"] is False
    assert "itl_p50_ms" in cont_vs_radix["regressions"]
    assert cont_vs_radix["correctness"]["matched"] == 2

    store_vs_legacy = client.get(
        "/api/compare",
        params={
            "baseline": "run-store",
            "candidate": "legacy-continuous-continuous__Qwen__M",
        },
    ).json()
    assert store_vs_legacy["compatible"] is True
    assert store_vs_legacy["timing_comparable"] is True
    assert store_vs_legacy["comparison_mode"] == "performance"
    dimensions = store_vs_legacy["dimension_diff"]
    assert dimensions["model"]["same"] is True
    assert dimensions["source"] == {
        "baseline": "bench_store",
        "candidate": "legacy_json",
        "same": False,
    }
    assert dimensions["artifact_kind"] == {
        "baseline": "serving",
        "candidate": "continuous",
        "same": False,
    }
    assert dimensions["label"]["same"] is False

    store_vs_golden = client.get(
        "/api/compare",
        params={
            "baseline": "run-store",
            "candidate": "legacy-golden-golden__Qwen__M",
        },
    )
    assert store_vs_golden.status_code == 200
    golden_data = store_vs_golden.json()
    assert golden_data["compatible"] is False
    assert golden_data["comparison_mode"] == "none"
    assert any("no comparable metrics" in item for item in golden_data["incompatibilities"])


def _apply_v2_spec(
    record: RunRecord,
    *,
    experiment_id: str = "exp-1",
    case_id: str = "case-1",
    scenario: str = "interactive",
    concurrency: int = 1,
    input_len: int = 1024,
    output_len: int = 256,
    attention_backend: str = "fi",
    kv_management: str = "radix",
    scheduler_policy: str = "prefill_first",
    memory_ratio: float = 0.9,
    num_pages: int = 100,
    token_capacity: int = 1600,
    page_size: int = 16,
    model_quant: str = "none",
    kv_quant: str = "none",
    cuda_graph: bool = False,
) -> RunRecord:
    record.experiment_id = experiment_id
    record.case_id = case_id
    record.workload = {
        "scenario": scenario,
        "num_requests": record.summary.total,
        "concurrency": concurrency,
        "input_len": input_len,
        "output_len": output_len,
        "shared_prefix_len": 0,
        "cache_state": "none",
        "arrival_pattern": "closed_loop",
        "seed": 0,
        "warmup": 0,
        "sweep_axis": None,
        "requests_per_concurrency": None,
        "extra": {},
    }
    record.engine = {
        "model": {
            "id": record.meta.model,
            "dtype": "bfloat16",
            "quantization": {"method": model_quant, "bits": None, "group_size": None},
        },
        "attention": {
            "backend": attention_backend,
            "prefill_backend": attention_backend if attention_backend != "hybrid" else "fi",
            "decode_backend": attention_backend if attention_backend != "hybrid" else "fa",
            "page_size": page_size,
            "extra": {},
        },
        "kv_cache": {
            "management": kv_management,
            "prefix_cache_type": "radix" if kv_management == "radix" else "naive",
            "page_size": page_size,
            "num_pages": num_pages,
            "token_capacity": token_capacity,
            "memory_ratio": memory_ratio,
            "gpu_memory_utilization": memory_ratio,
            "quantization": {"method": kv_quant, "bits": None},
        },
        "scheduler": {
            "mode": "continuous_batching",
            "policy": scheduler_policy,
            "chunked_prefill": True,
            "max_extend_tokens": 2048,
            "max_running_req": 32,
            "pd_separation": {"enabled": False},
        },
        "parallelism": {
            "type": "single",
            "tp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "world_size": 1,
        },
        "cuda_graph": {
            "enabled": cuda_graph,
            "captured_batch_sizes": [],
            "max_capture_batch_size": None,
        },
    }
    record.environment = {
        "gpu_model": "RTX 3090",
        "gpu_count": 1,
        "gpu_total_memory_gb": 24.0,
        "torch_version": "2.11",
        "transformers_version": "4.57",
    }
    return record


def test_console_v2_dimension_filters_compare_diff_and_fairness(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "bench")
    base = _apply_v2_spec(
        _run_record("run-a", created_at="2026-12-21T10:00:00Z"),
        experiment_id="exp-1",
        case_id="c1",
        scenario="interactive",
        concurrency=1,
        input_len=1024,
        attention_backend="fi",
        kv_management="radix",
        scheduler_policy="prefill_first",
        memory_ratio=0.9,
        num_pages=100,
        page_size=16,
        token_capacity=1600,
    )
    cand = _apply_v2_spec(
        _run_record("run-b", created_at="2026-12-21T11:00:00Z", ttft=12.0),
        experiment_id="exp-2",
        case_id="c2",
        scenario="concurrency_sweep",
        concurrency=16,
        input_len=2048,
        attention_backend="fa",
        kv_management="paged",
        scheduler_policy="decode_first",
        memory_ratio=0.75,
        num_pages=200,
        page_size=32,
        token_capacity=6400,
    )
    same = _apply_v2_spec(
        _run_record("run-c", created_at="2026-12-21T12:00:00Z"),
        experiment_id="exp-1",
        case_id="c1-repeat",
        scenario="interactive",
        concurrency=1,
        input_len=1024,
        attention_backend="fi",
        kv_management="radix",
        scheduler_policy="prefill_first",
        memory_ratio=0.9,
        num_pages=100,
        page_size=16,
        token_capacity=1600,
    )
    for record in (base, cand, same):
        store.save(record)
    client = TestClient(create_app(tmp_path))

    def ids(**params) -> list[str]:
        return [row["run_id"] for row in client.get("/api/runs", params=params).json()]

    assert ids(scenario="interactive") == ["run-c", "run-a"]
    assert ids(experiment_id="exp-1") == ["run-c", "run-a"]
    assert ids(concurrency=16) == ["run-b"]
    assert ids(concurrency_min=2) == ["run-b"]
    assert ids(concurrency_max=4) == ["run-c", "run-a"]
    assert ids(input_len=2048) == ["run-b"]
    assert ids(attention_backend="fa") == ["run-b"]
    assert ids(kv_management="radix") == ["run-c", "run-a"]
    assert ids(scheduler_policy="decode_first") == ["run-b"]
    assert ids(memory_ratio_min=0.8) == ["run-c", "run-a"]
    assert ids(memory_ratio_max=0.8) == ["run-b"]
    assert ids(page_size=32) == ["run-b"]
    assert ids(num_pages=200) == ["run-b"]
    assert ids(token_capacity=1600) == ["run-c", "run-a"]
    assert ids(cuda_graph_enabled="false") == ["run-c", "run-b", "run-a"]

    detail = client.get("/api/runs/run-a").json()
    assert detail["workload"]["scenario"] == "interactive"
    assert detail["engine"]["attention"]["backend"] == "fi"
    assert detail["environment"]["gpu_model"] == "RTX 3090"
    assert detail["experiment_id"] == "exp-1"

    diff = client.get("/api/compare", params={"baseline": "run-a", "candidate": "run-b"}).json()
    groups = {group["group"]: group for group in diff["component_diff"]}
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
    workload_items = {item["key"]: item for item in groups["workload"]["items"]}
    assert workload_items["scenario"] == {
        "key": "scenario",
        "label": "场景",
        "baseline": "interactive",
        "candidate": "concurrency_sweep",
        "same": False,
    }
    assert workload_items["concurrency"]["same"] is False
    attention_items = {item["key"]: item for item in groups["attention"]["items"]}
    assert attention_items["backend"]["baseline"] == "fi"
    assert attention_items["backend"]["candidate"] == "fa"
    assert "工作负载/模型不一致" in diff["fairness_warning"]
    assert "并发不同" in diff["fairness_warning"]
    assert diff["dimension_diff"]["mode"]["same"] is True

    same_diff = client.get(
        "/api/compare", params={"baseline": "run-a", "candidate": "run-c"}
    ).json()
    assert same_diff["fairness_warning"] is None
