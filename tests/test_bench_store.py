"""RunStore：SQLite + 产物文件的保存、读取、筛选与覆盖。"""

from __future__ import annotations

from pathlib import Path

from tools.benchkit.schema import MetricSummary, RequestRecord, RunMeta, RunRecord
from tools.benchkit.store import RunStore


def _make_record(
    run_id: str,
    *,
    created_at: str = "2026-12-20T12:00:00Z",
    model: str = "Qwen/Qwen3-0.6B",
    label: str = "serving",
    tags: list[str] | None = None,
    ok: int = 2,
) -> RunRecord:
    return RunRecord(
        meta=RunMeta(
            run_id=run_id,
            created_at=created_at,
            label=label,
            mode="serving",
            model=model,
            git_commit="abc1234",
            tags=tags or [],
            notes="note",
        ),
        config={"concurrency": 2, "input_len": 16, "output_len": 4},
        summary=MetricSummary(
            ok=ok,
            failed=0,
            total=ok,
            wall_time_s=1.0,
            ttft_ms={"p50": 10.0, "p90": 12.0, "p99": 15.0},
            itl_ms={"p50": 2.0, "p90": 3.0, "p99": 4.0},
            tpot_ms={"p50": 2.5, "p90": 3.5, "p99": 4.5},
            e2el_ms={"p50": 50.0, "p90": 60.0, "p99": 70.0},
            input_tokens=32,
            output_tokens=64,
            output_throughput_tok_s=64.0,
            total_throughput_tok_s=96.0,
            request_throughput_rps=2.0,
            goodput={"good_requests": ok, "slo_attainment": 1.0},
        ),
        requests=[
            RequestRecord(
                index=0,
                ok=True,
                latency_ms=50.0,
                ttft_ms=10.0,
                itl_ms=[2.0, 3.0],
                output_tokens=3,
            )
        ],
        server_stats=[{"t_s": 0.0, "num_running_reqs": 1}],
        correctness={"matched": 1, "total": 1},
    )


def test_save_get_roundtrip_and_artifacts(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    record = _make_record("run-a", tags=["stage6", "baseline"])
    artifact_dir = store.save(record)

    assert artifact_dir == tmp_path / "runs" / "run-a"
    for name in ("config.json", "metrics.json", "requests.jsonl", "server_stats.jsonl"):
        assert (artifact_dir / name).exists()
    assert store.db_path.exists()

    restored = store.get("run-a")
    assert restored is not None
    assert restored == record
    assert store.get("missing") is None


def test_list_runs_filters_and_order(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.save(_make_record("run-old", created_at="2026-12-19T12:00:00Z", model="m1", tags=["a"]))
    store.save(
        _make_record(
            "run-new",
            created_at="2026-12-20T12:00:00Z",
            model="m2",
            label="offline",
            tags=["b"],
        )
    )
    store.save(
        _make_record("run-mid", created_at="2026-12-20T00:00:00Z", model="m1", tags=["a", "b"])
    )

    all_runs = store.list_runs()
    assert [run["run_id"] for run in all_runs] == ["run-new", "run-mid", "run-old"]
    assert all_runs[0]["tags"] == ["b"]
    assert all_runs[0]["ttft_p50_ms"] == 10.0
    assert all_runs[0]["output_throughput_tok_s"] == 64.0

    assert [r["run_id"] for r in store.list_runs(model="m1")] == ["run-mid", "run-old"]
    assert [r["run_id"] for r in store.list_runs(label="offline")] == ["run-new"]
    assert [r["run_id"] for r in store.list_runs(tag="b")] == ["run-new", "run-mid"]
    assert [r["run_id"] for r in store.list_runs(limit=1)] == ["run-new"]


def test_resave_replaces_existing_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.save(_make_record("run-a", ok=2))
    store.save(_make_record("run-a", ok=5))

    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["ok"] == 5


def test_steady_state_persistence_and_legacy_migration(tmp_path: Path) -> None:
    import sqlite3

    # 模拟 P1/P2 的旧库（缺少 steady_state 三列）
    db_path = tmp_path / "runs.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE runs (
            run_id TEXT PRIMARY KEY,
            schema_version INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            label TEXT NOT NULL,
            mode TEXT NOT NULL,
            model TEXT NOT NULL,
            git_commit TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            config_json TEXT NOT NULL,
            summary_json TEXT NOT NULL,
            artifact_dir TEXT NOT NULL,
            ok INTEGER NOT NULL,
            failed INTEGER NOT NULL,
            total INTEGER NOT NULL,
            ttft_p50_ms REAL,
            ttft_p99_ms REAL,
            itl_p50_ms REAL,
            itl_p99_ms REAL,
            tpot_p50_ms REAL,
            e2el_p50_ms REAL,
            output_throughput_tok_s REAL,
            request_throughput_rps REAL,
            wall_time_s REAL,
            peak_memory_gb REAL
        )
        """)
    conn.commit()
    conn.close()

    store = RunStore(tmp_path)
    record = _make_record("run-steady")
    record.summary.steady_state_output_throughput_tok_s = 42.5
    record.summary.steady_state_duration_s = 0.5
    record.summary.steady_state_tokens = 21.25
    store.save(record)

    rows = store.list_runs()
    assert rows[0]["steady_state_output_throughput_tok_s"] == 42.5
    assert rows[0]["steady_state_duration_s"] == 0.5
    assert rows[0]["steady_state_tokens"] == 21.25
    restored = store.get("run-steady")
    assert restored is not None
    assert restored.summary.steady_state_output_throughput_tok_s == 42.5
    assert restored.summary.steady_state_tokens == 21.25


def _v2_record(run_id: str, **dimensions) -> RunRecord:
    workload = {
        "scenario": dimensions.get("scenario", "interactive"),
        "num_requests": 4,
        "concurrency": dimensions.get("concurrency", 1),
        "input_len": dimensions.get("input_len", 1024),
        "output_len": 256,
        "shared_prefix_len": 0,
        "cache_state": "none",
    }
    engine = {
        "model": {
            "id": "Qwen/Qwen3-0.6B",
            "dtype": "bfloat16",
            "quantization": {"method": dimensions.get("model_quant", "none")},
        },
        "attention": {
            "backend": dimensions.get("attention_backend", "fi"),
            "prefill_backend": "fi",
            "decode_backend": "fi",
            "page_size": 16,
        },
        "kv_cache": {
            "management": dimensions.get("kv_management", "radix"),
            "prefix_cache_type": "radix",
            "page_size": 16,
            "num_pages": dimensions.get("num_pages", 100),
            "token_capacity": 1600,
            "memory_ratio": dimensions.get("memory_ratio", 0.9),
            "quantization": {"method": "none"},
        },
        "scheduler": {
            "mode": "continuous_batching",
            "policy": dimensions.get("scheduler_policy", "prefill_first"),
            "chunked_prefill": True,
            "max_extend_tokens": 2048,
            "max_running_req": 32,
            "pd_separation": {"enabled": False},
        },
        "parallelism": {"type": "single", "tp_size": 1, "dp_size": 1, "pp_size": 1},
        "cuda_graph": {
            "enabled": dimensions.get("cuda_graph", False),
            "captured_batch_sizes": [],
            "max_capture_batch_size": None,
        },
    }
    record = _make_record(run_id)
    record.experiment_id = dimensions.get("experiment_id", "exp-1")
    record.case_id = f"{run_id}-case"
    record.workload = workload
    record.engine = engine
    record.environment = {"gpu_model": "RTX 3090", "gpu_count": 1}
    return record


def test_v2_dimensions_save_get_and_filters(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.save(
        _v2_record(
            "run-a",
            scenario="interactive",
            concurrency=1,
            attention_backend="fi",
            kv_management="radix",
            memory_ratio=0.9,
            num_pages=100,
        )
    )
    store.save(
        _v2_record(
            "run-b",
            scenario="concurrency_sweep",
            concurrency=16,
            attention_backend="fa",
            kv_management="paged",
            memory_ratio=0.75,
            num_pages=200,
            scheduler_policy="decode_first",
            experiment_id="exp-2",
        )
    )
    restored = store.get("run-a")
    assert restored is not None
    assert restored.experiment_id == "exp-1"
    assert restored.workload["scenario"] == "interactive"
    assert restored.engine["attention"]["backend"] == "fi"
    assert restored.environment["gpu_model"] == "RTX 3090"

    def ids(**filters) -> list[str]:
        return [row["run_id"] for row in store.list_runs(limit=None, **filters)]

    assert ids(experiment_id="exp-2") == ["run-b"]
    assert ids(scenario="interactive") == ["run-a"]
    assert ids(concurrency=16) == ["run-b"]
    assert ids(concurrency_min=2) == ["run-b"]
    assert ids(concurrency_max=4) == ["run-a"]
    assert ids(attention_backend="fa") == ["run-b"]
    assert ids(kv_management="radix") == ["run-a"]
    assert sorted(ids(prefix_cache_type="radix")) == ["run-a", "run-b"]
    assert ids(scheduler_policy="decode_first") == ["run-b"]
    assert ids(memory_ratio_min=0.8) == ["run-a"]
    assert ids(memory_ratio_max=0.8) == ["run-b"]
    assert ids(num_pages=200) == ["run-b"]
    assert sorted(ids(model_quant="none")) == ["run-a", "run-b"]
    assert sorted(ids(kv_quant="none")) == ["run-a", "run-b"]
    assert sorted(ids(cuda_graph_enabled=False)) == ["run-a", "run-b"]
    assert ids(cuda_graph_enabled=True) == []
    assert sorted(ids(token_capacity=1600)) == ["run-a", "run-b"]
