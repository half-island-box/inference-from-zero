"""Bench 数据协议：RunRecord / RequestRecord / MetricSummary 序列化往返。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tools.benchkit.schema import (
    SCHEMA_VERSION,
    MetricSummary,
    RequestRecord,
    RunMeta,
    RunRecord,
    format_utc,
    make_run_id,
)


def _sample_record() -> RunRecord:
    return RunRecord(
        meta=RunMeta(
            run_id="20261220T120000Z-abc1234-serving-c4-in128-out32",
            created_at="2026-12-20T12:00:00Z",
            label="serving",
            mode="serving",
            model="Qwen/Qwen3-0.6B",
            git_commit="abc1234 (dirty)",
            tags=["stage6", "baseline"],
            notes="hello",
        ),
        config={"concurrency": 4, "input_len": 128, "output_len": 32},
        summary=MetricSummary(
            ok=2,
            failed=0,
            total=2,
            wall_time_s=1.5,
            ttft_ms={"p50": 10.0, "p90": 20.0, "p99": 30.0},
            itl_ms={"p50": 2.0, "p90": 3.0, "p99": 4.0},
            tpot_ms={"p50": 2.5, "p90": 3.5, "p99": 4.5},
            e2el_ms={"p50": 100.0, "p90": 120.0, "p99": 140.0},
            input_tokens=20,
            output_tokens=64,
            output_throughput_tok_s=42.666,
            total_throughput_tok_s=56.0,
            request_throughput_rps=1.333,
            goodput={"good_requests": 2, "slo_attainment": 1.0},
        ),
        requests=[
            RequestRecord(
                index=0,
                ok=True,
                start_s=0.01,
                end_s=0.2,
                latency_ms=190.0,
                ttft_ms=25.0,
                itl_ms=[5.0, 6.0],
                output_tokens=3,
                input_tokens=10,
                finish_reason="length",
            ),
            RequestRecord(index=1, ok=False, error="timeout"),
        ],
        server_stats=[{"t_s": 0.0, "num_running_reqs": 1}],
        correctness={"matched": 2, "total": 2},
    )


def test_run_record_roundtrip_json() -> None:
    record = _sample_record()
    restored = RunRecord.from_json(record.to_json())
    assert restored == record
    assert restored.schema_version == SCHEMA_VERSION


def test_run_record_rejects_unknown_schema_version() -> None:
    data = _sample_record().to_dict()
    data["schema_version"] = SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="schema_version"):
        RunRecord.from_dict(data)

    data.pop("schema_version")
    with pytest.raises(ValueError, match="schema_version"):
        RunRecord.from_dict(data)


def test_make_run_id_is_deterministic_and_sanitized() -> None:
    created = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    run_id = make_run_id(
        created,
        "Serving Test",
        "e906eef (dirty)",
        {"c": 32, "in": 256, "out": 32},
    )
    assert run_id == "20261220T120000Z-e906eef-serving-test-c32-in256-out32"
    assert make_run_id(created, "serving", "unknown") == "20261220T120000Z-unknown-serving"
    assert make_run_id(created, "  ", "") == "20261220T120000Z-unknown-run"


def test_format_utc() -> None:
    dt = datetime(2026, 12, 20, 20, 0, 0, tzinfo=timezone.utc)
    assert format_utc(dt) == "2026-12-20T20:00:00Z"
    shifted = datetime(2026, 12, 21, 4, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    assert format_utc(shifted) == "2026-12-20T20:00:00Z"


def test_schema_v2_spec_fields_roundtrip() -> None:
    record = RunRecord(
        meta=RunMeta(
            run_id="run-v2",
            created_at="2026-12-21T00:00:00Z",
            label="interactive",
            mode="serving",
            model="Qwen/Qwen3-0.6B",
            source="bench_store",
            source_path=None,
        ),
        experiment_id="exp-1",
        case_id="c1-in1024-out256",
        workload={
            "scenario": "interactive",
            "num_requests": 2,
            "concurrency": 1,
            "input_len": 1024,
            "output_len": 256,
        },
        engine={"model": {"id": "Qwen/Qwen3-0.6B"}},
        environment={"gpu_model": "RTX 3090", "gpu_count": 1},
        requests=[
            RequestRecord(
                index=0,
                ok=True,
                cached_tokens=64,
                cache_phase="warm",
            )
        ],
    )
    restored = RunRecord.from_json(record.to_json())
    assert restored.experiment_id == "exp-1"
    assert restored.case_id == "c1-in1024-out256"
    assert restored.workload["scenario"] == "interactive"
    assert restored.engine["model"]["id"] == "Qwen/Qwen3-0.6B"
    assert restored.environment["gpu_count"] == 1
    assert restored.requests[0].cached_tokens == 64
    assert restored.requests[0].cache_phase == "warm"

    legacy = record.to_dict()
    legacy["schema_version"] = 1
    with pytest.raises(ValueError, match="schema_version"):
        RunRecord.from_dict(legacy)
