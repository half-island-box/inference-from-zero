"""Gap 1：重复实验聚合（median/mean/min/max/std/cv）与 runner --repeats。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")

from fake_openai_server import fake_openai_server  # noqa: E402

from tools.benchkit import repeats, runner  # noqa: E402
from tools.benchkit.schema import MetricSummary, RunMeta, RunRecord  # noqa: E402
from tools.benchkit.store import RunStore  # noqa: E402


def _record(
    run_id: str,
    *,
    experiment_id: str = "exp-1",
    case_id: str = "case-1",
    repeat_index: int = 0,
    repeat_count: int = 1,
    ttft: float = 10.0,
    output_tput: float = 100.0,
    failed: int = 0,
    correctness: dict | None = None,
) -> RunRecord:
    return RunRecord(
        meta=RunMeta(
            run_id=run_id,
            created_at=f"2026-12-20T12:00:{repeat_index:02d}Z",
            label="serving",
            mode="serving",
            model="m",
            git_commit="abc1234",
        ),
        config={"concurrency": 2, "profile": "smoke"},
        summary=MetricSummary(
            ok=2 - failed,
            failed=failed,
            total=2,
            wall_time_s=1.0,
            ttft_ms={"p50": ttft, "p90": ttft, "p95": ttft, "p99": ttft},
            itl_ms={"p50": 2.0, "p90": 2.0, "p95": 2.0, "p99": 2.0},
            output_throughput_tok_s=output_tput,
            request_throughput_rps=10.0,
        ),
        experiment_id=experiment_id,
        case_id=case_id,
        repeat_index=repeat_index,
        repeat_count=repeat_count,
        correctness=correctness,
        correctness_outputs=[{"id": "p00", "text": "ab", "token_ids": [1, 2]}],
    )


def test_summarize_values_statistics() -> None:
    stat = repeats.summarize_values([10.0, 12.0, 14.0])
    assert stat is not None
    assert stat.n == 3
    assert stat.median == pytest.approx(12.0)
    assert stat.mean == pytest.approx(12.0)
    assert stat.min == 10.0 and stat.max == 14.0
    assert stat.std == pytest.approx(2.0)
    assert stat.cv == pytest.approx(2.0 / 12.0)
    assert repeats.summarize_values([]) is None
    assert repeats.summarize_values([None, "x", float("nan")]) is None
    single = repeats.summarize_values([5.0])
    assert single is not None and single.std == 0.0 and single.cv == 0.0


def test_aggregate_case_median_summary_and_variance() -> None:
    records = [
        _record("r0", repeat_index=0, repeat_count=3, ttft=10.0, output_tput=100.0),
        _record("r1", repeat_index=1, repeat_count=3, ttft=12.0, output_tput=110.0),
        _record("r2", repeat_index=2, repeat_count=3, ttft=14.0, output_tput=120.0),
    ]
    aggregate = repeats.aggregate_case(records)
    assert aggregate.experiment_id == "exp-1"
    assert aggregate.case_id == "case-1"
    assert aggregate.repeat_count == 3
    assert aggregate.run_ids == ["r0", "r1", "r2"]
    ttft_stat = aggregate.metrics["ttft_ms.p50"]
    assert ttft_stat["median"] == pytest.approx(12.0)
    assert ttft_stat["n"] == 3
    assert aggregate.summary["ttft_ms"]["p50"] == pytest.approx(12.0)
    assert aggregate.summary["ttft_ms"]["p95"] == pytest.approx(12.0)
    assert aggregate.summary["output_throughput_tok_s"] == pytest.approx(110.0)
    assert aggregate.summary["ok"] == 2
    assert any("ttft_ms.p50" in item for item in aggregate.variance_warnings)
    assert aggregate.correctness is None

    synthetic = repeats.aggregate_to_record(aggregate, records)
    assert synthetic.meta.run_id == "aggregate:exp-1:case-1"
    assert synthetic.repeat_count == 3
    assert synthetic.summary.ttft_ms["p50"] == pytest.approx(12.0)
    assert len(synthetic.correctness_outputs) == 1
    assert synthetic.summary.one_batch == {}


def test_aggregate_failures_and_correctness_rollup() -> None:
    records = [
        _record("r0", repeat_index=0, repeat_count=2, failed=0, correctness={"passed": True}),
        _record("r1", repeat_index=1, repeat_count=2, failed=1, correctness={"passed": False}),
    ]
    aggregate = repeats.aggregate_case(records)
    assert aggregate.repeat_count == 2
    assert aggregate.successful_runs == 1
    assert aggregate.failed_runs == 1
    assert aggregate.correctness is not None
    assert aggregate.correctness["passed"] is False
    assert aggregate.correctness["runs_checked"] == 2


def test_write_and_scan_aggregates(tmp_path: Path) -> None:
    aggregate = repeats.aggregate_case(
        [
            _record("r0", repeat_index=0, repeat_count=2),
            _record("r1", repeat_index=1, repeat_count=2),
        ]
    )
    path = repeats.write_aggregate(tmp_path, aggregate)
    assert path.exists()
    assert path.parent == tmp_path / "aggregates" / "exp-1"
    loaded = repeats.scan_aggregates(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].to_dict() == json.loads(json.dumps(aggregate.to_dict()))
    text = repeats.format_aggregate_summary(aggregate)
    assert "[aggregate]" in text and "n=2" in text


def test_runner_repeats_same_case_id_and_aggregate(tmp_path: Path) -> None:
    profile_path = tmp_path / "repeat.json"
    profile_path.write_text(
        json.dumps(
            {
                "name": "repeat-test",
                "mode": "serving",
                "server": {"model": "test-model"},
                "bench": {
                    "num_requests": 2,
                    "concurrency": 1,
                    "input_len": 8,
                    "output_len": 2,
                    "warmup": 0,
                    "sample_interval": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    bench_dir = tmp_path / "bench"
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.002) as server:
        rc = runner.main(
            [
                "--profile",
                str(profile_path),
                "--base-url",
                server.base_url,
                "--bench-dir",
                str(bench_dir),
                "--repeats",
                "3",
                "--experiment-id",
                "exp-repeat",
            ]
        )
    assert rc == 0
    store = RunStore(bench_dir)
    rows = store.list_runs()
    assert len(rows) == 3
    assert len({row["case_id"] for row in rows}) == 1
    assert {row["repeat_index"] for row in rows} == {0, 1, 2}
    assert {row["repeat_count"] for row in rows} == {3}
    assert {row["experiment_id"] for row in rows} == {"exp-repeat"}
    records = [store.get(row["run_id"]) for row in rows]
    assert all(record is not None for record in records)
    aggregate_files = list((bench_dir / "aggregates" / "exp-repeat").glob("*.json"))
    assert len(aggregate_files) == 1
    aggregate = repeats.RepeatAggregate.from_dict(
        json.loads(aggregate_files[0].read_text(encoding="utf-8"))
    )
    assert aggregate.repeat_count == 3
    assert aggregate.experiment_id == "exp-repeat"
    assert set(aggregate.run_ids) == {row["run_id"] for row in rows}
    manifest = json.loads(
        (bench_dir / "experiments" / "exp-repeat.json").read_text(encoding="utf-8")
    )
    assert manifest["repeats"] == 3
    assert len(manifest["run_ids"]) == 3
