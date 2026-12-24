"""Gap 2：实验 manifest、case 匹配、实验级对比与 runner --baseline-experiment。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.benchkit import compare, experiments, runner
from tools.benchkit.schema import MetricSummary, RunMeta, RunRecord
from tools.benchkit.store import RunStore


def _experiment_record(
    run_id: str,
    *,
    experiment_id: str,
    case_id: str,
    repeat_index: int = 0,
    repeat_count: int = 1,
    created_at: str = "2026-12-20T12:00:00Z",
    ttft: float = 10.0,
    output_tput: float = 100.0,
    model: str = "m",
    concurrency: int = 2,
    attention_backend: str = "fi",
    mode: str = "serving",
) -> RunRecord:
    return RunRecord(
        meta=RunMeta(
            run_id=run_id,
            created_at=created_at,
            label="smoke",
            mode=mode,
            model=model,
            git_commit="abc1234",
        ),
        config={"profile": "smoke", "concurrency": concurrency, "model": model},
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
            "concurrency": concurrency,
            "input_len": 16,
            "output_len": 4,
            "num_requests": 2,
            "shared_prefix_len": 0,
            "cache_state": "none",
        },
        engine={
            "model": {"id": model, "dtype": "bfloat16", "quantization": {"method": "none"}},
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
    )


def _seed_experiment(
    store: RunStore,
    experiment_id: str,
    *,
    ttft: float = 10.0,
    output_tput: float = 100.0,
    cases: tuple[str, ...] = ("case-a", "case-b"),
    repeats: int = 2,
    created_at: str = "2026-12-20T12:00:00Z",
    attention_backend: str = "fi",
    concurrency: int = 2,
) -> None:
    for case_id in cases:
        for index in range(repeats):
            record = _experiment_record(
                f"{experiment_id}-{case_id}-r{index}",
                experiment_id=experiment_id,
                case_id=case_id,
                repeat_index=index,
                repeat_count=repeats,
                created_at=created_at,
                ttft=ttft + index,
                output_tput=output_tput,
                attention_backend=attention_backend,
                concurrency=concurrency,
            )
            store.save(record)


def test_list_experiments_manifest_and_detail(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    _seed_experiment(store, "exp-a", created_at="2026-12-20T12:00:00Z")
    _seed_experiment(store, "exp-b", created_at="2026-12-21T12:00:00Z", cases=("case-a",))
    experiments.write_experiment_manifest(
        tmp_path,
        {
            "experiment_id": "exp-b",
            "created_at": "2026-12-21T12:00:00Z",
            "profile": "smoke",
            "mode": "serving",
            "label": "smoke",
            "model": "m",
            "repeats": 2,
            "tags": ["ci"],
        },
    )
    listed = experiments.list_experiments(store)
    assert [item["experiment_id"] for item in listed] == ["exp-b", "exp-a"]
    exp_a = next(item for item in listed if item["experiment_id"] == "exp-a")
    assert exp_a["case_count"] == 2
    assert exp_a["run_count"] == 4
    assert exp_a["repeats"] == 2
    assert exp_a["profile"] == "smoke"
    exp_b = next(item for item in listed if item["experiment_id"] == "exp-b")
    assert exp_b["has_manifest"] is True
    assert exp_b["tags"] == ["ci"]

    detail = experiments.get_experiment_detail(store, "exp-a")
    assert detail is not None
    assert [case["case_id"] for case in detail["cases"]] == ["case-a", "case-b"]
    assert detail["cases"][0]["repeat_count"] == 2
    assert detail["cases"][0]["summary"]["ttft_ms"]["p50"] == pytest.approx(10.5)
    assert experiments.get_experiment_detail(store, "missing") is None


def test_compare_experiments_matches_cases_and_reports_missing(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    _seed_experiment(store, "exp-base", ttft=10.0, output_tput=100.0, attention_backend="fi")
    _seed_experiment(
        store,
        "exp-cand",
        ttft=12.0,
        output_tput=80.0,
        cases=("case-a", "case-b", "case-c"),
        attention_backend="fa",
        created_at="2026-12-21T12:00:00Z",
    )
    result = experiments.compare_experiments(store, "exp-base", "exp-cand")
    assert result["passed"] is False
    assert result["exit_code"] == 1
    assert result["missing_in_baseline"] == ["case-c"]
    assert result["missing_in_candidate"] == []
    assert len(result["matched_cases"]) == 2
    first = result["matched_cases"][0]
    assert first["case_id"] == "case-a"
    assert first["baseline_repeat_count"] == 2
    assert first["candidate_repeat_count"] == 2
    assert first["compare"]["regressions"]
    assert "ttft_p50_ms" in first["compare"]["regressions"]
    assert "output_throughput_tok_s" in first["compare"]["regressions"]
    groups = {group["group"]: group for group in first["compare"]["component_diff"]}
    attention = {item["key"]: item for item in groups["attention"]["items"]}
    assert attention["backend"]["baseline"] == "fi"
    assert attention["backend"]["candidate"] == "fa"
    table = experiments.format_experiment_compare(result)
    assert "Experiment Compare" in table and "case-c" in table and "FAIL" in table


def test_compare_experiments_detects_unfair_workload(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    _seed_experiment(store, "exp-base", concurrency=2)
    _seed_experiment(store, "exp-cand", concurrency=8, created_at="2026-12-21T12:00:00Z")
    result = experiments.compare_experiments(store, "exp-base", "exp-cand")
    case = result["matched_cases"][0]
    assert any("workload.concurrency" in item for item in case["fairness_warnings"])
    assert "工作负载/模型不一致" in (case["compare"].get("fairness_warning") or "")


def test_resolve_latest_and_compare_cli(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    store = RunStore(tmp_path)
    _seed_experiment(store, "exp-base", ttft=10.0, created_at="2026-12-20T12:00:00Z")
    _seed_experiment(store, "exp-cand", ttft=10.0, created_at="2026-12-21T12:00:00Z")
    assert experiments.resolve_experiment_id(store, "exp-base") == "exp-base"
    assert experiments.resolve_experiment_id(store, "missing") is None
    assert experiments.resolve_experiment_id(store, "latest") == "exp-cand"
    assert (
        experiments.resolve_experiment_id(store, "latest", exclude_experiment_id="exp-cand")
        == "exp-base"
    )
    assert experiments.resolve_experiment_id(store, "latest:smoke") == "exp-cand"
    assert experiments.resolve_experiment_id(store, "latest:other") is None

    log_path = tmp_path / "log.md"
    rc = compare.main(
        [
            "--bench-dir",
            str(tmp_path),
            "--baseline-experiment",
            "exp-base",
            "--candidate-experiment",
            "exp-cand",
            "--append-log",
            "--log-path",
            str(log_path),
            "--log-stage",
            "8",
            "--log-note",
            "exp compare",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    log_text = log_path.read_text(encoding="utf-8")
    assert "exp-cand" in log_text and "exp compare" in log_text

    rc = compare.main(
        [
            "--bench-dir",
            str(tmp_path),
            "--baseline-experiment",
            "exp-base",
            "--candidate-experiment",
            "missing",
        ]
    )
    assert rc == 1
    assert compare.main(["--bench-dir", str(tmp_path), "--list-experiments"]) == 0
    assert "exp-base" in capsys.readouterr().out


def test_runner_baseline_experiment_latest(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("aiohttp")
    from fake_openai_server import fake_openai_server

    profile_path = tmp_path / "exp-run.json"
    profile_path.write_text(
        json.dumps(
            {
                "name": "exp-run",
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
                "repeats": 2,
            }
        ),
        encoding="utf-8",
    )
    bench_dir = tmp_path / "bench"
    common = ["--profile", str(profile_path), "--bench-dir", str(bench_dir)]
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        assert (
            runner.main(common + ["--base-url", server.base_url, "--experiment-id", "exp-base"])
            == 0
        )
    capsys.readouterr()
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.02) as server:
        rc = runner.main(
            common
            + [
                "--base-url",
                server.base_url,
                "--experiment-id",
                "exp-cand",
                "--baseline-experiment",
                "latest:exp-run",
            ]
        )
    out = capsys.readouterr().out
    assert rc == 1
    assert "Experiment Compare" in out
    assert "FAIL" in out
    manifest = json.loads((bench_dir / "experiments" / "exp-cand.json").read_text(encoding="utf-8"))
    assert manifest["baseline_experiment_id"] == "exp-base"
    assert manifest["baseline_selector"] == "latest:exp-run"
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        rc = runner.main(
            common
            + [
                "--base-url",
                server.base_url,
                "--bench-dir",
                str(tmp_path / "bench2"),
                "--baseline",
                "exp-base",
                "--baseline-experiment",
                "latest",
            ]
        )
    assert rc == 1
    assert "mutually exclusive" in capsys.readouterr().err
