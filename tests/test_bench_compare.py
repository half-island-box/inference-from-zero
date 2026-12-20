"""P3：基线对比、回归阈值、配置签名与 latest 解析（CPU）。"""

from __future__ import annotations

from pathlib import Path

from tools.benchkit import compare
from tools.benchkit.schema import MetricSummary, RunMeta, RunRecord
from tools.benchkit.store import RunStore


def _record(
    run_id: str,
    *,
    model: str = "Qwen/Qwen3-0.6B",
    mode: str = "serving",
    created_at: str = "2026-12-20T12:00:00Z",
    config: dict | None = None,
    ttft: float = 10.0,
    itl: float = 2.0,
    tpot: float = 2.5,
    e2el: float = 20.0,
    output_tput: float = 100.0,
    request_rps: float = 10.0,
    steady: float | None = 50.0,
    ok: int = 4,
    failed: int = 0,
    goodput: dict | None = None,
) -> RunRecord:
    return RunRecord(
        meta=RunMeta(
            run_id=run_id,
            created_at=created_at,
            label="serving",
            mode=mode,
            model=model,
            git_commit="abc1234",
        ),
        config=config or {"concurrency": 2, "input_len": 16, "base_url": "http://a"},
        summary=MetricSummary(
            ok=ok,
            failed=failed,
            total=ok + failed,
            wall_time_s=1.0,
            ttft_ms={"p50": ttft, "p90": ttft, "p99": ttft},
            itl_ms={"p50": itl, "p90": itl, "p99": itl},
            tpot_ms={"p50": tpot, "p90": tpot, "p99": tpot},
            e2el_ms={"p50": e2el, "p90": e2el, "p99": e2el},
            input_tokens=64,
            output_tokens=128,
            output_throughput_tok_s=output_tput,
            total_throughput_tok_s=output_tput * 1.5,
            request_throughput_rps=request_rps,
            goodput=goodput,
            steady_state_output_throughput_tok_s=steady,
        ),
    )


def test_compare_pass_and_metric_table() -> None:
    base = _record("base", goodput={"request_goodput_rps": 5.0})
    cand = _record("cand", goodput={"request_goodput_rps": 5.0})
    result = compare.compare_runs(base, cand)
    assert result.passed
    assert result.compatible
    assert result.regressions == []
    assert result.config_diff == {}
    names = [metric.name for metric in result.metrics]
    assert "ttft_p50_ms" in names
    assert "output_throughput_tok_s" in names
    assert "steady_state_output_throughput_tok_s" in names
    assert "failed" in names
    table = compare.format_compare_table(result)
    assert "PASS" in table
    assert "output_throughput_tok_s" in table

    data = result.to_dict()
    assert data["passed"] is True
    assert data["baseline_run_id"] == "base"


def test_latency_and_throughput_regression_thresholds() -> None:
    base = _record("base")

    latency_bad = _record("latency-bad", ttft=12.0)
    result = compare.compare_runs(base, latency_bad)
    assert not result.passed
    assert "ttft_p50_ms" in result.regressions
    assert "REGRESSED" in compare.format_compare_table(result)

    # 放宽阈值后不再判定回归
    relaxed = compare.compare_runs(
        base, latency_bad, compare.RegressionThresholds(latency_pct=0.25)
    )
    assert relaxed.passed

    tput_bad = _record("tput-bad", output_tput=85.0, steady=40.0)
    result = compare.compare_runs(base, tput_bad)
    assert "output_throughput_tok_s" in result.regressions
    assert "steady_state_output_throughput_tok_s" in result.regressions

    tput_ok = compare.compare_runs(
        base,
        _record("tput-ok", output_tput=95.0, steady=47.0),
    )
    assert tput_ok.passed


def test_failure_and_compatibility() -> None:
    base = _record("base")
    failed = compare.compare_runs(base, _record("cand", failed=1))
    assert "failed" in failed.regressions
    assert not failed.passed

    model_mismatch = compare.compare_runs(base, _record("cand", model="other"))
    assert not model_mismatch.compatible
    assert not model_mismatch.passed
    assert any("model mismatch" in item for item in model_mismatch.incompatibilities)

    mode_mismatch = compare.compare_runs(base, _record("cand", mode="offline"))
    assert not mode_mismatch.compatible
    assert any("mode mismatch" in item for item in mode_mismatch.incompatibilities)


def test_config_diff_and_signature_ignore_volatile() -> None:
    base_cfg = {
        "concurrency": 2,
        "base_url": "http://127.0.0.1:1919",
        "server_log": None,
        "repeat_index": 0,
    }
    cand_cfg = {
        "concurrency": 2,
        "base_url": "http://127.0.0.1:1999",
        "server_log": "/tmp/x.log",
        "repeat_index": 1,
    }
    assert compare.config_diff(base_cfg, cand_cfg) == {}
    assert compare.config_signature(base_cfg) == compare.config_signature(cand_cfg)
    server_a = {"concurrency": 2, "server": {"model": "m", "port": 1919}}
    server_b = {"concurrency": 2, "server": {"model": "m", "port": 2999}}
    assert compare.config_signature(server_a) == compare.config_signature(server_b)

    changed = dict(cand_cfg, concurrency=4)
    diff = compare.config_diff(base_cfg, changed)
    assert diff == {"concurrency": {"baseline": 2, "candidate": 4}}
    assert compare.config_signature(base_cfg) != compare.config_signature(changed)


def test_resolve_baseline_latest_and_explicit(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    base = _record(
        "run-base",
        created_at="2026-12-19T12:00:00Z",
        config={"concurrency": 2, "base_url": "http://old"},
    )
    other = _record(
        "run-other",
        created_at="2026-12-20T10:00:00Z",
        config={"concurrency": 4, "base_url": "http://old"},
    )
    candidate = _record(
        "run-cand",
        created_at="2026-12-20T12:00:00Z",
        config={"concurrency": 2, "base_url": "http://new"},
    )
    for record in (base, other, candidate):
        store.save(record)

    resolved = compare.resolve_baseline(store, candidate, "latest")
    assert resolved is not None
    assert resolved.meta.run_id == "run-base"

    explicit = compare.resolve_baseline(store, candidate, "run-other")
    assert explicit is not None
    assert explicit.meta.run_id == "run-other"
    assert compare.resolve_baseline(store, candidate, "missing") is None


def test_compare_cli_exit_code(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    store = RunStore(tmp_path)
    store.save(_record("base"))
    store.save(_record("cand-bad", ttft=20.0))

    rc = compare.main(
        [
            "--bench-dir",
            str(tmp_path),
            "--baseline",
            "base",
            "--candidate",
            "cand-bad",
        ]
    )
    assert rc == 1
    assert "REGRESSED" in capsys.readouterr().out

    store.save(_record("cand-ok"))
    assert (
        compare.main(
            [
                "--bench-dir",
                str(tmp_path),
                "--baseline",
                "base",
                "--candidate",
                "cand-ok",
            ]
        )
        == 0
    )
    assert (
        compare.main(["--bench-dir", str(tmp_path), "--baseline", "base", "--candidate", "missing"])
        == 1
    )
