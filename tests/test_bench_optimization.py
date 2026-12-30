"""优化模块元数据（module/variant/pair_id/switch）：spec、store、runner、配对与控制台。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.benchkit import experiments, runner
from tools.benchkit.schema import MetricSummary, RunMeta, RunRecord
from tools.benchkit.spec import (
    flatten_optimization,
    infer_optimization,
    normalize_optimization,
    parse_optimization_switch,
)
from tools.benchkit.store import RunStore


def _record(
    run_id: str,
    *,
    optimization: dict | None = None,
    experiment_id: str = "exp-1",
    case_id: str = "case-a",
    variant: str = "off",
    pair_id: str = "stage9-pair",
    model: str = "Qwen/Qwen3-0.6B",
    ttft: float = 10.0,
    output_tput: float = 100.0,
    created_at: str = "2026-12-20T12:00:00Z",
    mode: str = "serving",
) -> RunRecord:
    if optimization is None:
        optimization = {
            "module": "overlap_scheduling",
            "variant": variant,
            "pair_id": pair_id,
            "switch": {"key": "disable_overlap_scheduling", "value": variant == "off"},
        }
    return RunRecord(
        meta=RunMeta(
            run_id=run_id,
            created_at=created_at,
            label="smoke",
            mode=mode,
            model=model,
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
            "model": {"id": model, "dtype": "bfloat16", "quantization": {"method": "none"}},
            "attention": {"backend": "fi"},
            "kv_cache": {"management": "radix", "page_size": 16},
            "scheduler": {"mode": "continuous_batching", "policy": "prefill_first"},
            "parallelism": {"type": "single"},
            "cuda_graph": {"enabled": False},
        },
        optimization=optimization,
    )


def test_normalize_optimization_and_switch_parsing() -> None:
    assert normalize_optimization(None) is None
    assert normalize_optimization({}) is None

    normalized = normalize_optimization(
        {
            "module": " overlap_scheduling ",
            "variant": " ON ",
            "pair_id": " stage9-pair ",
            "switch": {"key": " disable_overlap_scheduling ", "value": False},
        }
    )
    assert normalized == {
        "module": "overlap_scheduling",
        "variant": "on",
        "pair_id": "stage9-pair",
        "switch": {"key": "disable_overlap_scheduling", "value": False},
    }
    # 仅有 module 的简化写法
    assert normalize_optimization({"module": "prefix_cache"}) == {
        "module": "prefix_cache",
        "variant": "",
        "pair_id": None,
        "switch": {"key": None, "value": None},
    }
    with pytest.raises(ValueError, match="module is required"):
        normalize_optimization({"variant": "on"})
    with pytest.raises(ValueError, match="switch.key is required"):
        normalize_optimization({"module": "m", "switch": {"value": 1}})

    assert parse_optimization_switch("disable_overlap_scheduling=false") == {
        "key": "disable_overlap_scheduling",
        "value": False,
    }
    assert parse_optimization_switch("kv_ratio=0.5") == {"key": "kv_ratio", "value": 0.5}
    assert parse_optimization_switch("graph_max_bs=32") == {"key": "graph_max_bs", "value": 32}
    assert parse_optimization_switch("mode=fast") == {"key": "mode", "value": "fast"}
    assert parse_optimization_switch("flag=TRUE")["value"] is True
    assert parse_optimization_switch("maybe=none")["value"] is None
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_optimization_switch("broken")
    with pytest.raises(ValueError, match="key must not be empty"):
        parse_optimization_switch("=1")


def test_runner_cli_optimization_metadata_override() -> None:
    args = runner.parse_args(
        [
            "--profile",
            "smoke",
            "--optimization-module",
            "overlap_scheduling",
            "--optimization-variant",
            "ON",
            "--optimization-pair-id",
            "stage9-overlap-b32",
            "--optimization-switch",
            "disable_overlap_scheduling=false",
        ]
    )
    profile = runner.load_profile("smoke")
    runner._apply_cli_overrides(profile, args, "serving")
    assert profile.optimization == {
        "module": "overlap_scheduling",
        "variant": "on",
        "pair_id": "stage9-overlap-b32",
        "switch": {"key": "disable_overlap_scheduling", "value": False},
    }

    alias_args = runner.parse_args(
        [
            "--profile",
            "smoke",
            "--optimization-module",
            "overlap_scheduling",
            "--optimization-variant",
            "off",
            "--ablation-id",
            "pair-off",
        ]
    )
    alias_profile = runner.load_profile("smoke")
    runner._apply_cli_overrides(alias_profile, alias_args, "serving")
    assert alias_profile.optimization["pair_id"] == "pair-off"

    # 配置文件中的 optimization 与 CLI 覆盖合并
    file_profile = runner.load_profile("smoke")
    file_profile.optimization = {
        "module": "overlap_scheduling",
        "variant": "off",
        "pair_id": "from-profile",
        "switch": {"key": "disable_overlap_scheduling", "value": True},
    }
    override = runner.parse_args(["--profile", "smoke", "--optimization-variant", "on"])
    runner._apply_cli_overrides(file_profile, override, "serving")
    assert file_profile.optimization["variant"] == "on"
    assert file_profile.optimization["pair_id"] == "from-profile"
    assert file_profile.optimization["switch"] == {
        "key": "disable_overlap_scheduling",
        "value": True,
    }

    with pytest.raises(ValueError, match="module is required"):
        bad = runner.load_profile("smoke")
        bad_args = runner.parse_args(["--profile", "smoke", "--optimization-variant", "on"])
        runner._apply_cli_overrides(bad, bad_args, "serving")


def test_store_optimization_roundtrip_and_filters(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    off = _record("run-off", variant="off", ttft=10.0, created_at="2026-12-20T12:00:00Z")
    on = _record(
        "run-on", variant="on", ttft=9.0, output_tput=110.0, created_at="2026-12-20T12:01:00Z"
    )
    plain = _record(
        "run-plain",
        optimization=None,
        created_at="2026-12-20T12:02:00Z",
    )
    plain.optimization = None
    for record in (off, on, plain):
        store.save(record)

    restored = store.get("run-on")
    assert restored is not None
    assert restored.optimization == on.optimization
    rows = {row["run_id"]: row for row in store.list_runs(limit=None)}
    assert rows["run-off"]["optimization_module"] == "overlap_scheduling"
    assert rows["run-off"]["optimization_variant"] == "off"
    assert rows["run-off"]["optimization_pair_id"] == "stage9-pair"
    assert rows["run-off"]["optimization_switch_key"] == "disable_overlap_scheduling"
    assert rows["run-off"]["optimization_switch_value"] == "true"
    assert rows["run-on"]["optimization_switch_value"] == "false"
    assert rows["run-plain"]["optimization_module"] is None

    def ids(**filters) -> list[str]:
        return [row["run_id"] for row in store.list_runs(limit=None, **filters)]

    assert ids(optimization_module="overlap_scheduling") == ["run-on", "run-off"]
    assert ids(optimization_variant="on") == ["run-on"]
    assert ids(optimization_pair_id="stage9-pair") == ["run-on", "run-off"]
    assert ids(optimization_switch_key="disable_overlap_scheduling") == ["run-on", "run-off"]
    assert ids(optimization_switch_value="false") == ["run-on"]
    assert ids(optimization_variant="on", model="other") == []


def test_runner_writes_optimization_metadata_and_manifest(tmp_path: Path) -> None:
    pytest.importorskip("aiohttp")
    from fake_openai_server import fake_openai_server

    profile_path = tmp_path / "opt-profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "name": "opt-test",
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
    log_path = tmp_path / "log.md"
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        rc = runner.main(
            [
                "--profile",
                str(profile_path),
                "--base-url",
                server.base_url,
                "--bench-dir",
                str(bench_dir),
                "--experiment-id",
                "exp-opt-off",
                "--optimization-module",
                "overlap_scheduling",
                "--optimization-variant",
                "off",
                "--optimization-pair-id",
                "stage9-overlap-b32",
                "--optimization-switch",
                "disable_overlap_scheduling=true",
                "--append-log",
                "--log-path",
                str(log_path),
                "--log-stage",
                "9",
                "--log-note",
                "opt test",
            ]
        )
    assert rc == 0
    store = RunStore(bench_dir)
    rows = store.list_runs(optimization_module="overlap_scheduling")
    assert len(rows) == 1
    row = rows[0]
    assert row["optimization_variant"] == "off"
    assert row["optimization_pair_id"] == "stage9-overlap-b32"
    assert row["optimization_switch_value"] == "true"
    record = store.get(row["run_id"])
    assert record is not None
    assert record.optimization == {
        "module": "overlap_scheduling",
        "variant": "off",
        "pair_id": "stage9-overlap-b32",
        "switch": {"key": "disable_overlap_scheduling", "value": True},
    }
    manifest = json.loads(
        (bench_dir / "experiments" / "exp-opt-off.json").read_text(encoding="utf-8")
    )
    assert manifest["optimization"] == record.optimization
    assert "optimization: module=overlap_scheduling variant=off" in log_path.read_text(
        encoding="utf-8"
    )

    # 再跑一个 on 变体，验证实验列表也带上 optimization 元数据
    with fake_openai_server(tokens=("A", "B"), token_delay_s=0.0) as server:
        rc = runner.main(
            [
                "--profile",
                str(profile_path),
                "--base-url",
                server.base_url,
                "--bench-dir",
                str(bench_dir),
                "--experiment-id",
                "exp-opt-on",
                "--optimization-module",
                "overlap_scheduling",
                "--optimization-variant",
                "on",
                "--optimization-pair-id",
                "stage9-overlap-b32",
            ]
        )
    assert rc == 0
    listed = {item["experiment_id"]: item for item in experiments.list_experiments(store)}
    assert listed["exp-opt-on"]["optimization"]["variant"] == "on"
    assert listed["exp-opt-off"]["optimization"]["variant"] == "off"


def test_group_optimization_pairs() -> None:
    def row(
        run_id: str,
        *,
        variant: str,
        pair_id: str = "pair-1",
        module: str = "overlap_scheduling",
        case_id: str = "case-a",
        repeat_index: int = 0,
        experiment_id: str = "exp-1",
        model: str = "m",
        mode: str = "serving",
    ) -> dict:
        return {
            "run_id": run_id,
            "created_at": f"2026-12-20T12:00:0{repeat_index}Z",
            "label": "smoke",
            "experiment_id": experiment_id,
            "case_id": case_id,
            "model": model,
            "mode": mode,
            "repeat_index": repeat_index,
            "repeat_count": 2,
            "optimization_module": module,
            "optimization_variant": variant,
            "optimization_pair_id": pair_id,
            "ttft_p50_ms": 10.0,
            "output_throughput_tok_s": 100.0,
        }

    rows = [
        row("on-r1", variant="on", repeat_index=1),
        row("off-r1", variant="off", repeat_index=1),
        row("on-r0", variant="on", repeat_index=0),
        row("off-r0", variant="off", repeat_index=0),
        row("other-case", variant="on", case_id="case-b"),
        row("other-module", variant="on", module="radix"),
        {**row("no-variant", variant=""), "optimization_variant": ""},
        {"run_id": "plain", "model": "m"},
    ]
    pairs = experiments.group_optimization_pairs(rows)
    assert len(pairs) == 3
    by_case = {
        pair["case_id"]: pair
        for pair in pairs
        if pair["pair_id"] == "pair-1" and pair["module"] == "overlap_scheduling"
    }
    pair = by_case["case-a"]
    assert pair["module"] == "overlap_scheduling"
    assert pair["suggested_baseline_run_id"] == "off-r0"
    assert pair["suggested_candidate_run_id"] == "on-r0"
    assert pair["comparable"] is True
    assert [variant["variant"] for variant in pair["variants"]] == ["off", "on", ""]
    assert [run["run_id"] for run in pair["variants"][0]["runs"]] == ["off-r0", "off-r1"]
    assert set(pair["run_ids"]) == {"off-r0", "off-r1", "on-r0", "on-r1", "no-variant"}
    assert by_case["case-b"]["comparable"] is False
    assert by_case["case-b"]["suggested_baseline_run_id"] == "other-case"
    assert by_case["case-b"]["suggested_candidate_run_id"] is None
    assert all(pair["case_id"] != "plain" for pair in pairs)


def test_runner_one_batch_passes_optimization(monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from tools.benchkit import one_batch
    from tools.benchkit.profiles import Profile

    captured: dict = {}

    def fake_run_one_batch(*args, **kwargs):  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        return []

    monkeypatch.setattr(one_batch, "run_one_batch", fake_run_one_batch)
    profile = Profile.from_dict(
        {
            "name": "ob-opt",
            "mode": "one_batch",
            "engine": {"model": "tiny", "device": "cpu"},
            "workload": {
                "batch_sizes": [1],
                "input_len": 8,
                "output_len": 4,
                "warmup": 0,
            },
            "optimization": {
                "module": "cuda_graph",
                "variant": "on",
                "pair_id": "graph-b1",
                "switch": {"key": "cuda_graph_max_bs", "value": 1},
            },
        }
    )
    records, comparisons, rc = runner.run_profile(
        profile, bench_dir=tmp_path, printer=lambda _msg: None
    )
    assert records == [] and comparisons == [] and rc == 1
    assert captured["optimization"] == {
        "module": "cuda_graph",
        "variant": "on",
        "pair_id": "graph-b1",
        "switch": {"key": "cuda_graph_max_bs", "value": 1},
    }

    args = one_batch.parse_args(
        [
            "--optimization-module",
            "cuda_graph",
            "--optimization-variant",
            "on",
            "--ablation-id",
            "graph-b1",
            "--optimization-switch",
            "cuda_graph_max_bs=1",
        ]
    )
    assert args.optimization_module == "cuda_graph"
    assert args.optimization_variant == "on"
    assert args.optimization_pair_id == "graph-b1"
    assert args.optimization_switch == "cuda_graph_max_bs=1"


def test_profile_validation_rejects_invalid_optimization() -> None:
    from tools.benchkit.profiles import Profile

    with pytest.raises(ValueError, match="module is required"):
        Profile.from_dict(
            {
                "name": "bad-opt",
                "mode": "serving",
                "engine": {"model": "m"},
                "workload": {"num_requests": 1},
                "optimization": {"variant": "on"},
            }
        )


def test_infer_optimization_from_legacy_runs() -> None:
    # 旧阶段 9 run：label=overlap-off，experiment_id 自带 -off/-on
    inferred = infer_optimization(
        {
            "label": "overlap-off",
            "experiment_id": "exp-stage9-cs-off",
            "overlap_scheduling": 0,
            "cuda_graph_enabled": None,
        }
    )
    assert inferred == {
        "module": "overlap_scheduling",
        "variant": "off",
        "pair_id": "stage9-cs",
        "switch": {"key": "disable_overlap_scheduling", "value": True},
    }
    assert flatten_optimization(inferred) == {
        "optimization_module": "overlap_scheduling",
        "optimization_variant": "off",
        "optimization_pair_id": "stage9-cs",
        "optimization_switch_key": "disable_overlap_scheduling",
        "optimization_switch_value": "true",
    }

    # 旧阶段 8 run：label=graph-on，switch 由 cuda_graph 维度推断
    graph = infer_optimization(
        {
            "label": "graph-on",
            "experiment_id": "exp-stage8-on-b32",
            "overlap_scheduling": None,
            "cuda_graph_enabled": 1,
        }
    )
    assert graph == {
        "module": "cuda_graph",
        "variant": "on",
        "pair_id": "stage8-b32",
        "switch": {"key": "cuda_graph_enabled", "value": True},
    }

    # 旧 one_batch run：label=one_batch，实验 id 带 -on/-off 且引擎维度可判断模块
    one_batch_inferred = infer_optimization(
        {
            "label": "one_batch",
            "experiment_id": "exp-stage8-ob-off",
            "overlap_scheduling": None,
            "cuda_graph_enabled": 0,
        }
    )
    assert one_batch_inferred == {
        "module": "cuda_graph",
        "variant": "off",
        "pair_id": "stage8-ob",
        "switch": {"key": "cuda_graph_enabled", "value": False},
    }

    # 通用标签 custom-off -> module custom
    custom = infer_optimization(
        {
            "label": "custom-off",
            "experiment_id": "exp-custom-off",
            "overlap_scheduling": 1,
            "cuda_graph_enabled": 0,
        }
    )
    assert custom is not None
    assert custom["module"] == "custom"
    assert custom["variant"] == "off"
    assert custom["pair_id"] == "custom"

    # 普通 run 没有 on/off 线索，不应被错误推断
    assert infer_optimization({"label": "interactive", "experiment_id": "exp-123"}) is None
    assert infer_optimization({"label": "serving", "overlap_scheduling": 1}) is None
    # 已有显式元数据不覆盖
    assert (
        infer_optimization(
            {
                "optimization_module": "overlap_scheduling",
                "label": "overlap-on",
                "experiment_id": "exp-stage9-on-cs",
            }
        )
        is None
    )


def test_group_optimization_pairs_supports_legacy_rows() -> None:
    def legacy_row(
        run_id: str, label: str, experiment_id: str, *, overlap: int, created: str
    ) -> dict:
        return {
            "run_id": run_id,
            "created_at": created,
            "label": label,
            "experiment_id": experiment_id,
            "case_id": "concurrency_1",
            "model": "m",
            "mode": "serving",
            "repeat_index": 0,
            "repeat_count": 1,
            "optimization_module": None,
            "optimization_variant": None,
            "optimization_pair_id": None,
            "overlap_scheduling": overlap,
            "cuda_graph_enabled": None,
            "ttft_p50_ms": 10.0,
            "output_throughput_tok_s": 100.0,
        }

    rows = [
        legacy_row(
            "old-off",
            "overlap-off",
            "exp-stage9-cs-off",
            overlap=0,
            created="2026-12-25T16:40:00Z",
        ),
        legacy_row(
            "old-on",
            "overlap-on",
            "exp-stage9-cs-on",
            overlap=1,
            created="2026-12-25T16:45:00Z",
        ),
    ]
    pairs = experiments.group_optimization_pairs(rows)
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair["module"] == "overlap_scheduling"
    assert pair["pair_id"] == "stage9-cs"
    assert pair["inferred"] is True
    assert pair["comparable"] is True
    assert pair["suggested_baseline_run_id"] == "old-off"
    assert pair["suggested_candidate_run_id"] == "old-on"
    assert [variant["variant"] for variant in pair["variants"]] == ["off", "on"]
