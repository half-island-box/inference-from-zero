"""控制台优化模块：Runs 筛选、配对分组 API、详情与 Compare 差异。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from console.server import create_app
from tools.benchkit.schema import MetricSummary, RunMeta, RunRecord
from tools.benchkit.store import RunStore


def _record(
    run_id: str,
    *,
    variant: str = "off",
    module: str = "overlap_scheduling",
    pair_id: str = "stage9-pair",
    case_id: str = "case-a",
    experiment_id: str = "exp-stage9-off",
    ttft: float = 10.0,
    output_tput: float = 100.0,
    created_at: str = "2026-12-20T12:00:00Z",
    optimization: dict | None = None,
) -> RunRecord:
    if optimization is None and module:
        optimization = {
            "module": module,
            "variant": variant,
            "pair_id": pair_id,
            "switch": {
                "key": "disable_overlap_scheduling",
                "value": variant == "off",
            },
        }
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
            "model": {"id": "Qwen/Qwen3-0.6B", "dtype": "bfloat16"},
            "attention": {"backend": "fi"},
            "kv_cache": {"management": "radix", "page_size": 16},
            "scheduler": {"mode": "continuous_batching", "policy": "prefill_first"},
            "parallelism": {"type": "single"},
            "cuda_graph": {"enabled": False},
        },
        optimization=optimization,
    )


def _seed_store(root: Path) -> None:
    store = RunStore(root / "bench")
    store.save(
        _record(
            "off-r0",
            variant="off",
            experiment_id="exp-off",
            created_at="2026-12-20T12:00:00Z",
            ttft=10.0,
        )
    )
    store.save(
        _record(
            "on-r0",
            variant="on",
            experiment_id="exp-on",
            created_at="2026-12-20T12:01:00Z",
            ttft=9.0,
            output_tput=110.0,
        )
    )
    store.save(
        _record(
            "on-r1",
            variant="on",
            experiment_id="exp-on",
            created_at="2026-12-20T12:02:00Z",
            ttft=9.5,
            output_tput=105.0,
        )
    )
    store.save(
        _record(
            "radix-on",
            module="radix_cache",
            variant="on",
            pair_id="radix-pair",
            case_id="case-b",
            experiment_id="exp-radix",
            created_at="2026-12-20T12:03:00Z",
        )
    )
    plain = _record(
        "plain-run",
        module="",
        experiment_id="exp-plain",
        created_at="2026-12-20T12:04:00Z",
    )
    plain.optimization = None
    store.save(plain)


def test_runs_optimization_filters_and_detail(tmp_path: Path) -> None:
    _seed_store(tmp_path)
    client = TestClient(create_app(tmp_path))

    rows = client.get("/api/runs", params={"optimization_module": "overlap_scheduling"}).json()
    assert [row["run_id"] for row in rows] == ["on-r1", "on-r0", "off-r0"]
    assert rows[0]["optimization_variant"] == "on"
    assert rows[0]["optimization_pair_id"] == "stage9-pair"
    assert rows[0]["optimization_switch_value"] == "false"
    assert rows[0]["optimization"]["module"] == "overlap_scheduling"

    on_rows = client.get(
        "/api/runs",
        params={"optimization_module": "overlap_scheduling", "optimization_variant": "on"},
    ).json()
    assert [row["run_id"] for row in on_rows] == ["on-r1", "on-r0"]

    pair_rows = client.get("/api/runs", params={"optimization_pair_id": "stage9-pair"}).json()
    assert [row["run_id"] for row in pair_rows] == ["on-r1", "on-r0", "off-r0"]

    switch_rows = client.get(
        "/api/runs",
        params={
            "optimization_switch_key": "disable_overlap_scheduling",
            "optimization_switch_value": "true",
        },
    ).json()
    assert [row["run_id"] for row in switch_rows] == ["off-r0"]

    paginated = client.get(
        "/api/runs",
        params={
            "optimization_module": "overlap_scheduling",
            "page": 1,
            "per_page": 2,
        },
    )
    assert paginated.headers["X-Total-Count"] == "3"
    assert [row["run_id"] for row in paginated.json()] == ["on-r1", "on-r0"]

    detail = client.get("/api/runs/on-r0").json()
    assert detail["optimization"] == {
        "module": "overlap_scheduling",
        "variant": "on",
        "pair_id": "stage9-pair",
        "switch": {"key": "disable_overlap_scheduling", "value": False},
    }


def test_optimization_pairs_endpoint(tmp_path: Path) -> None:
    _seed_store(tmp_path)
    client = TestClient(create_app(tmp_path))

    response = client.get("/api/optimization_pairs")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    pairs = {pair["module"]: pair for pair in data["pairs"]}
    pair = pairs["overlap_scheduling"]
    assert pair["pair_id"] == "stage9-pair"
    assert pair["case_id"] == "case-a"
    assert pair["comparable"] is True
    assert pair["suggested_baseline_run_id"] == "off-r0"
    assert pair["suggested_candidate_run_id"] == "on-r0"
    assert [variant["variant"] for variant in pair["variants"]] == ["off", "on"]
    assert [run["run_id"] for run in pair["variants"][0]["runs"]] == ["off-r0"]
    assert [run["run_id"] for run in pair["variants"][1]["runs"]] == ["on-r0", "on-r1"]
    assert pairs["radix_cache"]["comparable"] is False
    assert pairs["radix_cache"]["suggested_baseline_run_id"] == "radix-on"

    filtered = client.get(
        "/api/optimization_pairs",
        params={"optimization_module": "overlap_scheduling"},
    ).json()
    assert filtered["total"] == 1
    assert filtered["pairs"][0]["module"] == "overlap_scheduling"

    filtered_pair = client.get(
        "/api/optimization_pairs", params={"optimization_pair_id": "radix-pair"}
    ).json()
    assert filtered_pair["total"] == 1
    assert filtered_pair["pairs"][0]["module"] == "radix_cache"

    empty = client.get("/api/optimization_pairs", params={"optimization_module": "missing"}).json()
    assert empty == {"pairs": [], "total": 0}


def test_compare_component_diff_includes_optimization(tmp_path: Path) -> None:
    _seed_store(tmp_path)
    client = TestClient(create_app(tmp_path))
    data = client.get("/api/compare", params={"baseline": "off-r0", "candidate": "on-r0"}).json()
    groups = {group["group"]: group for group in data["component_diff"]}
    harness = {item["key"]: item for item in groups["harness"]["items"]}
    assert harness["optimization.module"] == {
        "key": "optimization.module",
        "label": "优化模块",
        "baseline": "overlap_scheduling",
        "candidate": "overlap_scheduling",
        "same": True,
    }
    assert harness["optimization.variant"]["baseline"] == "off"
    assert harness["optimization.variant"]["candidate"] == "on"
    assert harness["optimization.variant"]["same"] is False
    assert harness["optimization.pair_id"]["same"] is True


def test_frontend_optimization_filter_and_pair_assets() -> None:
    root = Path(__file__).resolve().parents[1]
    html = (root / "console" / "static" / "index.html").read_text(encoding="utf-8")
    js = (root / "console" / "static" / "app.js").read_text(encoding="utf-8")
    styles = (root / "console" / "static" / "styles.css").read_text(encoding="utf-8")
    for element_id in (
        "filter-optimization-module",
        "filter-optimization-variant",
        "filter-optimization-pair",
        "compare-filter-optimization-module",
        "compare-filter-optimization-variant",
        "compare-filter-optimization-pair",
        "optimization-pairs-panel",
        "optimization-pairs-list",
        "optimization-pairs-info",
    ):
        assert f'id="{element_id}"' in html
    assert "/api/optimization_pairs" in js
    assert "loadOptimizationPairs" in js
    assert "optimizationPairNode" in js
    assert "compareRunPair" in js
    assert "optimizationCell" in js
    assert ".optimization-pairs" in styles


def _legacy_record(
    run_id: str,
    *,
    label: str,
    experiment_id: str,
    overlap: int | None,
    cuda_graph: int | None,
    created_at: str,
) -> RunRecord:
    record = _record(
        run_id,
        module="",
        experiment_id=experiment_id,
        created_at=created_at,
        optimization=None,
    )
    record.meta.label = label
    record.meta.mode = "serving"
    record.engine["scheduler"]["overlap_scheduling"] = overlap
    record.engine["cuda_graph"]["enabled"] = cuda_graph
    return record


def test_console_legacy_runs_inferred_optimization_and_pairs(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "bench")
    store.save(
        _legacy_record(
            "legacy-overlap-off",
            label="overlap-off",
            experiment_id="exp-stage9-cs-off",
            overlap=0,
            cuda_graph=0,
            created_at="2026-12-25T16:40:00Z",
        )
    )
    store.save(
        _legacy_record(
            "legacy-overlap-on",
            label="overlap-on",
            experiment_id="exp-stage9-cs-on",
            overlap=1,
            cuda_graph=0,
            created_at="2026-12-25T16:45:00Z",
        )
    )
    store.save(
        _legacy_record(
            "legacy-graph-off",
            label="graph-off",
            experiment_id="exp-stage8-off-b32",
            overlap=None,
            cuda_graph=0,
            created_at="2026-12-24T12:11:30Z",
        )
    )
    store.save(
        _legacy_record(
            "legacy-graph-on",
            label="graph-on",
            experiment_id="exp-stage8-on-b32",
            overlap=None,
            cuda_graph=1,
            created_at="2026-12-24T12:12:05Z",
        )
    )
    client = TestClient(create_app(tmp_path))

    rows = client.get("/api/runs", params={"optimization_module": "overlap_scheduling"}).json()
    assert [row["run_id"] for row in rows] == ["legacy-overlap-on", "legacy-overlap-off"]
    assert rows[0]["optimization_variant"] == "on"
    assert rows[0]["optimization_pair_id"] == "stage9-cs"
    assert rows[0]["optimization_inferred"] is True
    assert rows[0]["optimization"]["module"] == "overlap_scheduling"

    graph_rows = client.get("/api/runs", params={"optimization_module": "cuda_graph"}).json()
    assert [row["run_id"] for row in graph_rows] == ["legacy-graph-on", "legacy-graph-off"]
    assert graph_rows[0]["optimization_variant"] == "on"
    assert graph_rows[0]["optimization_pair_id"] == "stage8-b32"
    assert graph_rows[0]["optimization_switch_key"] == "cuda_graph_enabled"
    assert graph_rows[0]["optimization_switch_value"] == "true"

    off_rows = client.get(
        "/api/runs",
        params={"optimization_module": "overlap_scheduling", "optimization_variant": "off"},
    ).json()
    assert [row["run_id"] for row in off_rows] == ["legacy-overlap-off"]

    detail = client.get("/api/runs/legacy-overlap-off").json()
    assert detail["optimization"] == {
        "module": "overlap_scheduling",
        "variant": "off",
        "pair_id": "stage9-cs",
        "switch": {"key": "disable_overlap_scheduling", "value": True},
    }
    assert detail["optimization_inferred"] is True

    pairs = client.get("/api/optimization_pairs").json()
    assert pairs["total"] == 2
    by_module = {pair["module"]: pair for pair in pairs["pairs"]}
    overlap_pair = by_module["overlap_scheduling"]
    assert overlap_pair["pair_id"] == "stage9-cs"
    assert overlap_pair["inferred"] is True
    assert overlap_pair["comparable"] is True
    assert overlap_pair["suggested_baseline_run_id"] == "legacy-overlap-off"
    assert overlap_pair["suggested_candidate_run_id"] == "legacy-overlap-on"
    graph_pair = by_module["cuda_graph"]
    assert graph_pair["pair_id"] == "stage8-b32"
    assert graph_pair["suggested_baseline_run_id"] == "legacy-graph-off"
    assert graph_pair["suggested_candidate_run_id"] == "legacy-graph-on"

    # 普通 run 没有 on/off 线索时不应进入配对或优化筛选
    plain = _legacy_record(
        "plain-serve",
        label="serving",
        experiment_id="exp-plain",
        overlap=1,
        cuda_graph=0,
        created_at="2026-12-23T12:00:00Z",
    )
    store.save(plain)
    rows_all = client.get("/api/runs").json()
    plain_row = next(row for row in rows_all if row["run_id"] == "plain-serve")
    assert plain_row["optimization_module"] is None
    assert plain_row["optimization_inferred"] is False
