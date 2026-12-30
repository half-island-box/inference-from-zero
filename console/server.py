"""Bench Web 控制台 API（P4）：读取 bench 数据（默认 out，自动识别 out/bench）、分页/删除记录并服务单页前端。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from console.catalog import ConsoleCatalog
from tools.benchkit.compare import RegressionThresholds

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class ConsoleBackend:
    def __init__(self, bench_dir: str | Path = "out") -> None:
        self.bench_dir = Path(bench_dir)
        self.catalog = ConsoleCatalog(self.bench_dir)
        self.store_dir = self.catalog.store_dir

    @property
    def has_store(self) -> bool:
        return self.catalog.has_store

    def list_runs(
        self,
        *,
        model: str | None = None,
        label: str | None = None,
        mode: str | None = None,
        commit: str | None = None,
        tag: str | None = None,
        source: str | None = None,
        kind: str | None = None,
        experiment_id: str | None = None,
        scenario: str | None = None,
        concurrency: int | None = None,
        concurrency_min: int | None = None,
        concurrency_max: int | None = None,
        input_len: int | None = None,
        input_len_min: int | None = None,
        input_len_max: int | None = None,
        output_len: int | None = None,
        cache_state: str | None = None,
        attention_backend: str | None = None,
        kv_management: str | None = None,
        prefix_cache_type: str | None = None,
        scheduler_mode: str | None = None,
        scheduler_policy: str | None = None,
        parallelism_type: str | None = None,
        model_quant: str | None = None,
        kv_quant: str | None = None,
        cuda_graph_enabled: bool | None = None,
        overlap_scheduling: bool | None = None,
        page_size: int | None = None,
        memory_ratio: float | None = None,
        memory_ratio_min: float | None = None,
        memory_ratio_max: float | None = None,
        num_pages: int | None = None,
        token_capacity: int | None = None,
        optimization_module: str | None = None,
        optimization_variant: str | None = None,
        optimization_pair_id: str | None = None,
        optimization_switch_key: str | None = None,
        optimization_switch_value: str | None = None,
        limit: int | None = 200,
    ) -> list[dict[str, Any]]:
        return self.catalog.list_runs(
            model=model,
            label=label,
            mode=mode,
            commit=commit,
            tag=tag,
            source=source,
            kind=kind,
            experiment_id=experiment_id,
            scenario=scenario,
            concurrency=concurrency,
            concurrency_min=concurrency_min,
            concurrency_max=concurrency_max,
            input_len=input_len,
            input_len_min=input_len_min,
            input_len_max=input_len_max,
            output_len=output_len,
            cache_state=cache_state,
            attention_backend=attention_backend,
            kv_management=kv_management,
            prefix_cache_type=prefix_cache_type,
            scheduler_mode=scheduler_mode,
            scheduler_policy=scheduler_policy,
            parallelism_type=parallelism_type,
            model_quant=model_quant,
            kv_quant=kv_quant,
            cuda_graph_enabled=cuda_graph_enabled,
            overlap_scheduling=overlap_scheduling,
            page_size=page_size,
            memory_ratio=memory_ratio,
            memory_ratio_min=memory_ratio_min,
            memory_ratio_max=memory_ratio_max,
            num_pages=num_pages,
            token_capacity=token_capacity,
            optimization_module=optimization_module,
            optimization_variant=optimization_variant,
            optimization_pair_id=optimization_pair_id,
            optimization_switch_key=optimization_switch_key,
            optimization_switch_value=optimization_switch_value,
            limit=limit,
        )

    def optimization_pairs(self, filters: dict[str, Any]) -> list[dict[str, Any]]:
        return self.catalog.optimization_pairs(filters)

    def get_record(self, run_id: str) -> dict[str, Any] | None:
        return self.catalog.get_artifact(run_id)

    def get_request_prompt(self, run_id: str, index: int) -> dict[str, Any] | None:
        return self.catalog.get_request_prompt(run_id, index)

    def delete_run(self, run_id: str) -> dict[str, Any] | None:
        return self.catalog.delete_run(run_id)

    def profile_trace_path(self, run_id: str) -> Path | None:
        return self.catalog.profile_trace_path(run_id)

    def compare(
        self,
        baseline: dict[str, Any],
        candidate: dict[str, Any],
        thresholds: RegressionThresholds | None = None,
    ) -> dict[str, Any]:
        return self.catalog.compare(baseline, candidate, thresholds)

    def list_experiments(self) -> list[dict[str, Any]]:
        return self.catalog.list_experiments()

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        return self.catalog.get_experiment(experiment_id)

    def compare_experiments(
        self,
        baseline_experiment: str,
        candidate_experiment: str,
        thresholds: RegressionThresholds | None = None,
    ) -> dict[str, Any]:
        return self.catalog.compare_experiments(
            baseline_experiment, candidate_experiment, thresholds
        )

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "bench_dir": str(self.bench_dir),
            "store_dir": str(self.store_dir),
            "has_store": self.has_store,
        }


_STRING_QUERY_FILTERS = (
    "model",
    "label",
    "mode",
    "commit",
    "tag",
    "source",
    "kind",
    "experiment_id",
    "scenario",
    "cache_state",
    "attention_backend",
    "kv_management",
    "prefix_cache_type",
    "scheduler_mode",
    "scheduler_policy",
    "parallelism_type",
    "model_quant",
    "kv_quant",
    "optimization_module",
    "optimization_variant",
    "optimization_pair_id",
    "optimization_switch_key",
    "optimization_switch_value",
)
_INT_QUERY_FILTERS = (
    "concurrency",
    "concurrency_min",
    "concurrency_max",
    "input_len",
    "input_len_min",
    "input_len_max",
    "output_len",
    "page_size",
    "num_pages",
    "token_capacity",
)
_FLOAT_QUERY_FILTERS = ("memory_ratio", "memory_ratio_min", "memory_ratio_max")
_BOOL_QUERY_FILTERS = ("cuda_graph_enabled", "overlap_scheduling")


def _parse_bool_query(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean query value: {value!r}")


def _run_filters_from_query(query: Any) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    for name in _STRING_QUERY_FILTERS:
        value = query.get(name)
        if value not in (None, ""):
            filters[name] = str(value)
    for name in _INT_QUERY_FILTERS:
        value = query.get(name)
        if value not in (None, ""):
            filters[name] = int(value)
    for name in _FLOAT_QUERY_FILTERS:
        value = query.get(name)
        if value not in (None, ""):
            filters[name] = float(value)
    for name in _BOOL_QUERY_FILTERS:
        value = query.get(name)
        if value not in (None, ""):
            filters[name] = _parse_bool_query(str(value))
    return filters


def create_app(bench_dir: str | Path = "out") -> FastAPI:
    backend = ConsoleBackend(bench_dir)
    app = FastAPI(title="inference-from-zero Bench Console", version="0.1.0")
    app.state.backend = backend

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return backend.health()

    @app.get("/api/runs")
    def api_runs(
        response: Response,
        model: str | None = Query(default=None),
        label: str | None = Query(default=None),
        mode: str | None = Query(default=None),
        git_commit: str | None = Query(default=None, alias="commit"),
        tag: str | None = Query(default=None),
        source: str | None = Query(default=None),
        kind: str | None = Query(default=None),
        experiment_id: str | None = Query(default=None),
        scenario: str | None = Query(default=None),
        concurrency: int | None = Query(default=None),
        concurrency_min: int | None = Query(default=None),
        concurrency_max: int | None = Query(default=None),
        input_len: int | None = Query(default=None),
        input_len_min: int | None = Query(default=None),
        input_len_max: int | None = Query(default=None),
        output_len: int | None = Query(default=None),
        cache_state: str | None = Query(default=None),
        attention_backend: str | None = Query(default=None),
        kv_management: str | None = Query(default=None),
        prefix_cache_type: str | None = Query(default=None),
        scheduler_mode: str | None = Query(default=None),
        scheduler_policy: str | None = Query(default=None),
        parallelism_type: str | None = Query(default=None),
        model_quant: str | None = Query(default=None),
        kv_quant: str | None = Query(default=None),
        cuda_graph_enabled: bool | None = Query(default=None),
        overlap_scheduling: bool | None = Query(default=None),
        page_size: int | None = Query(default=None),
        memory_ratio: float | None = Query(default=None),
        memory_ratio_min: float | None = Query(default=None),
        memory_ratio_max: float | None = Query(default=None),
        num_pages: int | None = Query(default=None),
        token_capacity: int | None = Query(default=None),
        optimization_module: str | None = Query(default=None),
        optimization_variant: str | None = Query(default=None),
        optimization_pair_id: str | None = Query(default=None),
        optimization_switch_key: str | None = Query(default=None),
        optimization_switch_value: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=2000),
        page: int | None = Query(default=None, ge=1),
        per_page: int | None = Query(default=None, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        kwargs = {
            "model": model,
            "label": label,
            "mode": mode,
            "commit": git_commit,
            "tag": tag,
            "source": source,
            "kind": kind,
            "experiment_id": experiment_id,
            "scenario": scenario,
            "concurrency": concurrency,
            "concurrency_min": concurrency_min,
            "concurrency_max": concurrency_max,
            "input_len": input_len,
            "input_len_min": input_len_min,
            "input_len_max": input_len_max,
            "output_len": output_len,
            "cache_state": cache_state,
            "attention_backend": attention_backend,
            "kv_management": kv_management,
            "prefix_cache_type": prefix_cache_type,
            "scheduler_mode": scheduler_mode,
            "scheduler_policy": scheduler_policy,
            "parallelism_type": parallelism_type,
            "model_quant": model_quant,
            "kv_quant": kv_quant,
            "cuda_graph_enabled": cuda_graph_enabled,
            "overlap_scheduling": overlap_scheduling,
            "page_size": page_size,
            "memory_ratio": memory_ratio,
            "memory_ratio_min": memory_ratio_min,
            "memory_ratio_max": memory_ratio_max,
            "num_pages": num_pages,
            "token_capacity": token_capacity,
            "optimization_module": optimization_module,
            "optimization_variant": optimization_variant,
            "optimization_pair_id": optimization_pair_id,
            "optimization_switch_key": optimization_switch_key,
            "optimization_switch_value": optimization_switch_value,
        }
        if page is not None or per_page is not None:
            page = page or 1
            page_limit = per_page or 20
            rows = backend.list_runs(**kwargs, limit=None)
            total = len(rows)
            start = (page - 1) * page_limit
            response.headers["X-Total-Count"] = str(total)
            return rows[start : start + page_limit]
        return backend.list_runs(**kwargs, limit=limit)

    @app.get("/api/optimization_pairs")
    def api_optimization_pairs(request: Request) -> dict[str, Any]:
        try:
            filters = _run_filters_from_query(request.query_params)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        pairs = backend.optimization_pairs(filters)
        return {"pairs": pairs, "total": len(pairs)}

    @app.get("/api/runs/{run_id}")
    def api_run_detail(run_id: str) -> dict[str, Any]:
        record = backend.get_record(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
        return record

    @app.get("/api/runs/{run_id}/requests/{index}/prompt")
    def api_request_prompt(run_id: str, index: int) -> dict[str, Any]:
        result = backend.get_request_prompt(run_id, index)
        if result is None:
            raise HTTPException(
                status_code=404, detail=f"run or request not found: {run_id} #{index}"
            )
        return result

    @app.get("/api/runs/{run_id}/profile_trace")
    def api_profile_trace(run_id: str) -> FileResponse:
        path = backend.profile_trace_path(run_id)
        if path is None:
            raise HTTPException(status_code=404, detail=f"profile trace not found: {run_id}")
        return FileResponse(path, media_type="application/json", filename=path.name)

    @app.delete("/api/runs/{run_id}")
    def api_delete_run(run_id: str) -> dict[str, Any]:
        try:
            result = backend.delete_run(run_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if result is None:
            raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
        return result

    @app.get("/api/compare")
    def api_compare(
        baseline: str = Query(..., description="baseline run_id"),
        candidate: str = Query(..., description="candidate run_id"),
        latency_threshold: float = Query(default=0.10, ge=0.0),
        throughput_threshold: float = Query(default=0.10, ge=0.0),
    ) -> dict[str, Any]:
        base = backend.get_record(baseline)
        if base is None:
            raise HTTPException(status_code=404, detail=f"baseline run not found: {baseline}")
        cand = backend.get_record(candidate)
        if cand is None:
            raise HTTPException(status_code=404, detail=f"candidate run not found: {candidate}")
        return backend.compare(
            base,
            cand,
            RegressionThresholds(
                latency_pct=latency_threshold,
                throughput_pct=throughput_threshold,
            ),
        )

    @app.get("/api/experiments")
    def api_experiments() -> list[dict[str, Any]]:
        return backend.list_experiments()

    @app.get("/api/experiments/{experiment_id}")
    def api_experiment_detail(experiment_id: str) -> dict[str, Any]:
        detail = backend.get_experiment(experiment_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"experiment not found: {experiment_id}")
        return detail

    @app.get("/api/compare_experiments")
    def api_compare_experiments(
        baseline_experiment: str = Query(..., description="baseline experiment_id"),
        candidate_experiment: str = Query(..., description="candidate experiment_id"),
        latency_threshold: float = Query(default=0.10, ge=0.0),
        throughput_threshold: float = Query(default=0.10, ge=0.0),
    ) -> dict[str, Any]:
        if backend.get_experiment(baseline_experiment) is None:
            raise HTTPException(
                status_code=404, detail=f"baseline experiment not found: {baseline_experiment}"
            )
        if backend.get_experiment(candidate_experiment) is None:
            raise HTTPException(
                status_code=404, detail=f"candidate experiment not found: {candidate_experiment}"
            )
        try:
            return backend.compare_experiments(
                baseline_experiment,
                candidate_experiment,
                RegressionThresholds(
                    latency_pct=latency_threshold,
                    throughput_pct=throughput_threshold,
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
    return app


app = create_app()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bench Web 控制台（只读）")
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=Path("out"),
        help="bench 数据目录（默认 out；若其下有 bench/runs.sqlite3 会自动识别）",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    args = parse_args(argv)
    print(
        f"Bench console: http://{args.host}:{args.port} (bench_dir={args.bench_dir})",
        flush=True,
    )
    uvicorn.run(create_app(args.bench_dir), host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
