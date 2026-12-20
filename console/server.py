"""Bench Web 控制台 API（P4）：只读读取 bench 数据（默认 out，自动识别 out/bench）并服务单页前端。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from tools.benchkit.compare import RegressionThresholds, compare_runs
from tools.benchkit.store import RunStore

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class ConsoleBackend:
    def __init__(self, bench_dir: str | Path = "out") -> None:
        self.bench_dir = Path(bench_dir)

    @property
    def store_dir(self) -> Path:
        """解析实际数据目录：优先传入目录本身，其次其下的 bench/ 子目录。"""
        if (self.bench_dir / "runs.sqlite3").exists():
            return self.bench_dir
        nested = self.bench_dir / "bench"
        if (nested / "runs.sqlite3").exists():
            return nested
        return self.bench_dir

    @property
    def has_store(self) -> bool:
        return (self.store_dir / "runs.sqlite3").exists()

    def _store(self) -> RunStore:
        return RunStore(self.store_dir)

    def list_runs(
        self,
        *,
        model: str | None = None,
        label: str | None = None,
        mode: str | None = None,
        commit: str | None = None,
        tag: str | None = None,
        limit: int | None = 200,
    ) -> list[dict[str, Any]]:
        if not self.has_store:
            return []
        return self._store().list_runs(
            model=model,
            label=label,
            mode=mode,
            git_commit=commit,
            tag=tag,
            limit=limit,
        )

    def get_record(self, run_id: str) -> Any:
        if not self.has_store:
            return None
        return self._store().get(run_id)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "bench_dir": str(self.bench_dir),
            "store_dir": str(self.store_dir),
            "has_store": self.has_store,
        }


def create_app(bench_dir: str | Path = "out") -> FastAPI:
    backend = ConsoleBackend(bench_dir)
    app = FastAPI(title="inference-from-zero Bench Console", version="0.1.0")
    app.state.backend = backend

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return backend.health()

    @app.get("/api/runs")
    def api_runs(
        model: str | None = Query(default=None),
        label: str | None = Query(default=None),
        mode: str | None = Query(default=None),
        git_commit: str | None = Query(default=None, alias="commit"),
        tag: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=2000),
    ) -> list[dict[str, Any]]:
        return backend.list_runs(
            model=model,
            label=label,
            mode=mode,
            commit=git_commit,
            tag=tag,
            limit=limit,
        )

    @app.get("/api/runs/{run_id}")
    def api_run_detail(run_id: str) -> dict[str, Any]:
        record = backend.get_record(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
        return record.to_dict()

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
        result = compare_runs(
            base,
            cand,
            RegressionThresholds(
                latency_pct=latency_threshold,
                throughput_pct=throughput_threshold,
            ),
        )
        data = result.to_dict()
        data["baseline_meta"] = base.meta.to_dict()
        data["candidate_meta"] = cand.meta.to_dict()
        data["baseline_correctness"] = base.correctness
        data["candidate_correctness"] = cand.correctness
        return data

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
