"""RunRecord 持久化：SQLite 索引 + ``runs/<run_id>/`` 明细产物。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from tools.benchkit.schema import SCHEMA_VERSION, MetricSummary, RequestRecord, RunMeta, RunRecord

_DDL = """
CREATE TABLE IF NOT EXISTS runs (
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
    peak_memory_gb REAL,
    steady_state_output_throughput_tok_s REAL,
    steady_state_duration_s REAL,
    steady_state_tokens REAL
)
"""

# 旧库缺列时自动补齐，不改 schema_version
_NEW_COLUMNS: dict[str, str] = {
    "steady_state_output_throughput_tok_s": "REAL",
    "steady_state_duration_s": "REAL",
    "steady_state_tokens": "REAL",
}

_ROW_FIELDS = (
    "run_id",
    "created_at",
    "label",
    "mode",
    "model",
    "git_commit",
    "ok",
    "failed",
    "total",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "itl_p50_ms",
    "itl_p99_ms",
    "tpot_p50_ms",
    "e2el_p50_ms",
    "output_throughput_tok_s",
    "request_throughput_rps",
    "wall_time_s",
    "peak_memory_gb",
    "steady_state_output_throughput_tok_s",
    "steady_state_duration_s",
    "steady_state_tokens",
)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


class RunStore:
    def __init__(self, root: str | Path = "out/bench") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "runs.sqlite3"
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(_DDL)
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
            for column, column_type in _NEW_COLUMNS.items():
                if column not in existing:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {column_type}")

    def save(self, record: RunRecord) -> Path:
        run_id = record.meta.run_id
        rel_dir = Path("runs") / run_id
        artifact_dir = self.root / rel_dir
        artifact_dir.mkdir(parents=True, exist_ok=True)

        config_payload = {
            "schema_version": record.schema_version,
            "meta": record.meta.to_dict(),
            "config": record.config,
            "correctness": record.correctness,
        }
        (artifact_dir / "config.json").write_text(
            json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (artifact_dir / "metrics.json").write_text(
            json.dumps(record.summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (artifact_dir / "requests.jsonl").write_text(
            "".join(_dump(req.to_dict()) + "\n" for req in record.requests), encoding="utf-8"
        )
        (artifact_dir / "server_stats.jsonl").write_text(
            "".join(_dump(item) + "\n" for item in record.server_stats), encoding="utf-8"
        )

        summary = record.summary
        row = {
            "run_id": run_id,
            "schema_version": record.schema_version,
            "created_at": record.meta.created_at,
            "label": record.meta.label,
            "mode": record.meta.mode,
            "model": record.meta.model,
            "git_commit": record.meta.git_commit,
            "tags_json": _dump(record.meta.tags),
            "config_json": _dump(record.config),
            "summary_json": _dump(summary.to_dict()),
            "artifact_dir": str(rel_dir),
            "ok": summary.ok,
            "failed": summary.failed,
            "total": summary.total,
            "ttft_p50_ms": summary.ttft_ms.get("p50"),
            "ttft_p99_ms": summary.ttft_ms.get("p99"),
            "itl_p50_ms": summary.itl_ms.get("p50"),
            "itl_p99_ms": summary.itl_ms.get("p99"),
            "tpot_p50_ms": summary.tpot_ms.get("p50"),
            "e2el_p50_ms": summary.e2el_ms.get("p50"),
            "output_throughput_tok_s": summary.output_throughput_tok_s,
            "request_throughput_rps": summary.request_throughput_rps,
            "wall_time_s": summary.wall_time_s,
            "peak_memory_gb": summary.peak_memory_gb,
            "steady_state_output_throughput_tok_s": (summary.steady_state_output_throughput_tok_s),
            "steady_state_duration_s": summary.steady_state_duration_s,
            "steady_state_tokens": summary.steady_state_tokens,
        }
        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        with self._connect() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO runs ({columns}) VALUES ({placeholders})",
                tuple(row.values()),
            )
        return artifact_dir

    def get(self, run_id: str) -> RunRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT artifact_dir FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        artifact_dir = self.root / row["artifact_dir"]
        if not artifact_dir.exists():
            return None
        config_payload = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
        summary_payload = json.loads((artifact_dir / "metrics.json").read_text(encoding="utf-8"))

        requests: list[RequestRecord] = []
        requests_path = artifact_dir / "requests.jsonl"
        if requests_path.exists():
            for line in requests_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    requests.append(RequestRecord.from_dict(json.loads(line)))

        server_stats: list[dict[str, Any]] = []
        stats_path = artifact_dir / "server_stats.jsonl"
        if stats_path.exists():
            for line in stats_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    server_stats.append(json.loads(line))

        return RunRecord(
            schema_version=int(config_payload.get("schema_version", SCHEMA_VERSION)),
            meta=RunMeta.from_dict(config_payload.get("meta") or {}),
            config=dict(config_payload.get("config") or {}),
            summary=MetricSummary.from_dict(summary_payload),
            requests=requests,
            server_stats=server_stats,
            correctness=config_payload.get("correctness"),
        )

    def list_runs(
        self,
        *,
        model: str | None = None,
        label: str | None = None,
        mode: str | None = None,
        git_commit: str | None = None,
        tag: str | None = None,
        limit: int | None = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if label is not None:
            clauses.append("label = ?")
            params.append(label)
        if mode is not None:
            clauses.append("mode = ?")
            params.append(mode)
        if git_commit is not None:
            clauses.append("git_commit = ?")
            params.append(git_commit)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(_ROW_FIELDS)}, tags_json, summary_json, artifact_dir FROM runs"
                f"{where} ORDER BY created_at DESC, run_id DESC",
                tuple(params),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            tags = json.loads(row["tags_json"])
            if tag is not None and tag not in tags:
                continue
            item = {field: row[field] for field in _ROW_FIELDS}
            item["tags"] = tags
            item["summary"] = json.loads(row["summary_json"])
            item["artifact_dir"] = row["artifact_dir"]
            results.append(item)
            if limit is not None and len(results) >= limit:
                break
        return results


def save_record(record: RunRecord, root: str | Path = "out/bench") -> Path:
    return RunStore(root).save(record)
