"""RunRecord 持久化（schema v2）：SQLite 索引 + ``runs/<run_id>/`` 明细产物。"""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from tools.benchkit.schema import SCHEMA_VERSION, MetricSummary, RequestRecord, RunMeta, RunRecord

_ALL_COLUMNS: dict[str, str] = {
    "schema_version": "INTEGER NOT NULL DEFAULT 1",
    "created_at": "TEXT NOT NULL DEFAULT ''",
    "label": "TEXT NOT NULL DEFAULT ''",
    "mode": "TEXT NOT NULL DEFAULT ''",
    "model": "TEXT NOT NULL DEFAULT ''",
    "git_commit": "TEXT NOT NULL DEFAULT 'unknown'",
    "tags_json": "TEXT NOT NULL DEFAULT '[]'",
    "config_json": "TEXT NOT NULL DEFAULT '{}'",
    "summary_json": "TEXT NOT NULL DEFAULT '{}'",
    "artifact_dir": "TEXT NOT NULL DEFAULT ''",
    "ok": "INTEGER NOT NULL DEFAULT 0",
    "failed": "INTEGER NOT NULL DEFAULT 0",
    "total": "INTEGER NOT NULL DEFAULT 0",
    "ttft_p50_ms": "REAL",
    "ttft_p99_ms": "REAL",
    "itl_p50_ms": "REAL",
    "itl_p99_ms": "REAL",
    "tpot_p50_ms": "REAL",
    "e2el_p50_ms": "REAL",
    "output_throughput_tok_s": "REAL",
    "request_throughput_rps": "REAL",
    "wall_time_s": "REAL",
    "peak_memory_gb": "REAL",
    "steady_state_output_throughput_tok_s": "REAL",
    "steady_state_duration_s": "REAL",
    "steady_state_tokens": "REAL",
    "prompt_throughput_tok_s": "REAL",
    "prefill_throughput_tok_s": "REAL",
    "kv_utilization_peak": "REAL",
    "gpu_headroom_gb": "REAL",
    "experiment_id": "TEXT",
    "case_id": "TEXT",
    "workload_json": "TEXT",
    "engine_json": "TEXT",
    "environment_json": "TEXT",
    "scenario": "TEXT",
    "concurrency": "INTEGER",
    "input_len": "INTEGER",
    "output_len": "INTEGER",
    "shared_prefix_len": "INTEGER",
    "cache_state": "TEXT",
    "attention_backend": "TEXT",
    "kv_management": "TEXT",
    "prefix_cache_type": "TEXT",
    "scheduler_mode": "TEXT",
    "scheduler_policy": "TEXT",
    "parallelism_type": "TEXT",
    "model_quant": "TEXT",
    "kv_quant": "TEXT",
    "cuda_graph_enabled": "INTEGER",
    "overlap_scheduling": "INTEGER",
    "page_size": "INTEGER",
    "memory_ratio": "REAL",
    "num_pages": "INTEGER",
    "token_capacity": "INTEGER",
    "repeat_index": "INTEGER NOT NULL DEFAULT 0",
    "repeat_count": "INTEGER NOT NULL DEFAULT 1",
    "one_batch_prefill_ms": "REAL",
    "one_batch_decode_step_ms": "REAL",
    "one_batch_decode_tokens_per_s": "REAL",
    "optimization_module": "TEXT",
    "optimization_variant": "TEXT",
    "optimization_pair_id": "TEXT",
    "optimization_switch_key": "TEXT",
    "optimization_switch_value": "TEXT",
}

_DDL = (
    "CREATE TABLE IF NOT EXISTS runs (\n"
    "    run_id TEXT PRIMARY KEY,\n"
    + ",\n".join(f"    {name} {column_type}" for name, column_type in _ALL_COLUMNS.items())
    + "\n)"
)

_ROW_FIELDS = tuple(
    name
    for name in _ALL_COLUMNS
    if name
    not in (
        "tags_json",
        "config_json",
        "summary_json",
        "artifact_dir",
        "workload_json",
        "engine_json",
        "environment_json",
    )
)
_ROW_FIELDS = (
    "run_id",
    *_ROW_FIELDS,
)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _num(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return int(value)
    return value if isinstance(value, (int, float)) else None


def _switch_value_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _extract_dimensions(record: RunRecord) -> dict[str, Any]:
    workload = record.workload or {}
    engine = record.engine or {}
    model = engine.get("model") or {}
    attention = engine.get("attention") or {}
    kv_cache = engine.get("kv_cache") or {}
    scheduler = engine.get("scheduler") or {}
    parallelism = engine.get("parallelism") or {}
    cuda_graph = engine.get("cuda_graph") or {}
    model_quant = model.get("quantization") or {}
    kv_quant = kv_cache.get("quantization") or {}
    optimization = record.optimization or {}
    optimization_switch = optimization.get("switch") or {}
    summary = record.summary
    return {
        "experiment_id": record.experiment_id,
        "case_id": record.case_id,
        "experiment": record.experiment_id,
        "scenario": workload.get("scenario"),
        "concurrency": _num(workload.get("concurrency")),
        "input_len": _num(workload.get("input_len")),
        "output_len": _num(workload.get("output_len")),
        "shared_prefix_len": _num(workload.get("shared_prefix_len")),
        "cache_state": workload.get("cache_state"),
        "attention_backend": attention.get("backend"),
        "kv_management": kv_cache.get("management"),
        "prefix_cache_type": kv_cache.get("prefix_cache_type"),
        "scheduler_mode": scheduler.get("mode"),
        "scheduler_policy": scheduler.get("policy"),
        "parallelism_type": parallelism.get("type"),
        "model_quant": model_quant.get("method"),
        "kv_quant": kv_quant.get("method"),
        "cuda_graph_enabled": (int(bool(cuda_graph.get("enabled"))) if cuda_graph else None),
        "overlap_scheduling": (
            int(bool(scheduler.get("overlap_scheduling")))
            if scheduler.get("overlap_scheduling") is not None
            else None
        ),
        "page_size": kv_cache.get("page_size") or attention.get("page_size"),
        "memory_ratio": kv_cache.get("memory_ratio") or kv_cache.get("gpu_memory_utilization"),
        "num_pages": _num(kv_cache.get("num_pages")),
        "token_capacity": _num(kv_cache.get("token_capacity")),
        "prompt_throughput_tok_s": summary.prompt_throughput_tok_s,
        "prefill_throughput_tok_s": summary.prefill_throughput_tok_s,
        "kv_utilization_peak": (summary.kv or {}).get("utilization_peak"),
        "gpu_headroom_gb": (summary.memory or {}).get("gpu_headroom_gb"),
        "one_batch_prefill_ms": (
            (summary.one_batch.get("prefill_ms") or {}).get("median") if summary.one_batch else None
        ),
        "one_batch_decode_step_ms": (
            (summary.one_batch.get("decode_step_ms") or {}).get("median")
            if summary.one_batch
            else None
        ),
        "one_batch_decode_tokens_per_s": (
            summary.one_batch.get("decode_tokens_per_s") if summary.one_batch else None
        ),
        "optimization_module": optimization.get("module") or None,
        "optimization_variant": optimization.get("variant") or None,
        "optimization_pair_id": optimization.get("pair_id") or None,
        "optimization_switch_key": optimization_switch.get("key") or None,
        "optimization_switch_value": _switch_value_text(optimization_switch.get("value")),
    }


class RunStore:
    def __init__(self, root: str | Path = "out/bench", *, readonly: bool = False) -> None:
        self.root = Path(root)
        self.readonly = readonly
        self.db_path = self.root / "runs.sqlite3"
        if readonly:
            if not self.db_path.exists():
                raise FileNotFoundError(self.db_path)
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self.readonly:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        else:
            conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            if not self.readonly:
                conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(_DDL)
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
            for column, column_type in _ALL_COLUMNS.items():
                if column not in existing:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {column} {column_type}")

    def save(self, record: RunRecord) -> Path:
        if self.readonly:
            raise RuntimeError("cannot save to a read-only RunStore")
        run_id = record.meta.run_id
        rel_dir = Path("runs") / run_id
        artifact_dir = self.root / rel_dir
        artifact_dir.mkdir(parents=True, exist_ok=True)

        config_payload = {
            "schema_version": record.schema_version,
            "experiment_id": record.experiment_id,
            "case_id": record.case_id,
            "meta": record.meta.to_dict(),
            "config": record.config,
            "workload": record.workload,
            "engine": record.engine,
            "environment": record.environment,
            "correctness": record.correctness,
            "repeat_index": record.repeat_index,
            "repeat_count": record.repeat_count,
            "variance_warnings": list(record.variance_warnings),
            "optimization": record.optimization,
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
        (artifact_dir / "correctness_outputs.jsonl").write_text(
            "".join(_dump(item) + "\n" for item in record.correctness_outputs), encoding="utf-8"
        )

        summary = record.summary
        dimensions = _extract_dimensions(record)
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
            "steady_state_output_throughput_tok_s": summary.steady_state_output_throughput_tok_s,
            "steady_state_duration_s": summary.steady_state_duration_s,
            "steady_state_tokens": summary.steady_state_tokens,
            "workload_json": _dump(record.workload),
            "engine_json": _dump(record.engine),
            "environment_json": _dump(record.environment),
            "prompt_throughput_tok_s": dimensions["prompt_throughput_tok_s"],
            "prefill_throughput_tok_s": dimensions["prefill_throughput_tok_s"],
            "kv_utilization_peak": dimensions["kv_utilization_peak"],
            "gpu_headroom_gb": dimensions["gpu_headroom_gb"],
            "experiment_id": dimensions["experiment_id"],
            "case_id": dimensions["case_id"],
            "scenario": dimensions["scenario"],
            "concurrency": dimensions["concurrency"],
            "input_len": dimensions["input_len"],
            "output_len": dimensions["output_len"],
            "shared_prefix_len": dimensions["shared_prefix_len"],
            "cache_state": dimensions["cache_state"],
            "attention_backend": dimensions["attention_backend"],
            "kv_management": dimensions["kv_management"],
            "prefix_cache_type": dimensions["prefix_cache_type"],
            "scheduler_mode": dimensions["scheduler_mode"],
            "scheduler_policy": dimensions["scheduler_policy"],
            "parallelism_type": dimensions["parallelism_type"],
            "model_quant": dimensions["model_quant"],
            "kv_quant": dimensions["kv_quant"],
            "cuda_graph_enabled": dimensions["cuda_graph_enabled"],
            "overlap_scheduling": dimensions["overlap_scheduling"],
            "page_size": dimensions["page_size"],
            "memory_ratio": dimensions["memory_ratio"],
            "num_pages": dimensions["num_pages"],
            "token_capacity": dimensions["token_capacity"],
            "repeat_index": record.repeat_index,
            "repeat_count": record.repeat_count,
            "one_batch_prefill_ms": dimensions["one_batch_prefill_ms"],
            "one_batch_decode_step_ms": dimensions["one_batch_decode_step_ms"],
            "one_batch_decode_tokens_per_s": dimensions["one_batch_decode_tokens_per_s"],
            "optimization_module": dimensions["optimization_module"],
            "optimization_variant": dimensions["optimization_variant"],
            "optimization_pair_id": dimensions["optimization_pair_id"],
            "optimization_switch_key": dimensions["optimization_switch_key"],
            "optimization_switch_value": dimensions["optimization_switch_value"],
        }
        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        with self._connect() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO runs ({columns}) VALUES ({placeholders})",
                tuple(row.values()),
            )
        return artifact_dir

    def delete(self, run_id: str) -> bool:
        if self.readonly:
            raise RuntimeError("cannot delete from a read-only RunStore")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT artifact_dir FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return False
            artifact_rel = row["artifact_dir"] or str(Path("runs") / run_id)
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        root_resolved = self.root.resolve()
        artifact_dir = (self.root / artifact_rel).resolve()
        if root_resolved in artifact_dir.parents:
            if artifact_dir.is_dir():
                shutil.rmtree(artifact_dir)
            elif artifact_dir.exists():
                artifact_dir.unlink()
        return True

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

        correctness_outputs: list[dict[str, Any]] = []
        outputs_path = artifact_dir / "correctness_outputs.jsonl"
        if outputs_path.exists():
            for line in outputs_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    correctness_outputs.append(json.loads(line))

        return RunRecord(
            schema_version=int(config_payload.get("schema_version", SCHEMA_VERSION)),
            meta=RunMeta.from_dict(config_payload.get("meta") or {}),
            config=dict(config_payload.get("config") or {}),
            summary=MetricSummary.from_dict(summary_payload),
            requests=requests,
            server_stats=server_stats,
            correctness=config_payload.get("correctness"),
            experiment_id=config_payload.get("experiment_id"),
            case_id=config_payload.get("case_id"),
            workload=dict(config_payload.get("workload") or {}),
            engine=dict(config_payload.get("engine") or {}),
            environment=dict(config_payload.get("environment") or {}),
            repeat_index=int(config_payload.get("repeat_index", 0) or 0),
            repeat_count=int(config_payload.get("repeat_count", 1) or 1),
            variance_warnings=[str(item) for item in config_payload.get("variance_warnings") or []],
            correctness_outputs=correctness_outputs,
            optimization=(
                dict(config_payload["optimization"])
                if isinstance(config_payload.get("optimization"), dict)
                else None
            ),
        )

    def list_runs(
        self,
        *,
        model: str | None = None,
        label: str | None = None,
        mode: str | None = None,
        git_commit: str | None = None,
        tag: str | None = None,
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
        cuda_graph_enabled: bool | int | None = None,
        overlap_scheduling: bool | int | None = None,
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
        limit: int | None = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        with self._connect() as conn:
            existing_columns = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}

            def add_eq(column: str, value: Any) -> bool:
                if value is None:
                    return True
                if column not in existing_columns:
                    return False
                clauses.append(f"{column} = ?")
                params.append(value)
                return True

            filters = (
                ("model", model),
                ("label", label),
                ("mode", mode),
                ("git_commit", git_commit),
                ("experiment_id", experiment_id),
                ("scenario", scenario),
                ("concurrency", concurrency),
                ("input_len", input_len),
                ("output_len", output_len),
                ("cache_state", cache_state),
                ("attention_backend", attention_backend),
                ("kv_management", kv_management),
                ("prefix_cache_type", prefix_cache_type),
                ("scheduler_mode", scheduler_mode),
                ("scheduler_policy", scheduler_policy),
                ("parallelism_type", parallelism_type),
                ("model_quant", model_quant),
                ("kv_quant", kv_quant),
                ("page_size", page_size),
                ("memory_ratio", memory_ratio),
                ("num_pages", num_pages),
                ("token_capacity", token_capacity),
                ("optimization_module", optimization_module),
                ("optimization_variant", optimization_variant),
                ("optimization_pair_id", optimization_pair_id),
                ("optimization_switch_key", optimization_switch_key),
                ("optimization_switch_value", optimization_switch_value),
            )
            for column, value in filters:
                if not add_eq(column, value):
                    return []
            if cuda_graph_enabled is not None:
                if "cuda_graph_enabled" not in existing_columns:
                    return []
                add_eq("cuda_graph_enabled", int(bool(cuda_graph_enabled)))
            if overlap_scheduling is not None:
                if "overlap_scheduling" not in existing_columns:
                    return []
                add_eq("overlap_scheduling", int(bool(overlap_scheduling)))
            for column, value, op in (
                ("concurrency", concurrency_min, ">="),
                ("concurrency", concurrency_max, "<="),
                ("input_len", input_len_min, ">="),
                ("input_len", input_len_max, "<="),
                ("memory_ratio", memory_ratio_min, ">="),
                ("memory_ratio", memory_ratio_max, "<="),
            ):
                if value is not None:
                    if column not in existing_columns:
                        return []
                    clauses.append(f"{column} {op} ?")
                    params.append(value)

            where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
            select_fields = [field for field in _ROW_FIELDS if field in existing_columns]
            select_fields.extend(["tags_json", "summary_json", "artifact_dir"])
            rows = conn.execute(
                f"SELECT {', '.join(select_fields)} FROM runs"
                f"{where} ORDER BY created_at DESC, run_id DESC",
                tuple(params),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            tags = json.loads(row["tags_json"])
            if tag is not None and tag not in tags:
                continue
            item = {
                field: (row[field] if field in existing_columns else None) for field in _ROW_FIELDS
            }
            item["tags"] = tags
            item["summary"] = json.loads(row["summary_json"])
            item["artifact_dir"] = row["artifact_dir"]
            results.append(item)
            if limit is not None and len(results) >= limit:
                break
        return results


def save_record(record: RunRecord, root: str | Path = "out/bench") -> Path:
    return RunStore(root).save(record)
