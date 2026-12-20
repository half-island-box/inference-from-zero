"""控制台统一 Catalog：合并 bench store 与 legacy JSON 只读适配产物。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.benchkit.adapters import (
    artifact_to_list_row,
    compare_artifacts,
    resolve_store_dir,
    scan_legacy_artifacts,
)
from tools.benchkit.compare import RegressionThresholds
from tools.benchkit.store import RunStore


class ConsoleCatalog:
    def __init__(self, root: str | Path = "out") -> None:
        self.root = Path(root)
        self.store_dir = resolve_store_dir(self.root)
        self._legacy_cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}

    @property
    def has_store(self) -> bool:
        return (self.store_dir / "runs.sqlite3").exists()

    def _store(self) -> RunStore:
        return RunStore(self.store_dir)

    @staticmethod
    def _augment_store_row(row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        item["source"] = "bench_store"
        item["artifact_kind"] = row.get("mode") or "serving"
        item["source_path"] = row.get("artifact_dir") or f"runs/{row.get('run_id')}"
        item["capabilities"] = {
            "timing": "full",
            "correctness": False,
            "derived_metrics": [],
            "has_server_stats": False,
            "has_logits": False,
        }
        return item

    def _legacy_artifacts(self) -> list[dict[str, Any]]:
        return scan_legacy_artifacts(self.root, cache=self._legacy_cache)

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
        limit: int | None = 200,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if source in (None, "bench_store") and self.has_store:
            for row in self._store().list_runs(
                model=model,
                label=label,
                mode=mode,
                git_commit=commit,
                tag=tag,
                limit=None,
            ):
                item = self._augment_store_row(row)
                if kind is not None and item.get("artifact_kind") != kind:
                    continue
                rows.append(item)
        if source in (None, "legacy_json"):
            for artifact in self._legacy_artifacts():
                item = artifact_to_list_row(artifact)
                if kind is not None and item.get("artifact_kind") != kind:
                    continue
                if model is not None and item.get("model") != model:
                    continue
                if label is not None and item.get("label") != label:
                    continue
                if mode is not None and item.get("mode") != mode:
                    continue
                if commit is not None and item.get("git_commit") != commit:
                    continue
                if tag is not None and tag not in (item.get("tags") or []):
                    continue
                rows.append(item)
        rows.sort(
            key=lambda item: (item.get("created_at") or "", item.get("run_id") or ""),
            reverse=True,
        )
        if limit is not None:
            rows = rows[:limit]
        return rows

    def get_artifact(self, run_id: str) -> dict[str, Any] | None:
        if self.has_store:
            record = self._store().get(run_id)
            if record is not None:
                data = record.to_dict()
                data["source"] = "bench_store"
                data["artifact_kind"] = record.meta.mode
                data["source_path"] = f"runs/{run_id}"
                data["capabilities"] = {
                    "timing": "full",
                    "correctness": record.correctness is not None,
                    "derived_metrics": [],
                    "has_server_stats": bool(record.server_stats),
                    "has_logits": False,
                }
                data["cases"] = []
                data["logits"] = None
                return data
        for artifact in self._legacy_artifacts():
            if artifact["meta"]["run_id"] == run_id:
                return artifact
        return None

    def compare(
        self,
        baseline: dict[str, Any],
        candidate: dict[str, Any],
        thresholds: RegressionThresholds | None = None,
    ) -> dict[str, Any]:
        return compare_artifacts(baseline, candidate, thresholds)
