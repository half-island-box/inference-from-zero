"""控制台统一 Catalog：合并 bench store 与 legacy JSON 只读适配产物。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from console.prompts import PromptResolver
from tools.benchkit import experiments as experiments_mod
from tools.benchkit.adapters import (
    artifact_to_list_row,
    compare_artifacts,
    resolve_store_dir,
    scan_legacy_artifacts,
)
from tools.benchkit.compare import RegressionThresholds
from tools.benchkit.spec import flatten_optimization, infer_optimization
from tools.benchkit.store import RunStore


class ConsoleCatalog:
    def __init__(self, root: str | Path = "out") -> None:
        self.root = Path(root)
        self.store_dir = resolve_store_dir(self.root)
        self._legacy_cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        self.prompt_resolver = PromptResolver()

    @property
    def has_store(self) -> bool:
        return (self.store_dir / "runs.sqlite3").exists()

    def _store(self) -> RunStore:
        return RunStore(self.store_dir, readonly=True)

    @staticmethod
    def _augment_store_row(row: dict[str, Any]) -> dict[str, Any]:
        item = dict(row)
        item["source"] = "bench_store"
        item["artifact_kind"] = row.get("mode") or "serving"
        item["source_path"] = row.get("artifact_dir") or f"runs/{row.get('run_id')}"
        item["repeat_index"] = row.get("repeat_index") or 0
        item["repeat_count"] = row.get("repeat_count") or 1
        module = row.get("optimization_module")
        variant = row.get("optimization_variant")
        pair_id = row.get("optimization_pair_id")
        switch_key = row.get("optimization_switch_key")
        switch_value = row.get("optimization_switch_value")
        inferred_flag = False
        if not module:
            inferred = infer_optimization(row)
            if inferred is not None:
                dims = flatten_optimization(inferred)
                module = dims["optimization_module"]
                variant = dims["optimization_variant"]
                pair_id = dims["optimization_pair_id"]
                switch_key = dims["optimization_switch_key"]
                switch_value = dims["optimization_switch_value"]
                inferred_flag = True
        item["optimization_module"] = module
        item["optimization_variant"] = variant
        item["optimization_pair_id"] = pair_id
        item["optimization_switch_key"] = switch_key
        item["optimization_switch_value"] = switch_value
        item["optimization_inferred"] = inferred_flag
        item["optimization"] = (
            {
                "module": module,
                "variant": variant,
                "pair_id": pair_id,
                "switch": {"key": switch_key, "value": switch_value},
            }
            if module
            else None
        )
        item["capabilities"] = {
            "timing": "full",
            "correctness": False,
            "derived_metrics": [],
            "has_server_stats": False,
            "has_logits": False,
        }
        return item

    @staticmethod
    def _matches_legacy_filters(item: dict[str, Any], filters: dict[str, Any]) -> bool:
        exact_keys = (
            "model",
            "label",
            "mode",
            "commit",
            "kind",
            "experiment_id",
            "scenario",
            "concurrency",
            "input_len",
            "output_len",
            "cache_state",
            "attention_backend",
            "kv_management",
            "prefix_cache_type",
            "scheduler_mode",
            "scheduler_policy",
            "parallelism_type",
            "model_quant",
            "kv_quant",
            "page_size",
            "memory_ratio",
            "num_pages",
            "token_capacity",
            "optimization_module",
            "optimization_variant",
            "optimization_pair_id",
            "optimization_switch_key",
            "optimization_switch_value",
        )
        field_map = {"commit": "git_commit", "kind": "artifact_kind"}
        for key in exact_keys:
            filter_value = filters.get(key)
            if filter_value is None:
                continue
            item_value = item.get(field_map.get(key, key))
            if item_value != filter_value:
                return False
        cuda_filter = filters.get("cuda_graph_enabled")
        if cuda_filter is not None:
            item_cuda = item.get("cuda_graph_enabled")
            normalized = int(bool(item_cuda)) if item_cuda is not None else None
            if normalized != int(bool(cuda_filter)):
                return False
        overlap_filter = filters.get("overlap_scheduling")
        if overlap_filter is not None:
            item_overlap = item.get("overlap_scheduling")
            normalized = int(bool(item_overlap)) if item_overlap is not None else None
            if normalized != int(bool(overlap_filter)):
                return False
        for field, min_key, max_key in (
            ("concurrency", "concurrency_min", "concurrency_max"),
            ("input_len", "input_len_min", "input_len_max"),
            ("memory_ratio", "memory_ratio_min", "memory_ratio_max"),
        ):
            value = item.get(field)
            minimum = filters.get(min_key)
            maximum = filters.get(max_key)
            if minimum is not None:
                if not isinstance(value, (int, float)) or value < minimum:
                    return False
            if maximum is not None:
                if not isinstance(value, (int, float)) or value > maximum:
                    return False
        tag = filters.get("tag")
        if tag is not None and tag not in (item.get("tags") or []):
            return False
        return True

    @staticmethod
    def _matches_optimization_filters(item: dict[str, Any], filters: dict[str, Any]) -> bool:
        for key in (
            "optimization_module",
            "optimization_variant",
            "optimization_pair_id",
            "optimization_switch_key",
            "optimization_switch_value",
        ):
            expected = filters.get(key)
            if expected is None:
                continue
            actual = item.get(key)
            if actual is None:
                return False
            if key == "optimization_switch_value":
                if str(actual).lower() != str(expected).lower():
                    return False
            elif str(actual) != str(expected):
                return False
        return True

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
        filters: dict[str, Any] = {
            "model": model,
            "label": label,
            "mode": mode,
            "commit": commit,
            "tag": tag,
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
        rows: list[dict[str, Any]] = []
        if source in (None, "bench_store") and self.has_store:
            store_rows = self._store().list_runs(
                model=model,
                label=label,
                mode=mode,
                git_commit=commit,
                tag=tag,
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
                limit=None,
            )
            for row in store_rows:
                item = self._augment_store_row(row)
                if kind is not None and item.get("artifact_kind") != kind:
                    continue
                if not self._matches_optimization_filters(item, filters):
                    continue
                rows.append(item)
        if source in (None, "legacy_json"):
            for artifact in self._legacy_artifacts():
                item = artifact_to_list_row(artifact)
                if not self._matches_legacy_filters(item, filters):
                    continue
                if not self._matches_optimization_filters(item, filters):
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
                inferred_flag = False
                if data.get("optimization") is None:
                    scheduler = record.engine.get("scheduler") or {}
                    cuda_graph = record.engine.get("cuda_graph") or {}
                    inferred = infer_optimization(
                        {
                            "label": record.meta.label,
                            "experiment_id": record.experiment_id,
                            "overlap_scheduling": scheduler.get("overlap_scheduling"),
                            "cuda_graph_enabled": cuda_graph.get("enabled"),
                        }
                    )
                    if inferred is not None:
                        data["optimization"] = inferred
                        inferred_flag = True
                data["optimization_inferred"] = inferred_flag
                trace = record.config.get("profile_trace") or (
                    (record.summary.one_batch or {}).get("profile_trace")
                    if record.summary.one_batch
                    else None
                )
                if trace:
                    trace_path = Path(str(trace)).expanduser()
                    exists = trace_path.is_file()
                    data["profile_trace"] = {
                        "path": str(trace_path),
                        "exists": exists,
                        "size_bytes": trace_path.stat().st_size if exists else None,
                        "url": f"/api/runs/{run_id}/profile_trace" if exists else None,
                    }
                else:
                    data["profile_trace"] = None
                return self.prompt_resolver.enrich_artifact(data)
        for artifact in self._legacy_artifacts():
            if artifact["meta"]["run_id"] == run_id:
                return self.prompt_resolver.enrich_artifact(artifact)
        return None

    def get_request_prompt(self, run_id: str, index: int) -> dict[str, Any] | None:
        artifact = self.get_artifact(run_id)
        if artifact is None:
            return None
        requests = artifact.get("requests") or []
        if not any(isinstance(item, Mapping) and item.get("index") == index for item in requests):
            return None
        result = self.prompt_resolver.resolve(artifact, index, allow_exact=True)
        result["run_id"] = run_id
        return result

    def compare(
        self,
        baseline: dict[str, Any],
        candidate: dict[str, Any],
        thresholds: RegressionThresholds | None = None,
    ) -> dict[str, Any]:
        return compare_artifacts(baseline, candidate, thresholds)

    def delete_run(self, run_id: str) -> dict[str, Any] | None:
        if self.has_store:
            record = self._store().get(run_id)
            if record is not None:
                writable = RunStore(self.store_dir)
                if not writable.delete(run_id):
                    return None
                experiments_mod.cleanup_experiment_after_delete(
                    writable, record.experiment_id, record.case_id, run_id
                )
                return {
                    "deleted": True,
                    "run_id": run_id,
                    "experiment_id": record.experiment_id,
                    "case_id": record.case_id,
                }
        for artifact in self._legacy_artifacts():
            if artifact["meta"]["run_id"] == run_id:
                raise PermissionError("legacy_json 产物为只读文件，不支持在控制台删除")
        return None

    def profile_trace_path(self, run_id: str) -> Path | None:
        artifact = self.get_artifact(run_id)
        if artifact is None:
            return None
        trace = artifact.get("profile_trace")
        if not isinstance(trace, dict) or not trace.get("exists"):
            return None
        path = Path(str(trace.get("path"))).expanduser()
        return path if path.is_file() else None

    def optimization_pairs(self, filters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        kwargs = dict(filters or {})
        kwargs["limit"] = None
        rows = self.list_runs(**kwargs)
        return experiments_mod.group_optimization_pairs(rows)

    def list_experiments(self) -> list[dict[str, Any]]:
        if not self.has_store:
            return []
        return experiments_mod.list_experiments(self._store())

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        if not self.has_store:
            return None
        return experiments_mod.get_experiment_detail(self._store(), experiment_id)

    def compare_experiments(
        self,
        baseline_experiment: str,
        candidate_experiment: str,
        thresholds: RegressionThresholds | None = None,
    ) -> dict[str, Any]:
        if not self.has_store:
            raise ValueError("no bench store available")
        return experiments_mod.compare_experiments(
            self._store(), baseline_experiment, candidate_experiment, thresholds
        )
