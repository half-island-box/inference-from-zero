"""控制台方案 A：从 run 产物或配置按需还原请求 prompt（只读、不落库）。"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

from tools.benchkit import datasets

_PREVIEW_CHARS = 200
_TOKEN_PREVIEW_LIMIT = 24
_DEFAULT_VOCAB_SIZE = 151936
_MODEL_VOCAB_SIZES = {
    "Qwen/Qwen3-0.6B": 151936,
    "Qwen/Qwen3-8B": 151936,
}
# 控制台只下载 tokenizer 相关文件，避免把模型权重拉到本地
_TOKENIZER_ALLOW_PATTERNS = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
)


def load_tokenizer(model: str, model_source: str = "modelscope") -> Any:
    """按项目约定加载 tokenizer（模型下载统一走 ModelScope）。"""
    from transformers import AutoTokenizer

    model_path = Path(model).expanduser()
    if model_path.is_dir():
        return AutoTokenizer.from_pretrained(str(model_path))
    if model_source == "modelscope":
        from modelscope import snapshot_download

        cache_dir = os.path.expanduser(os.getenv("MINISGL_MODEL_DIR", "~/data"))
        path = snapshot_download(
            model,
            cache_dir=cache_dir,
            allow_file_pattern=list(_TOKENIZER_ALLOW_PATTERNS),
        )
        return AutoTokenizer.from_pretrained(str(path))

    repo_python = Path(__file__).resolve().parents[1] / "python"
    if repo_python.is_dir() and str(repo_python) not in sys.path:
        sys.path.insert(0, str(repo_python))
    from minisgl.utils import load_tokenizer as _load_tokenizer

    return _load_tokenizer(model, model_source)


def _cache_put(cache: dict[Any, Any], key: Any, value: Any, limit: int = 64) -> None:
    if key not in cache and len(cache) >= limit:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _text_preview(text: str, limit: int = _PREVIEW_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def _token_preview(token_ids: list[int], limit: int = _TOKEN_PREVIEW_LIMIT) -> str:
    shown = ", ".join(str(item) for item in token_ids[:limit])
    suffix = ", …" if len(token_ids) > limit else ""
    return f"[{shown}{suffix}]"


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


class PromptResolver:
    """解析单个请求对应的 prompt：优先产物自带，其次按配置确定性还原。"""

    def __init__(self, *, tokenizer_loader: Callable[[str, str], Any] | None = None) -> None:
        self._tokenizer_loader = tokenizer_loader or load_tokenizer
        self._tokenizers: dict[tuple[str, str], Any] = {}
        self._tokenizer_errors: dict[tuple[str, str], str] = {}
        self._text_cache: dict[tuple[str, str], list[str]] = {}
        self._token_cache: dict[tuple[str, str], list[list[int]]] = {}
        self._exact_cache: dict[tuple[tuple[str, str], int], str] = {}

    # ------------------------------------------------------------------ 结果构造
    @staticmethod
    def _result(
        index: int,
        *,
        source: str,
        kind: str | None = None,
        prompt: str | None = None,
        token_ids: list[int] | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        if kind == "tokens" and token_ids is not None:
            preview = _token_preview(token_ids)
            chars = None
            token_count: int | None = len(token_ids)
        elif prompt is not None:
            preview = _text_preview(prompt)
            chars = len(prompt)
            token_count = None
        else:
            preview = None
            chars = None
            token_count = None
        return {
            "index": index,
            "source": source,
            "kind": kind,
            "prompt": prompt,
            "prompt_preview": preview,
            "prompt_chars": chars,
            "token_ids": list(token_ids) if token_ids is not None else None,
            "token_count": token_count,
            "reason": reason,
        }

    def _text_result(self, index: int, text: str, *, source: str) -> dict[str, Any]:
        return self._result(index, source=source, kind="text", prompt=text)

    def _token_result(self, index: int, token_ids: list[int], *, source: str) -> dict[str, Any]:
        return self._result(index, source=source, kind="tokens", token_ids=token_ids)

    def _unavailable(self, index: int, reason: str) -> dict[str, Any]:
        return self._result(index, source="unavailable", reason=reason)

    def _lazy(self, index: int) -> dict[str, Any]:
        return self._result(index, source="lazy", kind="text")

    # ------------------------------------------------------------------ 配置读取
    @staticmethod
    def _config(artifact: Mapping[str, Any]) -> dict[str, Any]:
        config = artifact.get("config")
        return dict(config) if isinstance(config, Mapping) else {}

    @staticmethod
    def _mode(artifact: Mapping[str, Any]) -> str:
        meta = artifact.get("meta")
        meta_mode = meta.get("mode") if isinstance(meta, Mapping) else None
        config = artifact.get("config")
        config_mode = config.get("mode") if isinstance(config, Mapping) else None
        return str(artifact.get("artifact_kind") or meta_mode or config_mode or "serving")

    @staticmethod
    def _serving_params(artifact: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
        config = PromptResolver._config(artifact)
        bench = config.get("bench")
        if isinstance(bench, Mapping) and bench:
            return config, dict(bench), True
        # 旧 scripts/bench_serving.py 的配置没有 bench/scenario/seed 等 runner 字段
        runner_style = any(
            key in config
            for key in (
                "scenario",
                "seed",
                "exact_input",
                "shared_prefix",
                "shared_prefix_len",
            )
        )
        return config, config, runner_style

    @staticmethod
    def _shared_prefix(params: Mapping[str, Any], config: Mapping[str, Any]) -> int:
        for source in (params, config):
            for key in ("shared_prefix_len", "shared_prefix"):
                value = _as_int(source.get(key))
                if value is not None:
                    return value
        return 0

    @staticmethod
    def _param_int(params: Mapping[str, Any], config: Mapping[str, Any], key: str) -> int | None:
        value = _as_int(params.get(key))
        if value is not None:
            return value
        return _as_int(config.get(key))

    @staticmethod
    def _model_info(artifact: Mapping[str, Any]) -> tuple[str, str]:
        meta = artifact.get("meta")
        meta_map = meta if isinstance(meta, Mapping) else {}
        config = PromptResolver._config(artifact)
        server = config.get("server")
        offline = config.get("offline")
        nested = (
            server
            if isinstance(server, Mapping)
            else offline if isinstance(offline, Mapping) else {}
        )
        model = str(
            meta_map.get("model") or config.get("model") or nested.get("model") or ""
        ).strip()
        model_source = (
            str(nested.get("model_source") or config.get("model_source") or "modelscope").strip()
            or "modelscope"
        )
        return model, model_source

    @staticmethod
    def _cache_key(artifact: Mapping[str, Any]) -> tuple[str, str]:
        meta = artifact.get("meta")
        meta_map = meta if isinstance(meta, Mapping) else {}
        run_id = str(meta_map.get("run_id") or "")
        config = PromptResolver._config(artifact)
        payload = {
            "source": artifact.get("source"),
            "mode": PromptResolver._mode(artifact),
            "config": config,
            "model": meta_map.get("model"),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return run_id, hashlib.sha1(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _find_request(artifact: Mapping[str, Any], index: int) -> dict[str, Any] | None:
        requests = artifact.get("requests")
        if not isinstance(requests, list):
            return None
        for item in requests:
            if isinstance(item, Mapping) and _as_int(item.get("index")) == index:
                return dict(item)
        return None

    def _get_tokenizer(self, model: str, model_source: str) -> tuple[Any | None, str | None]:
        key = (model, model_source)
        if key in self._tokenizers:
            return self._tokenizers[key], None
        if key in self._tokenizer_errors:
            return None, self._tokenizer_errors[key]
        if not model:
            message = "run 缺少模型信息，无法加载 tokenizer 还原 exact_input prompt"
            _cache_put(self._tokenizer_errors, key, message)
            return None, message
        try:
            tokenizer = self._tokenizer_loader(model, model_source)
        except (Exception, SystemExit) as exc:  # load_tokenizer 在缺依赖时会抛 SystemExit
            message = (
                f"无法加载 tokenizer（{model} / {model_source}）还原 exact_input prompt："
                f"{type(exc).__name__}: {exc}"
            )
            _cache_put(self._tokenizer_errors, key, message)
            return None, message
        _cache_put(self._tokenizers, key, tokenizer)
        return tokenizer, None

    # ------------------------------------------------------------------ 解析入口
    def resolve(
        self,
        artifact: Mapping[str, Any],
        index: int,
        *,
        allow_exact: bool = True,
    ) -> dict[str, Any]:
        request = self._find_request(artifact, index)
        if request is not None:
            direct = request.get("prompt")
            if isinstance(direct, str):
                return self._text_result(index, direct, source="artifact")

        cases = artifact.get("cases")
        if isinstance(cases, list) and 0 <= index < len(cases):
            case = cases[index]
            if isinstance(case, Mapping):
                case_prompt = case.get("prompt")
                if isinstance(case_prompt, str):
                    return self._text_result(index, case_prompt, source="artifact")
                case_ids = case.get("input_ids")
                if isinstance(case_ids, list) and case_ids:
                    try:
                        token_ids = [int(item) for item in case_ids]
                    except (TypeError, ValueError):
                        token_ids = []
                    if token_ids:
                        return self._token_result(index, token_ids, source="artifact")

        mode = self._mode(artifact)
        if mode == "serving":
            return self._resolve_serving(artifact, index, allow_exact=allow_exact)
        if mode == "offline":
            return self._resolve_offline(artifact, index)
        if mode == "bench-hf":
            return self._resolve_bench_hf(artifact, index)
        return self._unavailable(
            index, f"当前 run 类型（mode={mode}）未保存 prompt，也无法按配置还原"
        )

    def enrich_artifact(self, artifact: Mapping[str, Any]) -> dict[str, Any]:
        """给详情里每个 request 附加轻量 prompt 预览元数据（exact_input 延迟到悬停/点击）。"""
        data = dict(artifact)
        requests = artifact.get("requests")
        if not isinstance(requests, list):
            data["requests"] = []
            return data
        enriched: list[dict[str, Any]] = []
        for item in requests:
            if not isinstance(item, Mapping):
                continue
            row = dict(item)
            index = _as_int(row.get("index"))
            if index is None:
                enriched.append(row)
                continue
            result = self.resolve(artifact, index, allow_exact=False)
            row["prompt_source"] = result["source"]
            row["prompt_kind"] = result["kind"]
            row["prompt_preview"] = result["prompt_preview"]
            row["prompt_chars"] = result["prompt_chars"]
            row["prompt_token_count"] = result["token_count"]
            row["prompt_reason"] = result["reason"]
            enriched.append(row)
        data["requests"] = enriched
        return data

    # ------------------------------------------------------------------ serving
    def _resolve_serving(
        self,
        artifact: Mapping[str, Any],
        index: int,
        *,
        allow_exact: bool,
    ) -> dict[str, Any]:
        config, params, runner_style = self._serving_params(artifact)
        input_len = self._param_int(params, config, "input_len")
        if input_len is None or input_len < 1:
            return self._unavailable(index, "run 配置缺少有效的 input_len，无法还原 prompt")
        requests_count = len(artifact.get("requests") or [])
        num_requests = self._param_int(params, config, "num_requests") or requests_count
        if num_requests < 1:
            return self._unavailable(index, "run 配置缺少有效的 num_requests，无法还原 prompt")
        if index < 0 or index >= num_requests:
            return self._unavailable(
                index, f"请求下标 {index} 超出配置的 num_requests={num_requests}"
            )

        if not runner_style:
            # 旧 bench_serving.py：未传 prompts 时每条请求都用 make_prompt(input_len)
            return self._text_result(index, datasets.make_prompt(input_len), source="derived")

        shared_prefix = self._shared_prefix(params, config)
        seed = self._param_int(params, config, "seed") or 0
        exact_input = bool(params.get("exact_input", config.get("exact_input", False)))
        cache_key = self._cache_key(artifact)

        if exact_input:
            if shared_prefix > 0:
                return self._unavailable(
                    index, "exact_input 不支持 shared_prefix > 0，无法按配置还原 prompt"
                )
            if not allow_exact:
                return self._lazy(index)
            model, model_source = self._model_info(artifact)
            tokenizer, error = self._get_tokenizer(model, model_source)
            if error is not None or tokenizer is None:
                return self._unavailable(index, error or "tokenizer 不可用")
            exact_key = (cache_key, index)
            if exact_key in self._exact_cache:
                return self._text_result(index, self._exact_cache[exact_key], source="derived")
            try:
                prompt = datasets.make_exact_chat_prompt(tokenizer, input_len, seed=seed + index)
            except Exception as exc:  # noqa: BLE001 - 还原失败要在控制台展示原因
                return self._unavailable(
                    index, f"按 tokenizer 还原 exact_input prompt 失败：{type(exc).__name__}: {exc}"
                )
            _cache_put(self._exact_cache, exact_key, prompt, limit=256)
            return self._text_result(index, prompt, source="derived")

        cache_slot = (cache_key[0], cache_key[1])
        prompts = self._text_cache.get(cache_slot)
        if prompts is None:
            try:
                prompts = datasets.make_text_prompts(
                    input_len,
                    num_requests,
                    shared_prefix=shared_prefix,
                    seed=seed,
                )
            except ValueError as exc:
                return self._unavailable(index, f"按配置还原 prompt 失败：{exc}")
            _cache_put(self._text_cache, cache_slot, prompts)
        return self._text_result(index, prompts[index], source="derived")

    # ------------------------------------------------------------------ offline
    @staticmethod
    def _vocab_size(artifact: Mapping[str, Any]) -> int:
        config = PromptResolver._config(artifact)
        candidates: list[Any] = [config.get("vocab_size")]
        engine = artifact.get("engine")
        if isinstance(engine, Mapping):
            model = engine.get("model")
            if isinstance(model, Mapping):
                candidates.append(model.get("vocab_size"))
        for value in candidates:
            size = _as_int(value)
            if size is not None and size >= 2:
                return size
        model, _ = PromptResolver._model_info(artifact)
        return _MODEL_VOCAB_SIZES.get(model, _DEFAULT_VOCAB_SIZE)

    def _resolve_offline(self, artifact: Mapping[str, Any], index: int) -> dict[str, Any]:
        config, params, _ = self._serving_params(artifact)
        input_len = self._param_int(params, config, "input_len")
        if input_len is None or input_len < 1:
            return self._unavailable(index, "run 配置缺少有效的 input_len，无法还原 prompt")
        requests_count = len(artifact.get("requests") or [])
        num_requests = self._param_int(params, config, "num_requests") or requests_count
        if num_requests < 1:
            return self._unavailable(index, "run 配置缺少有效的 num_requests，无法还原 prompt")
        if index < 0 or index >= num_requests:
            return self._unavailable(
                index, f"请求下标 {index} 超出配置的 num_requests={num_requests}"
            )
        shared_prefix = self._shared_prefix(params, config)
        seed = self._param_int(params, config, "seed") or 0
        vocab_size = self._vocab_size(artifact)
        cache_key = self._cache_key(artifact)
        prompts = self._token_cache.get(cache_key)
        if prompts is None:
            try:
                prompts = datasets.make_token_prompts(
                    input_len,
                    num_requests,
                    vocab_size,
                    shared_prefix=shared_prefix,
                    seed=seed,
                )
            except ValueError as exc:
                return self._unavailable(index, f"按配置还原 token prompt 失败：{exc}")
            _cache_put(self._token_cache, cache_key, prompts)
        return self._token_result(index, prompts[index], source="derived")

    # ------------------------------------------------------------------ legacy HF benchmark
    def _resolve_bench_hf(self, artifact: Mapping[str, Any], index: int) -> dict[str, Any]:
        config = self._config(artifact)
        load = config.get("load")
        raw_config = config.get("config")
        if not isinstance(load, Mapping):
            return self._unavailable(index, "旧 HF 基准产物缺少负载配置，无法还原 prompt")
        input_lens = [int(item) for item in (load.get("input_lens") or []) if _as_int(item)]
        if not input_lens:
            return self._unavailable(index, "旧 HF 基准产物缺少 input_lens，无法还原 prompt")
        if index < 0 or index >= len(input_lens):
            return self._unavailable(index, f"请求下标 {index} 超出负载的请求数量")
        cache_key = self._cache_key(artifact)
        token_prompts = self._token_cache.get(cache_key)
        if token_prompts is None:
            seed = 0
            if isinstance(raw_config, Mapping):
                seed = _as_int(raw_config.get("seed")) or 0
            output_lens = [int(item) for item in (load.get("output_lens") or []) if _as_int(item)]
            if len(output_lens) < len(input_lens):
                output_lens = output_lens + [0] * (len(input_lens) - len(output_lens))
            shared_prefix = _as_int(load.get("shared_prefix")) or 0
            try:
                from tools.workloads import Load, make_input_ids

                load_obj = Load(
                    name=str(load.get("name") or "load"),
                    input_lens=tuple(input_lens),
                    output_lens=tuple(output_lens[: len(input_lens)]),
                    shared_prefix=shared_prefix,
                )
                token_prompts = make_input_ids(load_obj, seed=seed)
            except Exception as exc:  # noqa: BLE001 - 旧产物字段可能不完整
                return self._unavailable(
                    index, f"按旧 HF 负载配置还原 token prompt 失败：{type(exc).__name__}: {exc}"
                )
            _cache_put(self._token_cache, cache_key, token_prompts)
        return self._token_result(index, token_prompts[index], source="derived")
