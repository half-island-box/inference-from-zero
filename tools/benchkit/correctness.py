"""正确性门禁：golden 对比、serving-vs-offline 与输出捕获/A-B 对比。"""

from __future__ import annotations

import hashlib
import http.client
import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from tools.workloads import PROMPTS

CORRECTNESS_MODES = ("none", "golden", "serving-offline", "outputs")
_MODE_ALIASES = {
    "offline_golden": "golden",
    "offline-golden": "golden",
    "serving_offline": "serving-offline",
    "serving_vs_offline": "serving-offline",
    "outputs_only": "outputs",
}


def normalize_mode(mode: str | None) -> str:
    value = (mode or "none").strip().lower()
    value = _MODE_ALIASES.get(value, value)
    if value not in CORRECTNESS_MODES:
        raise ValueError(f"unknown correctness mode: {mode!r}; choose from {CORRECTNESS_MODES}")
    return value


@dataclass
class CorrectnessConfig:
    mode: str = "none"
    limit: int = 20
    max_tokens: int = 16
    concurrency: int = 4
    timeout_s: float = 300.0
    logits_tolerance: float = 0.01
    golden_path: str | None = None
    offline_model: str | None = None
    offline_device: str | None = None
    offline_dtype: str | None = None
    offline_num_pages: int | None = None
    force_bench: bool = False

    def __post_init__(self) -> None:
        self.mode = normalize_mode(self.mode)
        if self.limit < 1:
            raise ValueError("correctness.limit must be >= 1")
        if self.max_tokens < 1:
            raise ValueError("correctness.max_tokens must be >= 1")
        if self.concurrency < 1:
            raise ValueError("correctness.concurrency must be >= 1")

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> CorrectnessConfig:
        data = data or {}
        raw = {
            "mode": data.get("mode", "none"),
            "limit": data.get("limit", 20),
            "max_tokens": data.get("max_tokens", 16),
            "concurrency": data.get("concurrency", 4),
            "timeout_s": data.get("timeout_s", 300.0),
            "logits_tolerance": data.get("logits_tolerance", 0.01),
            "golden_path": data.get("golden_path"),
            "offline_model": data.get("offline_model"),
            "offline_device": data.get("offline_device"),
            "offline_dtype": data.get("offline_dtype"),
            "offline_num_pages": data.get("offline_num_pages"),
            "force_bench": bool(data.get("force_bench", False)),
        }
        clean: dict[str, Any] = {}
        defaults = cls()
        for key, value in raw.items():
            if key == "mode":
                clean[key] = normalize_mode(value)
            elif value is None:
                clean[key] = getattr(defaults, key)
            elif key in ("limit", "max_tokens", "concurrency"):
                clean[key] = int(value)
            elif key in ("timeout_s", "logits_tolerance"):
                clean[key] = float(value)
            elif key == "offline_num_pages":
                clean[key] = int(value)
            elif key == "force_bench":
                clean[key] = bool(value)
            else:
                clean[key] = str(value) if value is not None else None
        return cls(**clean)


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _select_prompts(limit: int, prompts: Sequence[str] | None = None) -> list[str]:
    source = list(prompts) if prompts is not None else list(PROMPTS)
    return source[:limit]


def _output_entry(
    index: int,
    prompt: str,
    *,
    token_ids: Sequence[int] | None = None,
    text: str | None = None,
) -> dict[str, Any]:
    return {
        "id": f"p{index:02d}",
        "prompt_index": index,
        "prompt_hash": _prompt_hash(prompt),
        "prompt": prompt,
        "token_ids": [int(token) for token in token_ids] if token_ids is not None else None,
        "text": text,
    }


def generate_offline_outputs(
    llm: Any,
    prompts: Sequence[str],
    max_tokens: int,
) -> list[dict[str, Any]]:
    from minisgl.core import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    results = llm.generate(list(prompts), params)
    if len(results) != len(prompts):
        raise RuntimeError("offline LLM returned mismatched number of results")
    outputs: list[dict[str, Any]] = []
    for index, (prompt, result) in enumerate(zip(prompts, results, strict=True)):
        token_ids = result.get("token_ids")
        text = result.get("text")
        if text is None and llm.tokenizer is not None and token_ids is not None:
            text = llm.tokenizer.decode(token_ids)
        entry = _output_entry(index, prompt, token_ids=token_ids, text=text)
        entry["_prefill_logits"] = result.get("prefill_logits")
        outputs.append(entry)
    return outputs


def _server_generate_once(
    conn_info: tuple[str, str, int], prompt: str, max_tokens: int, timeout_s: float
) -> str:
    scheme, host, port = conn_info
    conn = (
        http.client.HTTPSConnection(host, port, timeout=timeout_s)
        if scheme == "https"
        else http.client.HTTPConnection(host, port, timeout=timeout_s)
    )
    body = json.dumps(
        {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": False,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    try:
        conn.request(
            "POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        payload = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {payload[:200]!r}")
        return str(json.loads(payload)["choices"][0]["message"]["content"])
    finally:
        conn.close()


def generate_server_outputs(
    base_url: str,
    prompts: Sequence[str],
    cfg: CorrectnessConfig,
    *,
    request_fn: Callable[[str, int, float], str] | None = None,
) -> list[dict[str, Any]]:
    if request_fn is None:
        parsed = urllib.parse.urlparse(base_url)
        conn_info = (parsed.scheme, parsed.hostname or "127.0.0.1", parsed.port or 80)

        def request_fn(prompt: str, max_tokens: int, timeout_s: float) -> str:
            return _server_generate_once(conn_info, prompt, max_tokens, timeout_s)

    def run(prompt: str) -> str:
        return request_fn(prompt, cfg.max_tokens, cfg.timeout_s)

    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool:
        texts = list(pool.map(run, prompts))
    return [
        _output_entry(index, prompt, token_ids=None, text=text)
        for index, (prompt, text) in enumerate(zip(prompts, texts, strict=True))
    ]


def _first_text_diff(left: str, right: str) -> int:
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right))


def compare_outputs(
    baseline_outputs: Sequence[Mapping[str, Any]] | None,
    candidate_outputs: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    base_map = {
        str(item.get("id")): item
        for item in (baseline_outputs or [])
        if isinstance(item, Mapping) and item.get("id") is not None
    }
    cand_map = {
        str(item.get("id")): item
        for item in (candidate_outputs or [])
        if isinstance(item, Mapping) and item.get("id") is not None
    }
    if not base_map or not cand_map:
        return {
            "comparable": False,
            "matched": 0,
            "total": 0,
            "mismatches": [],
            "missing_in_baseline": [],
            "missing_in_candidate": [],
        }
    common = sorted(set(base_map) & set(cand_map))
    matched = 0
    mismatches: list[dict[str, Any]] = []
    token_exact = True
    for output_id in common:
        base = base_map[output_id]
        cand = cand_map[output_id]
        base_tokens = base.get("token_ids")
        cand_tokens = cand.get("token_ids")
        if base_tokens is not None and cand_tokens is not None:
            left = [int(token) for token in base_tokens]
            right = [int(token) for token in cand_tokens]
            same = left == right
            first_diff = next(
                (index for index, (a, b) in enumerate(zip(left, right, strict=False)) if a != b),
                min(len(left), len(right)),
            )
            base_len, cand_len = len(left), len(right)
        else:
            token_exact = False
            left_text = "" if base.get("text") is None else str(base.get("text"))
            right_text = "" if cand.get("text") is None else str(cand.get("text"))
            same = left_text == right_text
            first_diff = _first_text_diff(left_text, right_text)
            base_len, cand_len = len(left_text), len(right_text)
        if same:
            matched += 1
        else:
            mismatches.append(
                {
                    "id": output_id,
                    "first_diff": first_diff,
                    "baseline_len": base_len,
                    "candidate_len": cand_len,
                }
            )
    return {
        "comparable": True,
        "matched": matched,
        "total": len(common),
        "mismatches": mismatches,
        "missing_in_baseline": sorted(set(cand_map) - set(base_map)),
        "missing_in_candidate": sorted(set(base_map) - set(cand_map)),
        "token_exact": token_exact if token_exact else None,
    }


def outputs_match(correctness: Mapping[str, Any]) -> bool:
    return bool(
        correctness.get("comparable")
        and correctness.get("matched") == correctness.get("total")
        and not correctness.get("mismatches")
        and not correctness.get("missing_in_baseline")
        and not correctness.get("missing_in_candidate")
    )


def default_golden_path(model: str, root: str | Path = "out") -> Path:
    slug = model.rstrip("/").replace("/", "__")
    return Path(root) / "golden" / slug / "golden.json"


def _load_golden(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def check_offline_golden(
    llm: Any,
    cfg: CorrectnessConfig,
    *,
    model: str,
    prompts: Sequence[str] | None = None,
    golden_path: str | Path | None = None,
    root: str | Path = "out",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = Path(golden_path or cfg.golden_path or default_golden_path(model, root))
    payload = _load_golden(path)
    if payload is None:
        correctness = {
            "mode": "golden",
            "passed": False,
            "comparable": True,
            "total": 0,
            "matched": 0,
            "mismatches": [],
            "error": f"missing golden file: {path}",
            "golden_path": str(path),
            "config": _config_dict(cfg),
        }
        return correctness, []
    cases = [
        case for case in payload.get("cases") or [] if isinstance(case, Mapping) and case.get("id")
    ][: cfg.limit]
    if prompts is not None:
        prompt_list = list(prompts)[: len(cases) or cfg.limit]
    elif cases and all("prompt" in case for case in cases):
        prompt_list = [str(case["prompt"]) for case in cases]
    else:
        prompt_list = _select_prompts(cfg.limit)
    if len(prompt_list) < len(cases):
        cases = cases[: len(prompt_list)]
    outputs_src = generate_offline_outputs(llm, prompt_list, cfg.max_tokens)
    golden_map = {str(case["id"]): case for case in cases}
    matched = 0
    mismatches: list[dict[str, Any]] = []
    for index, output in enumerate(outputs_src):
        output_id = str(output["id"])
        expected = golden_map.get(output_id)
        if expected is None:
            continue
        expected_ids = [int(token) for token in expected.get("output_ids") or []]
        actual_ids = [int(token) for token in (output.get("token_ids") or [])]
        same = expected_ids == actual_ids
        output["expected_token_ids"] = expected_ids
        output["matched"] = same
        if same:
            matched += 1
        else:
            first_diff = next(
                (
                    idx
                    for idx, (a, b) in enumerate(zip(expected_ids, actual_ids, strict=False))
                    if a != b
                ),
                min(len(expected_ids), len(actual_ids)),
            )
            mismatches.append(
                {
                    "id": output_id,
                    "first_diff": first_diff,
                    "baseline_len": len(expected_ids),
                    "candidate_len": len(actual_ids),
                }
            )
    total = len(cases)
    logits_info: dict[str, Any] = {
        "checked": False,
        "max_abs_diff": None,
        "tolerance": cfg.logits_tolerance,
        "failures": [],
    }
    logits_failures: list[dict[str, Any]] = []
    if cfg.logits_tolerance > 0 and payload.get("logits_file"):
        logits_path = path.parent / str(payload["logits_file"])
        if logits_path.exists():
            try:
                import numpy as np

                with np.load(logits_path) as data:
                    expected_logits = {key: data[key] for key in data.files}
                max_diff = 0.0
                checked = 0
                for index, output in enumerate(outputs_src):
                    output_id = str(output["id"])
                    if output_id not in expected_logits:
                        continue
                    result = output.get("_prefill_logits")
                    if result is None:
                        continue
                    expected = expected_logits[output_id]
                    actual = result
                    if hasattr(actual, "detach"):
                        actual = actual.detach().float().cpu().numpy()
                    actual_array = np.asarray(actual, dtype=np.float64)
                    expected_array = np.asarray(expected, dtype=np.float64)
                    if actual_array.shape != expected_array.shape:
                        logits_failures.append({"id": output_id, "reason": "shape_mismatch"})
                        continue
                    diff = float(np.max(np.abs(actual_array - expected_array)))
                    max_diff = max(max_diff, diff)
                    checked += 1
                    if diff > cfg.logits_tolerance:
                        logits_failures.append({"id": output_id, "max_abs_diff": diff})
                logits_info = {
                    "checked": checked > 0,
                    "cases_checked": checked,
                    "max_abs_diff": max_diff if checked else None,
                    "tolerance": cfg.logits_tolerance,
                    "failures": logits_failures,
                }
            except Exception as exc:  # pragma: no cover - 损坏的 npz
                logits_info["error"] = str(exc)
    # 清理内部字段，避免写入 correctness_outputs.jsonl
    for output in outputs_src:
        output.pop("_prefill_logits", None)
    passed = matched == total and total > 0 and not logits_failures
    correctness = {
        "mode": "golden",
        "passed": passed,
        "comparable": True,
        "total": total,
        "matched": matched,
        "mismatches": mismatches,
        "token_exact": matched == total and total > 0,
        "logits": logits_info,
        "golden_path": str(path),
        "outputs_file": "correctness_outputs.jsonl",
        "config": _config_dict(cfg),
    }
    return correctness, outputs_src


def capture_offline_outputs(
    llm: Any,
    cfg: CorrectnessConfig,
    *,
    prompts: Sequence[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prompt_list = _select_prompts(cfg.limit, prompts)
    outputs = generate_offline_outputs(llm, prompt_list, cfg.max_tokens)
    for output in outputs:
        output.pop("_prefill_logits", None)
    correctness = _outputs_only_correctness(cfg, outputs)
    return correctness, outputs


def capture_serving_outputs(
    base_url: str,
    cfg: CorrectnessConfig,
    *,
    prompts: Sequence[str] | None = None,
    request_fn: Callable[[str, int, float], str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prompt_list = _select_prompts(cfg.limit, prompts)
    outputs = generate_server_outputs(base_url, prompt_list, cfg, request_fn=request_fn)
    correctness = _outputs_only_correctness(cfg, outputs)
    return correctness, outputs


def _outputs_only_correctness(
    cfg: CorrectnessConfig, outputs: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    total = len(outputs)
    return {
        "mode": "outputs",
        "passed": True,
        "comparable": True,
        "total": total,
        "matched": total,
        "mismatches": [],
        "outputs_file": "correctness_outputs.jsonl",
        "config": _config_dict(cfg),
    }


def check_serving_vs_offline(
    base_url: str,
    offline_outputs: Sequence[Mapping[str, Any]],
    cfg: CorrectnessConfig,
    *,
    prompts: Sequence[str] | None = None,
    request_fn: Callable[[str, int, float], str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if prompts is None:
        prompts = [str(item.get("prompt", "")) for item in offline_outputs]
    server_outputs = generate_server_outputs(base_url, list(prompts), cfg, request_fn=request_fn)
    for index, output in enumerate(server_outputs):
        if index < len(offline_outputs):
            output["id"] = offline_outputs[index].get("id", output["id"])
            output["prompt"] = offline_outputs[index].get("prompt", output["prompt"])
            output["prompt_hash"] = offline_outputs[index].get("prompt_hash", output["prompt_hash"])
    result = compare_outputs(offline_outputs, server_outputs)
    passed = outputs_match(result)
    correctness = {
        "mode": "serving-offline",
        "passed": passed,
        "comparable": bool(result.get("comparable")),
        "total": int(result.get("total", 0)),
        "matched": int(result.get("matched", 0)),
        "mismatches": list(result.get("mismatches") or []),
        "missing_in_baseline": list(result.get("missing_in_baseline") or []),
        "missing_in_candidate": list(result.get("missing_in_candidate") or []),
        "token_exact": result.get("token_exact"),
        "outputs_file": "correctness_outputs.jsonl",
        "config": _config_dict(cfg),
    }
    return correctness, server_outputs


def _config_dict(cfg: CorrectnessConfig) -> dict[str, Any]:
    return {
        "limit": cfg.limit,
        "max_tokens": cfg.max_tokens,
        "concurrency": cfg.concurrency,
        "timeout_s": cfg.timeout_s,
        "logits_tolerance": cfg.logits_tolerance,
        "prompt_source": "tools/workloads.py:PROMPTS",
    }


def compare_offline_outputs_from_llm(
    llm: Any, cfg: CorrectnessConfig, *, prompts: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    return generate_offline_outputs(llm, _select_prompts(cfg.limit, prompts), cfg.max_tokens)
