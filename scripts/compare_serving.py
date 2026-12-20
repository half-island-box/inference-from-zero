#!/usr/bin/env python3
"""阶段 6：对比服务端与离线 ``LLM.generate`` 的输出（greedy，逐 prompt）。

服务端与离线使用同一份模型权重和 tokenizer；raw prompt 都按
``add_special_tokens=False`` 编码，因此文本输出应完全一致。

用法::

    python scripts/compare_serving.py --base-url http://127.0.0.1:1919 \
        --offline-model Qwen/Qwen3-0.6B --device cuda:1 \
        --max-tokens 16 --append-log --log-stage 6
"""

from __future__ import annotations

import argparse
import datetime
import http.client
import json
import sys
import urllib.parse
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.logbook import git_commit, gpu_env, insert_log_entry
from tools.workloads import PROMPTS

_DTYPES = {"auto": "auto", "bfloat16": "bfloat16", "float16": "float16", "float32": "float32"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:1919")
    parser.add_argument("--offline-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--model-source", choices=("modelscope", "huggingface"), default="modelscope"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bfloat16")
    parser.add_argument(
        "--num-pages",
        type=int,
        default=None,
        help="离线 LLM 的 KV 页数；单卡与服务端共存时建议显式设小，避免自动吃满显存",
    )
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--limit", type=int, default=len(PROMPTS))
    parser.add_argument("--concurrency", type=int, default=4, help="同时在途的服务端请求数")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--log-path", type=Path, default=Path("experiments/log.md"))
    parser.add_argument("--log-stage", type=int, default=6)
    parser.add_argument("--log-note", default="待填")
    return parser.parse_args(argv)


def _torch_dtype(name: str) -> Any:
    import torch

    return {
        "auto": torch.bfloat16,
        **{k: getattr(torch, k) for k in ("bfloat16", "float16", "float32")},
    }[name]


def _server_generate(
    conn_info: tuple[str, str, int], prompt: str, max_tokens: int, timeout: float
) -> str:
    scheme, host, port = conn_info
    conn = (
        http.client.HTTPSConnection(host, port, timeout=timeout)
        if scheme == "https"
        else http.client.HTTPConnection(host, port, timeout=timeout)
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
        return json.loads(payload)["choices"][0]["message"]["content"]
    finally:
        conn.close()


def _version(package: str) -> str:
    try:
        import importlib.metadata as metadata

        return metadata.version(package)
    except Exception:
        return "unknown"


def _entry(args: argparse.Namespace, matched: int, total: int, mismatches: list[int]) -> str:
    meta = {
        "torch_version": _version("torch"),
        "transformers_version": _version("transformers"),
        "device": args.device,
    }
    lines = [
        f"### {datetime.date.today().isoformat()} — 服务端 / 离线一致性 （阶段 {args.log_stage}）",
        "",
        f"- commit: `{git_commit()}`",
        f"- 环境: {gpu_env(meta, args.device)}",
        f"- 配置: url={args.base_url} model={args.offline_model} max_tokens={args.max_tokens}",
        f"- 结果: {matched}/{total} 文本完全一致，mismatch={mismatches}",
        "",
        f"- 结论 / 下一步: {args.log_note}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    prompts = PROMPTS[: args.limit]
    llm = LLM(
        model_path=args.offline_model,
        device=args.device,
        dtype=_torch_dtype(args.dtype),
        model_source=args.model_source,
        num_pages=args.num_pages,
    )
    params = SamplingParams(max_tokens=args.max_tokens, ignore_eos=True)
    offline = llm.generate(prompts, params)

    parsed = urllib.parse.urlparse(args.base_url)
    conn_info = (parsed.scheme, parsed.hostname or "127.0.0.1", parsed.port or 80)

    from concurrent.futures import ThreadPoolExecutor

    def run(prompt: str) -> str:
        return _server_generate(conn_info, prompt, args.max_tokens, args.timeout)

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        server_texts = list(pool.map(run, prompts))

    mismatches: list[int] = []
    for index, (result, server_text) in enumerate(zip(offline, server_texts, strict=True)):
        if server_text != result["text"]:
            mismatches.append(index)
            print(
                f"[mismatch] prompt#{index}\n  offline: {result['text']!r}\n  server : {server_text!r}"
            )

    matched = len(prompts) - len(mismatches)
    print(f"{matched}/{len(prompts)} prompts match")
    if args.append_log:
        insert_log_entry(
            args.log_path, args.log_stage, _entry(args, matched, len(prompts), mismatches)
        )
        print(f"appended to {args.log_path}")
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
