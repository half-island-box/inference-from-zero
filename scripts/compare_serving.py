"""阶段 6：服务端与离线 LLM.generate 输出一致性对比。"""

import argparse
import datetime
import sys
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

    from minisgl.llm import LLM

    from tools.benchkit import correctness

    prompts = PROMPTS[: args.limit]
    llm = LLM(
        model_path=args.offline_model,
        device=args.device,
        dtype=_torch_dtype(args.dtype),
        model_source=args.model_source,
        num_pages=args.num_pages,
    )
    cfg = correctness.CorrectnessConfig(
        mode="serving-offline",
        limit=args.limit,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        timeout_s=args.timeout,
    )
    offline_outputs = correctness.generate_offline_outputs(llm, prompts, args.max_tokens)
    for item in offline_outputs:
        item.pop("_prefill_logits", None)
    result, server_outputs = correctness.check_serving_vs_offline(
        args.base_url, offline_outputs, cfg, prompts=prompts
    )
    offline_map = {str(item["id"]): item for item in offline_outputs}
    server_map = {str(item["id"]): item for item in server_outputs}
    for mismatch in result.get("mismatches") or []:
        output_id = str(mismatch["id"])
        offline_text = (offline_map.get(output_id) or {}).get("text")
        server_text = (server_map.get(output_id) or {}).get("text")
        print(
            f"[mismatch] prompt#{output_id}\n  offline: {offline_text!r}\n  server : {server_text!r}"
        )
    matched = int(result.get("matched", 0))
    total = int(result.get("total", 0))
    print(f"{matched}/{total} prompts match")
    if args.append_log:
        mismatch_ids = [str(item["id"]) for item in result.get("mismatches") or []]
        insert_log_entry(args.log_path, args.log_stage, _entry(args, matched, total, mismatch_ids))
        print(f"appended to {args.log_path}")
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
