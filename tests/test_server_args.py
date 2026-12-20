"""阶段 6：服务端参数解析与 ZMQ 地址归属。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from minisgl.server.args import ServerArgs, parse_args  # noqa: E402


def test_defaults_and_addresses_are_unique() -> None:
    args, run_shell = parse_args(["--model", "Qwen/Qwen3-0.6B"])
    assert not run_shell
    assert args.model_source == "modelscope"
    assert args.zmq_backend_addr != args.zmq_detokenizer_addr
    assert args.zmq_backend_addr != args.zmq_frontend_addr
    assert args.zmq_stats_addr not in (
        args.zmq_backend_addr,
        args.zmq_detokenizer_addr,
        args.zmq_frontend_addr,
    )
    assert args.zmq_backend_addr.startswith("ipc:///tmp/minisgl_0")
    assert args.zmq_stats_addr.startswith("ipc:///tmp/minisgl_5")
    assert args.stats_interval == 0.2
    # 默认共享 tokenizer：frontend 与 scheduler 都写 detokenizer 地址
    assert args.share_tokenizer
    assert args.zmq_tokenizer_addr == args.zmq_detokenizer_addr
    assert args.tokenizer_create_addr
    assert not args.frontend_create_tokenizer_link
    assert not args.backend_create_detokenizer_link


def test_separate_tokenizers_change_ownership() -> None:
    args, _ = parse_args(["--model", "m", "--num-tokenizer", "2"])
    assert not args.share_tokenizer
    assert args.zmq_tokenizer_addr != args.zmq_detokenizer_addr
    assert not args.tokenizer_create_addr
    assert args.frontend_create_tokenizer_link
    assert args.backend_create_detokenizer_link


def test_stats_interval_flag() -> None:
    args, _ = parse_args(["--model", "m", "--stats-interval", "0"])
    assert args.stats_interval == 0.0


def test_dtype_mapping() -> None:
    args, _ = parse_args(["--model", "m", "--dtype", "float16"])
    assert args.torch_dtype() == torch.float16
    args, _ = parse_args(["--model", "m", "--dtype", "auto"])
    assert args.torch_dtype() == torch.bfloat16


def test_shell_flag() -> None:
    args, run_shell = parse_args(["--model", "m", "--shell"])
    assert run_shell
    assert isinstance(args, ServerArgs)


def test_model_is_required() -> None:
    with pytest.raises(SystemExit):
        parse_args([])
