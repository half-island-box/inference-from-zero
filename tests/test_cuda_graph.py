"""阶段 8 CUDA Graph：分桶、静态缓冲、pad/replay 与调度 / 参数 / bench 接线（CPU）。"""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from minisgl.core import Batch, Req, SamplingParams  # noqa: E402
from minisgl.engine import naive_generate  # noqa: E402
from minisgl.engine.graph import (  # noqa: E402
    GraphCaptureBuffer,
    GraphRunner,
    _determine_cuda_graph_bs,
    validate_cuda_graph_support,
)
from minisgl.kvcache.naive_cache import NaiveCacheHandle  # noqa: E402
from minisgl.llm import LLM  # noqa: E402
from minisgl.models import ModelConfig, convert_hf_state_dict, create_model  # noqa: E402
from minisgl.server.args import ServerArgs  # noqa: E402
from minisgl.server.args import parse_args as parse_server_args


def _tiny_pair():
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    hf_model = transformers.AutoModelForCausalLM.from_config(
        config, attn_implementation="sdpa"
    ).eval()
    model_config = ModelConfig.from_hf(hf_model.config)
    model = create_model(model_config, architecture="Qwen3ForCausalLM")
    model.load_state_dict(
        convert_hf_state_dict(
            hf_model.state_dict(), tie_word_embeddings=model_config.tie_word_embeddings
        )
    )
    return model, model_config


def _make_llm(model, config, **overrides) -> LLM:
    values: dict[str, Any] = {
        "device": "cpu",
        "dtype": torch.float32,
        "page_size": 4,
        "max_running_req": 8,
        "num_pages": 512,
        "max_seq_len": 256,
        "max_extend_tokens": 64,
    }
    values.update(overrides)
    return LLM(model=model, model_config=config, **values)


def _make_req(table_idx: int = 0, uid: int = 0) -> Req:
    return Req(
        input_ids=torch.tensor([1], dtype=torch.long),
        table_idx=table_idx,
        cached_len=0,
        output_len=1,
        uid=uid,
        sampling_params=SamplingParams(max_tokens=1),
        cache_handle=NaiveCacheHandle(),
    )


def test_determine_cuda_graph_bs() -> None:
    assert _determine_cuda_graph_bs(None, 0, 0) == []
    assert _determine_cuda_graph_bs(None, 1, 0) == [1]
    assert _determine_cuda_graph_bs(None, 3, 0) == [1, 2]
    assert _determine_cuda_graph_bs(None, 4, 0) == [1, 2, 4]
    assert _determine_cuda_graph_bs(None, 8, 0) == [1, 2, 4, 8]
    assert _determine_cuda_graph_bs(None, 12, 0) == [1, 2, 4, 8]
    assert _determine_cuda_graph_bs(None, 16, 0) == [1, 2, 4, 8, 16]

    # 未指定 max_bs 时按显存自适应：>80GB 取 256，否则 160
    small = _determine_cuda_graph_bs(None, None, 16 << 30)
    assert small == [1, 2, 4, *range(8, 161, 8)]
    large = _determine_cuda_graph_bs(None, None, 96 << 30)
    assert large == [1, 2, 4, *range(8, 257, 8)]

    # 显式列表排序去重且优先于 max_bs
    assert _determine_cuda_graph_bs([4, 1, 2, 2], 16, 0) == [1, 2, 4]
    with pytest.raises(ValueError, match="cuda_graph_bs"):
        _determine_cuda_graph_bs([], 0, 0)
    with pytest.raises(ValueError, match="cuda_graph_bs"):
        _determine_cuda_graph_bs([0, 1], 0, 0)
    with pytest.raises(ValueError, match="cuda_graph_max_bs"):
        _determine_cuda_graph_bs(None, -1, 0)


def test_validate_cuda_graph_support() -> None:
    supported = SimpleNamespace(supports_cuda_graph=True)
    unsupported = SimpleNamespace(supports_cuda_graph=False)
    assert validate_cuda_graph_support(torch.device("cuda"), supported, [1]) is None  # type: ignore[arg-type]
    # 关闭（空列表）时不做设备 / 后端限制
    assert validate_cuda_graph_support(torch.device("cpu"), unsupported, []) is None  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CUDA device"):
        validate_cuda_graph_support(torch.device("cpu"), supported, [1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="attention backend"):
        validate_cuda_graph_support(torch.device("cuda"), unsupported, [1])  # type: ignore[arg-type]


def test_capture_buffer_aliases_and_copy() -> None:
    buffer = GraphCaptureBuffer.init(4, 6, torch.device("cpu"))
    assert buffer.input_ids.dtype == torch.long
    assert buffer.out_loc.dtype == torch.long
    assert buffer.positions.dtype == torch.long
    assert buffer.logits.shape == (4, 6)
    assert buffer.logits.dtype == torch.float32

    req = _make_req()
    batch = Batch(reqs=[], phase="decode")
    batch.padded_reqs = [req, req, req]
    buffer.set_batch(batch)
    assert batch.input_ids.data_ptr() == buffer.input_ids.data_ptr()
    assert batch.out_loc.data_ptr() == buffer.out_loc.data_ptr()
    assert batch.positions.data_ptr() == buffer.positions.data_ptr()
    assert batch.input_ids.shape == (3,)

    batch.input_ids.copy_(torch.tensor([5, 6, 7]))
    batch.out_loc.copy_(torch.tensor([10, 11, 12]))
    batch.positions.copy_(torch.tensor([20, 21, 22]))

    src = Batch(reqs=[], phase="decode")
    src.padded_reqs = [req, req, req]
    src.input_ids = torch.tensor([3, 2, 1], dtype=torch.long)
    src.out_loc = torch.tensor([30, 31, 32], dtype=torch.long)
    src.positions = torch.tensor([0, 1, 2], dtype=torch.long)
    buffer.copy_from(src)
    assert buffer.input_ids.tolist() == [3, 2, 1, 0]
    assert buffer.out_loc.tolist() == [30, 31, 32, 0]
    assert buffer.positions.tolist() == [0, 1, 2, 0]


def test_pad_batch_buckets_and_fallback() -> None:
    dummy = _make_req(table_idx=7, uid=-1)
    runner = object.__new__(GraphRunner)
    runner.max_graph_bs = 8
    runner.graph_bs_list = [1, 2, 4, 8]
    runner.dummy_req = dummy

    req = _make_req()
    for real_size, expected in ((1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (8, 8)):
        batch = Batch(reqs=[req] * real_size, phase="decode")
        runner.pad_batch(batch)
        assert len(batch.padded_reqs) == expected
        assert batch.padded_reqs[:real_size] == batch.reqs
        assert all(item is dummy for item in batch.padded_reqs[real_size:])

    # prefill 不捕获；超过最大桶的 decode 不填充
    prefill = Batch(reqs=[req] * 3, phase="prefill")
    runner.pad_batch(prefill)
    assert prefill.padded_reqs == prefill.reqs
    oversized = Batch(reqs=[req] * 9, phase="decode")
    runner.pad_batch(oversized)
    assert oversized.padded_reqs == oversized.reqs


def test_replay_order_and_static_logits_slice() -> None:
    dummy = _make_req(table_idx=7, uid=-1)
    reqs = [_make_req(uid=index) for index in range(3)]
    buffer = GraphCaptureBuffer.init(4, 5, torch.device("cpu"))
    buffer.logits.copy_(torch.arange(20, dtype=torch.float32).reshape(4, 5))

    events: list[str] = []
    snapshots: list[list[int]] = []

    class _FakeGraph:
        def replay(self) -> None:
            events.append("replay")
            snapshots.append(buffer.input_ids.tolist())

    class _FakeBackend:
        def prepare_for_replay(self, batch: Batch) -> None:
            events.append("prepare")
            batch.attn_metadata = None

    runner = object.__new__(GraphRunner)
    runner.max_graph_bs = 4
    runner.graph_bs_list = [1, 2, 4]
    runner.dummy_req = dummy
    runner.buffer = buffer
    runner.graph_map = {4: _FakeGraph()}
    runner.attn_backend = _FakeBackend()

    batch = Batch(reqs=reqs, phase="decode")
    batch.padded_reqs = [*reqs, dummy]
    batch.input_ids = torch.tensor([7, 8, 9, 0], dtype=torch.long)
    batch.positions = torch.tensor([1, 2, 3, 0], dtype=torch.long)
    batch.out_loc = torch.tensor([10, 11, 12, 99], dtype=torch.long)

    out = runner.replay(batch)
    assert events == ["prepare", "replay"]
    assert snapshots == [[7, 8, 9, 0]]
    assert buffer.out_loc.tolist() == [10, 11, 12, 99]
    assert out.shape == (batch.size, 5)
    assert out.data_ptr() == buffer.logits.data_ptr()
    assert out.tolist() == buffer.logits[:3].tolist()

    with pytest.raises(AssertionError):
        runner.replay(Batch(reqs=reqs, phase="prefill"))


def test_engine_dummy_request_and_cuda_graph_disabled_by_default() -> None:
    model, config = _tiny_pair()
    llm = _make_llm(model, config)
    engine = llm.engine
    info = engine.cuda_graph_info()
    assert info == {
        "enabled": False,
        "captured_batch_sizes": [],
        "max_capture_batch_size": None,
    }
    assert llm.scheduler.stats_snapshot()["engine"]["cuda_graph"] == info

    dummy = engine.dummy_req
    assert dummy.table_idx == engine.max_running_req
    assert dummy.uid == -1
    assert dummy.input_ids.is_cpu
    assert dummy.device_len == 1 and dummy.extend_len == 1
    expected_slot = engine.num_pages * engine.page_size
    assert bool(torch.all(engine.page_table[dummy.table_idx] == expected_slot))

    with pytest.raises(ValueError, match="CUDA device"):
        _make_llm(model, config, cuda_graph_max_bs=4)
    with pytest.raises(ValueError, match="CUDA device"):
        _make_llm(model, config, cuda_graph_bs=[1, 2])
    with pytest.raises(ValueError, match="cuda_graph_max_bs"):
        _make_llm(model, config, cuda_graph_max_bs=-1)


def test_scheduler_pads_decode_batch_with_dummy_requests() -> None:
    """monkeypatch 模拟有 CUDA Graph 时的 pad_batch，验证调度与 metadata 兼容 dummy。"""
    model, config = _tiny_pair()
    llm = _make_llm(model, config, max_running_req=8)
    runner = llm.engine.graph_runner
    pad_log: list[tuple[str, int, int]] = []
    buckets = [1, 2, 4, 8]

    def fake_pad(batch: Batch) -> None:
        if batch.is_decode and batch.size <= 8:
            padded = next(size for size in buckets if size >= batch.size)
        else:
            padded = batch.size
        batch.padded_reqs = batch.reqs + [llm.engine.dummy_req] * (padded - batch.size)
        pad_log.append((batch.phase, batch.size, padded))

    runner.pad_batch = fake_pad  # type: ignore[method-assign]

    rng = random.Random(0)
    prompts = [[rng.randint(0, 63) for _ in range(rng.randint(1, 8))] for _ in range(5)]
    params = [SamplingParams(max_tokens=4) for _ in prompts]
    results = llm.generate(prompts, params)
    for prompt, param, result in zip(prompts, params, results):
        expected = naive_generate(model, prompt, param, eos_token_id=None)
        assert result["token_ids"] == expected.output_ids
        assert result["stop_reason"] == expected.stop_reason
    llm.scheduler.check_integrity()
    assert all(real == padded for phase, real, padded in pad_log if phase == "prefill")
    assert any(real < padded for phase, real, padded in pad_log if phase == "decode")


def test_server_args_cuda_graph_flags() -> None:
    args, _ = parse_server_args(["--model", "m"])
    assert args.cuda_graph_max_bs == 0
    assert args.cuda_graph_bs is None

    args, _ = parse_server_args(["--model", "m", "--cuda-graph-max-bs", "16"])
    assert args.cuda_graph_max_bs == 16
    args, _ = parse_server_args(["--model", "m", "--cuda-graph-bs", "4,1,2,2"])
    assert args.cuda_graph_bs == (1, 2, 4)
    args, _ = parse_server_args(
        ["--model", "m", "--cuda-graph-max-bs", "8", "--cuda-graph-bs", "1,4"]
    )
    assert args.cuda_graph_bs == (1, 4)

    for bad in (
        ["--model", "m", "--cuda-graph-max-bs", "-1"],
        ["--model", "m", "--cuda-graph-bs", ""],
        ["--model", "m", "--cuda-graph-bs", "1,0"],
        ["--model", "m", "--cuda-graph-bs", "a,b"],
    ):
        with pytest.raises(SystemExit):
            parse_server_args(bad)

    with pytest.raises(ValueError, match="cuda_graph_max_bs"):
        ServerArgs(cuda_graph_max_bs=-1)
    with pytest.raises(ValueError, match="cuda_graph_bs"):
        ServerArgs(cuda_graph_bs=(0,))


def test_bench_cuda_graph_wiring() -> None:
    from tools.benchkit import one_batch, runner
    from tools.benchkit.profiles import Profile
    from tools.benchkit.server_ctl import build_server_command

    cmd = build_server_command(
        {"model": "m", "cuda_graph_max_bs": 8, "cuda_graph_bs": [1, 2, 4]},
        python_executable="/usr/bin/python",
    )
    assert cmd[cmd.index("--cuda-graph-max-bs") + 1] == "8"
    assert cmd[cmd.index("--cuda-graph-bs") + 1] == "1,2,4"

    engine_cfg = {
        "model": "m",
        "cuda_graph": {
            "enabled": True,
            "captured_batch_sizes": [1, 2, 4],
            "max_capture_batch_size": 4,
        },
    }
    assert runner._server_cli_config(engine_cfg)["cuda_graph_bs"] == [1, 2, 4]
    offline_cfg = runner.build_offline_config(
        engine_cfg, {"num_requests": 2, "input_len": 8, "output_len": 4}
    )
    assert offline_cfg.cuda_graph_bs == [1, 2, 4]

    args = runner.parse_args(["--cuda-graph-max-bs", "16", "--cuda-graph-bs", "8,4"])
    profile = Profile.from_dict(
        {
            "name": "p",
            "mode": "offline",
            "engine": {"model": "m"},
            "workload": {"num_requests": 1, "input_len": 4, "output_len": 2},
        }
    )
    runner._apply_cli_overrides(profile, args, "offline")
    assert profile.engine["cuda_graph_max_bs"] == 16
    assert profile.engine["cuda_graph_bs"] == [4, 8]

    ob_args = one_batch.parse_args(["--cuda-graph-max-bs", "8", "--cuda-graph-bs", "4,2"])
    assert ob_args.cuda_graph_max_bs == 8
    assert ob_args.cuda_graph_bs == [2, 4]
    with pytest.raises(ValueError, match="cuda_graph_max_bs"):
        one_batch.OneBatchConfig(cuda_graph_max_bs=-1).validate()
    with pytest.raises(ValueError, match="cuda_graph_bs"):
        one_batch.OneBatchConfig(cuda_graph_bs=[]).validate()
