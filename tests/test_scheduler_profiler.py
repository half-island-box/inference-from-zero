"""Gap 4：scheduler profiler 控制、消息序列化、tokenizer 转发与前端 profile 接口。"""

from __future__ import annotations

import asyncio
import os
import threading
import uuid
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.llm import LLM  # noqa: E402
from minisgl.message import (  # noqa: E402
    BaseBackendMsg,
    BaseTokenizerMsg,
    ProfileBackendMsg,
    ProfileMsg,
)
from minisgl.models import ModelConfig, convert_hf_state_dict, create_model  # noqa: E402
from minisgl.server import api_server  # noqa: E402
from minisgl.server.api_server import FrontendManager, ProfileRequest  # noqa: E402
from minisgl.server.args import ServerArgs  # noqa: E402


def _tiny_llm() -> LLM:
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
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
    return LLM(
        model=model,
        model_config=model_config,
        device="cpu",
        dtype=torch.float32,
        page_size=4,
        max_running_req=4,
        num_pages=256,
        max_seq_len=128,
        max_extend_tokens=32,
        cache_type="naive",
    )


def test_profile_message_roundtrip() -> None:
    msg = ProfileMsg(action="start", trace_dir="/tmp/traces")
    encoded = BaseTokenizerMsg.encoder(msg)
    decoded = BaseTokenizerMsg.decoder(encoded)
    assert isinstance(decoded, ProfileMsg)
    assert decoded.action == "start" and decoded.trace_dir == "/tmp/traces"

    backend = ProfileBackendMsg(action="stop")
    encoded_backend = BaseBackendMsg.encoder(backend)
    decoded_backend = BaseBackendMsg.decoder(encoded_backend)
    assert isinstance(decoded_backend, ProfileBackendMsg)
    assert decoded_backend.action == "stop" and decoded_backend.trace_dir is None


def test_scheduler_profile_start_stop_and_stats(tmp_path: Path) -> None:
    llm = _tiny_llm()
    scheduler = llm.scheduler
    try:
        start_dir = scheduler.start_profile(str(tmp_path / "profiles"))
        assert start_dir == str(tmp_path / "profiles")
        with pytest.raises(RuntimeError, match="already active"):
            scheduler.start_profile(str(tmp_path / "again"))
        scheduler.add_request([1, 2, 3], SamplingParams(max_tokens=2, ignore_eos=True))
        scheduler.step()
        snapshot = scheduler.stats_snapshot()
        assert snapshot["profile_active"] is True
        trace_path = scheduler.stop_profile()
        assert trace_path is not None
        path = Path(trace_path)
        assert path.exists() and path.parent == tmp_path / "profiles"
        snapshot_after = scheduler.stats_snapshot()
        assert snapshot_after["profile_active"] is False
        assert snapshot_after["profile_trace_path"] == trace_path
        # 未启动时 stop 是空操作
        assert scheduler.stop_profile() == trace_path
    finally:
        if not scheduler.is_idle:
            scheduler.run_until_complete()


def test_scheduler_handles_profile_backend_message(tmp_path: Path) -> None:
    llm = _tiny_llm()
    scheduler = llm.scheduler
    try:
        scheduler.handle_message(
            ProfileBackendMsg(action="start", trace_dir=str(tmp_path / "msg-prof"))
        )
        assert scheduler._profiler_active is True
        scheduler.add_request([1, 2], SamplingParams(max_tokens=1, ignore_eos=True))
        scheduler.step()
        scheduler.handle_message(ProfileBackendMsg(action="stop"))
        assert scheduler._profiler_active is False
        assert scheduler._last_profile_trace is not None
        assert Path(scheduler._last_profile_trace).exists()
        # 未知 action 只记录日志，不影响调度器
        scheduler.handle_message(ProfileBackendMsg(action="bad"))
        assert scheduler._profiler_active is False
    finally:
        if not scheduler.is_idle:
            scheduler.run_until_complete()


def test_profile_frontend_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[object] = []

    class FakeSender:
        async def put(self, message: object) -> None:
            sent.append(message)

    state = FrontendManager(ServerArgs(stats_interval=0))
    state.send_tokenizer = FakeSender()  # type: ignore[assignment]
    state.update_stats({"profile_trace_path": "/tmp/server-trace.json"})
    monkeypatch.setattr(api_server, "_GLOBAL_STATE", state)
    start_response = asyncio.run(api_server.start_profile(ProfileRequest(trace_dir="/tmp/p")))
    assert start_response == {"status": "requested", "action": "start", "trace_dir": "/tmp/p"}
    assert isinstance(sent[0], ProfileMsg)
    assert sent[0].action == "start" and sent[0].trace_dir == "/tmp/p"
    stop_response = asyncio.run(api_server.stop_profile())
    assert stop_response == {
        "status": "requested",
        "action": "stop",
        "trace_path": "/tmp/server-trace.json",
    }
    assert isinstance(sent[1], ProfileMsg) and sent[1].action == "stop"


def test_tokenizer_worker_forwards_profile_msg(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("zmq")
    from minisgl.tokenizer import server as tokenizer_server
    from minisgl.utils import ZmqPullQueue, ZmqPushQueue

    class FakeTokenizer:
        eos_token_id = 0

        def encode(self, text, add_special_tokens=True, return_tensors=None):  # type: ignore[no-untyped-def]
            return torch.tensor([[1, 2, 3]], dtype=torch.long)

        def batch_decode(self, id_lists):  # type: ignore[no-untyped-def]
            return ["" for _ in id_lists]

    monkeypatch.setattr(tokenizer_server, "load_tokenizer", lambda *_a, **_k: FakeTokenizer())
    token = uuid.uuid4().hex[:8]
    base = f"/tmp/minisgl-prof-{os.getpid()}-{token}"
    addr, backend_addr, frontend_addr = f"{base}-in", f"{base}-backend", f"{base}-frontend"
    worker = threading.Thread(
        target=tokenizer_server.tokenize_worker,
        kwargs={
            "tokenizer_path": "fake",
            "addr": f"ipc://{addr}",
            "create": True,
            "backend_addr": f"ipc://{backend_addr}",
            "frontend_addr": f"ipc://{frontend_addr}",
            "local_bs": 1,
        },
        daemon=True,
    )
    to_worker = ZmqPushQueue(f"ipc://{addr}", create=False, encoder=BaseTokenizerMsg.encoder)
    from_backend = ZmqPullQueue(
        f"ipc://{backend_addr}", create=True, decoder=BaseBackendMsg.decoder
    )
    from_frontend = ZmqPullQueue(f"ipc://{frontend_addr}", create=True, decoder=lambda data: data)
    worker.start()
    try:
        to_worker.put(ProfileMsg(action="start", trace_dir="/tmp/traces"))
        assert from_backend.socket.poll(5000), "tokenizer worker did not forward profile msg"
        forwarded = from_backend.get()
        assert isinstance(forwarded, ProfileBackendMsg)
        assert forwarded.action == "start" and forwarded.trace_dir == "/tmp/traces"
        from minisgl.message import ExitMsg

        to_worker.put(ExitMsg())
        assert from_backend.socket.poll(5000)
        assert isinstance(from_backend.get(), ExitMsg)
        worker.join(timeout=5)
        assert not worker.is_alive()
    finally:
        to_worker.stop()
        from_backend.stop()
        from_frontend.stop()
        for path in (addr, backend_addr, frontend_addr):
            Path(path).unlink(missing_ok=True)
