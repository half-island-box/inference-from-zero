"""阶段 9 重叠调度（CPU）：流水线语义、on/off 一致、中止/完成回收与开关接线。"""

from __future__ import annotations

import random
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.engine import naive_generate  # noqa: E402
from minisgl.env import ENV  # noqa: E402
from minisgl.llm import LLM  # noqa: E402
from minisgl.message import AbortBackendMsg  # noqa: E402
from minisgl.models import ModelConfig, convert_hf_state_dict, create_model  # noqa: E402
from minisgl.scheduler.cache import CacheManager  # noqa: E402
from minisgl.scheduler.scheduler import ForwardData, ForwardInput  # noqa: E402
from minisgl.server.args import ServerArgs  # noqa: E402
from minisgl.server.args import parse_args as parse_server_args  # noqa: E402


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


def _mixed_requests(count: int, seed: int) -> tuple[list[list[int]], list[SamplingParams]]:
    rng = random.Random(seed)
    prompts = [[rng.randrange(64) for _ in range(rng.randint(1, 40))] for _ in range(count)]
    params = [SamplingParams(max_tokens=rng.randint(1, 5)) for _ in prompts]
    return prompts, params


def test_overlap_switch_env_cli_and_scheduler_params(monkeypatch: pytest.MonkeyPatch) -> None:
    model, config = _tiny_pair()
    monkeypatch.setattr(ENV, "DISABLE_OVERLAP_SCHEDULING", False)
    llm = _make_llm(model, config)
    assert llm.scheduler.overlap_enabled is True
    assert llm.scheduler.stats_snapshot()["engine"]["scheduler"]["overlap_scheduling"] is True

    disabled = _make_llm(model, config, disable_overlap_scheduling=True)
    assert disabled.scheduler.overlap_enabled is False
    assert disabled.scheduler.stats_snapshot()["engine"]["scheduler"]["overlap_scheduling"] is False

    monkeypatch.setattr(ENV, "DISABLE_OVERLAP_SCHEDULING", True)
    from_env = _make_llm(model, config)
    assert from_env.scheduler.overlap_enabled is False
    explicit = _make_llm(model, config, disable_overlap_scheduling=False)
    assert explicit.scheduler.overlap_enabled is True

    args, _ = parse_server_args(["--model", "m"])
    assert args.disable_overlap_scheduling is False
    args, _ = parse_server_args(["--model", "m", "--disable-overlap-scheduling"])
    assert args.disable_overlap_scheduling is True
    assert ServerArgs(disable_overlap_scheduling=True).disable_overlap_scheduling is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"page_size": 4, "cache_type": "naive", "sched_policy": "prefill_first"},
        {
            "page_size": 4,
            "cache_type": "radix",
            "sched_policy": "interleave",
            "max_extend_tokens": 8,
        },
        {
            "page_size": 1,
            "cache_type": "radix",
            "sched_policy": "decode_first",
            "max_running_req": 4,
            "max_extend_tokens": 3,
        },
    ],
)
def test_overlap_matches_sync_and_naive_mixed_workload(overrides: dict[str, Any]) -> None:
    model, config = _tiny_pair()
    prompts, params = _mixed_requests(16, seed=7)
    expected = [
        naive_generate(model, prompt, param, eos_token_id=None).output_ids
        for prompt, param in zip(prompts, params)
    ]

    overlap = _make_llm(model, config, disable_overlap_scheduling=False, **overrides)
    overlap_results = overlap.generate(prompts, params)
    assert overlap.scheduler.overlap_enabled is True
    assert [result["token_ids"] for result in overlap_results] == expected
    overlap.scheduler.check_integrity()

    sync = _make_llm(model, config, disable_overlap_scheduling=True, **overrides)
    sync_results = sync.generate(prompts, params)
    assert sync.scheduler.overlap_enabled is False
    assert [result["token_ids"] for result in sync_results] == expected
    sync.scheduler.check_integrity()


def test_overlap_loop_freezes_forward_input_and_processes_one_batch_behind() -> None:
    model, config = _tiny_pair()
    llm = _make_llm(model, config, disable_overlap_scheduling=False)
    scheduler = llm.scheduler
    prompts = [[1, 2, 3, 4], [5, 6, 7]]
    params = [SamplingParams(max_tokens=3), SamplingParams(max_tokens=2)]
    uids = [scheduler.add_request(prompt, param) for prompt, param in zip(prompts, params)]

    first: ForwardData | None = scheduler.overlap_loop(None)
    assert first is not None
    first_input, first_output = first
    assert isinstance(first_input, ForwardInput)
    assert first_input.batch.is_prefill and first_input.batch.size == 2
    assert first_input.continues == [True, True]
    assert first_input.step_tokens == 7
    assert len(first_input.write_tuple[0]) == 2
    assert first_input.batch.input_ids.is_cpu
    assert first_output.next_tokens_cpu.shape == (2,)
    # 结果尚未处理，状态机已由 forward 推进
    assert all(scheduler.states[uid].output_ids == [] for uid in uids)
    assert scheduler._inflight_reqs == set(first_input.batch.reqs)
    assert not scheduler.is_idle

    second = scheduler.overlap_loop(first)
    assert second is not None
    second_input, _ = second
    assert second_input.batch.is_decode and second_input.batch.size == 2
    # 第二轮 launch 后，第一轮结果在本次调用中被处理
    assert all(len(scheduler.states[uid].output_ids) == 1 for uid in uids)
    # 冻结的 ForwardInput 仍保留第一轮 batch 元信息
    assert first_input.step_tokens == 7
    assert first_input.batch.is_prefill

    data: ForwardData | None = second
    while data is not None or not scheduler.is_idle:
        data = scheduler.overlap_loop(data)
    scheduler.check_integrity()
    for uid, prompt, param in zip(uids, prompts, params):
        expected = naive_generate(model, prompt, param, eos_token_id=None)
        assert scheduler.states[uid].output_ids == expected.output_ids
        assert scheduler.states[uid].stop_reason == expected.stop_reason


def test_overlap_state_snapshot_handles_two_token_output() -> None:
    model, config = _tiny_pair()
    prompt = [3, 1, 4, 1, 5]
    params = SamplingParams(max_tokens=2)
    expected = naive_generate(model, prompt, params, eos_token_id=None).output_ids
    llm = _make_llm(model, config, disable_overlap_scheduling=False)
    result = llm.generate([prompt], [params])[0]
    assert result["token_ids"] == expected
    assert result["stop_reason"] == "length"
    llm.scheduler.check_integrity()


def test_overlap_eos_on_decode_does_not_emit_speculative_token() -> None:
    model, config = _tiny_pair()
    rng = random.Random(1)
    found_prompt: list[int] | None = None
    found_output: list[int] = []
    for _ in range(2000):
        prompt = [rng.randrange(64) for _ in range(rng.randint(2, 30))]
        output = naive_generate(
            model, prompt, SamplingParams(max_tokens=10), eos_token_id=None
        ).output_ids
        if len(output) >= 2 and output[1] != output[0]:
            found_prompt, found_output = prompt, output
            break
    assert found_prompt is not None
    eos = found_output[1]
    expected = found_output[:1]

    for disable in (False, True):
        llm = _make_llm(
            model,
            config,
            eos_token_id=eos,
            disable_overlap_scheduling=disable,
        )
        result = llm.generate([found_prompt], [SamplingParams(max_tokens=10)])[0]
        assert result["token_ids"] == expected
        assert result["stop_reason"] == "eos"
        llm.scheduler.check_integrity()
        assert llm.scheduler.table_manager.available_size == llm.engine.max_running_req
        assert len(llm.scheduler.cache_manager.free_slots) == llm.engine.num_pages


def test_overlap_abort_inflight_prefill_and_chunked_releases_resources() -> None:
    model, config = _tiny_pair()

    # 非 chunk prefill 且 max_tokens=1：launch 后不在 decode manager，仍需延迟释放
    replies: list[tuple[int, int, bool, bool]] = []
    llm = _make_llm(
        model,
        config,
        result_sink=replies.extend,
        retain_states=False,
        disable_overlap_scheduling=False,
    )
    scheduler = llm.scheduler
    uid = scheduler.add_request([1, 2, 3], SamplingParams(max_tokens=1))
    data = scheduler.overlap_loop(None)
    assert data is not None
    scheduler.handle_message(AbortBackendMsg(uid=uid))
    assert replies[-1] == (uid, 0, True, True)
    assert uid in {req.uid for req in scheduler._deferred_reqs}
    assert not scheduler.is_idle
    data = scheduler.overlap_loop(data)
    assert data is None and scheduler.is_idle
    assert not scheduler._deferred_reqs
    scheduler.check_integrity()
    assert scheduler.table_manager.available_size == llm.engine.max_running_req
    assert len(scheduler.cache_manager.free_slots) == llm.engine.num_pages

    # chunked prefill 在途时 abort
    replies2: list[tuple[int, int, bool, bool]] = []
    llm2 = _make_llm(
        model,
        config,
        max_extend_tokens=4,
        result_sink=replies2.extend,
        retain_states=False,
        disable_overlap_scheduling=False,
    )
    scheduler2 = llm2.scheduler
    uid2 = scheduler2.add_request([1] * 20, SamplingParams(max_tokens=5))
    data2 = scheduler2.overlap_loop(None)
    assert data2 is not None
    scheduler2.handle_message(AbortBackendMsg(uid=uid2))
    assert replies2[-1] == (uid2, 0, True, True)
    assert uid2 in {req.uid for req in scheduler2._deferred_reqs}
    data2 = scheduler2.overlap_loop(data2)
    assert data2 is None and scheduler2.is_idle
    scheduler2.check_integrity()
    assert scheduler2.table_manager.available_size == llm2.engine.max_running_req
    assert len(scheduler2.cache_manager.free_slots) == llm2.engine.num_pages


def test_overlap_abort_inflight_decode_releases_resources() -> None:
    model, config = _tiny_pair()
    replies: list[tuple[int, int, bool, bool]] = []
    llm = _make_llm(
        model,
        config,
        result_sink=replies.extend,
        retain_states=False,
        disable_overlap_scheduling=False,
    )
    scheduler = llm.scheduler
    uid = scheduler.add_request([1, 2, 3, 4], SamplingParams(max_tokens=10))

    data = scheduler.overlap_loop(None)  # prefill in-flight
    assert data is not None
    data = scheduler.overlap_loop(data)  # decode launch for uid；prefill 结果处理
    assert data is not None and data[0].batch.is_decode
    scheduler.handle_message(AbortBackendMsg(uid=uid))
    assert replies[-1] == (uid, 0, True, True)
    assert uid in {req.uid for req in scheduler._deferred_reqs}

    data = scheduler.overlap_loop(data)
    assert data is None and scheduler.is_idle
    scheduler.run_until_complete()
    scheduler.check_integrity()
    assert uid not in scheduler.states
    assert scheduler.table_manager.available_size == llm.engine.max_running_req
    assert len(scheduler.cache_manager.free_slots) == llm.engine.num_pages


def test_overlap_result_sink_streaming_order_and_pruning() -> None:
    model, config = _tiny_pair()
    replies: list[tuple[int, int, bool, bool]] = []
    llm = _make_llm(
        model,
        config,
        result_sink=replies.extend,
        retain_states=False,
        disable_overlap_scheduling=False,
    )
    prompts = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    params = [SamplingParams(max_tokens=n) for n in (3, 1, 4)]
    uids = [llm.scheduler.add_request(prompt, param) for prompt, param in zip(prompts, params)]
    llm.scheduler.run_until_complete()

    grouped: dict[int, list[tuple[int, bool]]] = {uid: [] for uid in uids}
    for uid, token, finished, _skip in replies:
        grouped[uid].append((token, finished))
    for uid, prompt, param in zip(uids, prompts, params):
        expected = naive_generate(model, prompt, param, eos_token_id=None).output_ids
        assert [token for token, _ in grouped[uid]] == expected
        assert [finished for _, finished in grouped[uid]] == [False] * (len(expected) - 1) + [True]
        assert uid not in llm.scheduler.states
    llm.scheduler.check_integrity()


def test_normal_loop_polls_messages_and_runs_sync() -> None:
    model, config = _tiny_pair()
    llm = _make_llm(model, config, disable_overlap_scheduling=True)
    scheduler = llm.scheduler
    polled: list[bool] = []

    def receiver(blocking: bool) -> list:
        polled.append(blocking)
        return []

    scheduler.receive_messages = receiver
    assert scheduler.normal_loop() is False
    assert polled == [True]

    scheduler.add_request([1, 2, 3], SamplingParams(max_tokens=2))
    assert scheduler.normal_loop() is True
    assert polled[-1] is False
    assert scheduler.last_phase == "prefill"
    scheduler.run_until_complete()
    scheduler.check_integrity()
    assert scheduler.is_idle


def test_lazy_free_region_defers_page_return() -> None:
    page_table = torch.zeros((2, 8), dtype=torch.int32)
    manager = CacheManager(4, 1, page_table, type="naive")
    assert len(manager.free_slots) == 4
    with manager.lazy_free_region():
        manager._free(torch.tensor([4], dtype=torch.int32))
        assert len(manager.free_slots) == 4
    assert len(manager.free_slots) == 5
    assert 4 in manager.free_slots.tolist()


def test_serve_forever_drives_overlap_loop_and_exits() -> None:
    from minisgl.scheduler.io import serve_forever

    class OverlapFakeScheduler:
        overlap_enabled = True
        receive_messages = None
        is_idle = False

        def __init__(self) -> None:
            self.calls = 0

        def overlap_loop(self, data: Any) -> Any:
            self.calls += 1
            assert self.receive_messages is not None
            self.receive_messages(False)
            if self.calls == 1:
                return ("in-flight",)
            raise KeyboardInterrupt

        def stats_snapshot(self) -> dict:
            return {"available": True, "num_running_reqs": 1}

        def check_integrity(self) -> None:
            return

    class FakeIO:
        def __init__(self) -> None:
            self.exit_sent = 0

        def receive(self, blocking: bool, timeout_ms: int | None = None) -> list:
            return []

        def send_exit(self) -> None:
            self.exit_sent += 1

    class FakePublisher:
        def __init__(self) -> None:
            self.messages: list[dict] = []

        def put(self, msg: dict) -> None:
            self.messages.append(msg)

    scheduler = OverlapFakeScheduler()
    io = FakeIO()
    publisher = FakePublisher()
    with pytest.raises(KeyboardInterrupt):
        serve_forever(
            scheduler,  # type: ignore[arg-type]
            io,  # type: ignore[arg-type]
            stats_publisher=publisher,
            stats_interval_s=0.01,
        )
    assert scheduler.calls == 2
    assert io.exit_sent == 1
    assert scheduler.receive_messages is None
    assert publisher.messages and publisher.messages[0]["num_running_reqs"] == 1


def test_bench_overlap_spec_and_cli_wiring() -> None:
    from tools.benchkit import offline, runner
    from tools.benchkit.server_ctl import build_server_command
    from tools.benchkit.spec import EngineSpec, build_engine_spec_dict

    spec = build_engine_spec_dict({"model": "m", "disable_overlap_scheduling": True})
    assert spec["scheduler"]["overlap_scheduling"] is False
    default = build_engine_spec_dict({"model": "m"})
    assert default["scheduler"]["overlap_scheduling"] is None
    runtime = {
        "engine": {
            "scheduler": {
                "mode": "continuous_batching",
                "policy": "prefill_first",
                "overlap_scheduling": True,
            }
        }
    }
    merged = build_engine_spec_dict({"model": "m"}, runtime=runtime)
    assert merged["scheduler"]["overlap_scheduling"] is True
    with pytest.raises(ValueError, match="overlap_scheduling"):
        EngineSpec.from_dict({"scheduler": {"overlap_scheduling": "yes"}}).validate()

    cmd = build_server_command(
        {"model": "m", "disable_overlap_scheduling": True},
        python_executable="/usr/bin/python",
    )
    assert "--disable-overlap-scheduling" in cmd
    cfg = runner.build_offline_config(
        {"model": "m", "disable_overlap_scheduling": True},
        {"num_requests": 1, "input_len": 4, "output_len": 2},
    )
    assert isinstance(cfg, offline.OfflineConfig)
    assert cfg.disable_overlap_scheduling is True

    args = runner.parse_args(["--disable-overlap-scheduling"])
    profile_json = {
        "name": "p",
        "mode": "offline",
        "engine": {"model": "m"},
        "workload": {"num_requests": 1, "input_len": 4, "output_len": 2},
    }
    from tools.benchkit.profiles import Profile

    profile = Profile.from_dict(profile_json)
    runner._apply_cli_overrides(profile, args, "offline")
    assert profile.engine["disable_overlap_scheduling"] is True

    from scripts import generate_continuous

    gen_args = generate_continuous.parse_args(["--disable-overlap-scheduling"])
    assert gen_args.disable_overlap_scheduling is True


def test_overlap_store_console_filter_and_component_diff(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from fastapi.testclient import TestClient

    from console.server import create_app
    from tools.benchkit.schema import MetricSummary, RunMeta, RunRecord
    from tools.benchkit.store import RunStore

    def record(run_id: str, overlap: bool, *, created_at: str) -> RunRecord:
        return RunRecord(
            meta=RunMeta(
                run_id=run_id,
                created_at=created_at,
                label="overlap",
                mode="offline",
                model="tiny",
                git_commit="abc1234",
            ),
            config={},
            summary=MetricSummary(ok=1, failed=0, total=1, wall_time_s=1.0),
            engine={
                "model": {"id": "tiny", "dtype": "bfloat16"},
                "attention": {"backend": "torch"},
                "kv_cache": {"management": "paged"},
                "scheduler": {
                    "mode": "continuous_batching",
                    "policy": "prefill_first",
                    "overlap_scheduling": overlap,
                },
                "parallelism": {"type": "single"},
                "cuda_graph": {"enabled": False},
            },
        )

    store = RunStore(tmp_path / "bench")
    store.save(record("run-on", True, created_at="2026-12-24T10:00:00Z"))
    store.save(record("run-off", False, created_at="2026-12-24T11:00:00Z"))
    assert [row["run_id"] for row in store.list_runs(overlap_scheduling=True)] == ["run-on"]
    assert [row["run_id"] for row in store.list_runs(overlap_scheduling=False)] == ["run-off"]
    assert store.list_runs(overlap_scheduling=True)[0]["overlap_scheduling"] == 1

    client = TestClient(create_app(tmp_path))
    assert [
        row["run_id"]
        for row in client.get("/api/runs", params={"overlap_scheduling": "true"}).json()
    ] == ["run-on"]
    assert [
        row["run_id"]
        for row in client.get("/api/runs", params={"overlap_scheduling": "false"}).json()
    ] == ["run-off"]
    diff = client.get("/api/compare", params={"baseline": "run-off", "candidate": "run-on"}).json()
    groups = {group["group"]: group for group in diff["component_diff"]}
    scheduler_items = {item["key"]: item for item in groups["scheduler"]["items"]}
    assert scheduler_items["overlap_scheduling"]["baseline"] is False
    assert scheduler_items["overlap_scheduling"]["candidate"] is True
    assert scheduler_items["overlap_scheduling"]["same"] is False
