"""阶段 6：Scheduler 的 result_sink / retain_states 与服务消息入口（CPU）。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from minisgl.core import SamplingParams  # noqa: E402
from minisgl.engine import naive_generate  # noqa: E402
from minisgl.llm import LLM  # noqa: E402
from minisgl.message import AbortBackendMsg, ExitMsg, UserMsg  # noqa: E402
from minisgl.models import ModelConfig, convert_hf_state_dict, create_model  # noqa: E402


def _tiny_model():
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


def _make_llm(model, config, replies: list) -> LLM:
    return LLM(
        model=model,
        model_config=config,
        device="cpu",
        dtype=torch.float32,
        page_size=4,
        max_running_req=8,
        num_pages=512,
        max_seq_len=256,
        max_extend_tokens=64,
        result_sink=replies.extend,
        retain_states=False,
    )


def test_result_sink_streams_tokens_and_prunes_state() -> None:
    model, config = _tiny_model()
    replies: list[tuple[int, int, bool, bool]] = []
    llm = _make_llm(model, config, replies)

    prompts = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    params = [SamplingParams(max_tokens=n) for n in (3, 1, 4)]
    uids = [llm.scheduler.add_request(p, sp) for p, sp in zip(prompts, params)]
    llm.scheduler.run_until_complete()

    grouped: dict[int, list[tuple[int, bool]]] = {uid: [] for uid in uids}
    for uid, token, finished, _skip in replies:
        grouped[uid].append((token, finished))

    for uid, prompt, sp in zip(uids, prompts, params):
        expected = naive_generate(model, prompt, sp, eos_token_id=None).output_ids
        tokens = [token for token, _ in grouped[uid]]
        finished = [flag for _, flag in grouped[uid]]
        assert tokens == expected
        assert finished == [False] * (len(expected) - 1) + [True]
        assert uid not in llm.scheduler.states


def test_handle_message_admits_user_and_exit_raises() -> None:
    model, config = _tiny_model()
    replies: list[tuple[int, int, bool, bool]] = []
    llm = _make_llm(model, config, replies)
    scheduler = llm.scheduler

    ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    scheduler.handle_message(
        UserMsg(uid=99, input_ids=ids, sampling_params=SamplingParams(max_tokens=2))
    )
    scheduler.run_until_complete()

    assert [uid for uid, _, _, _ in replies] == [99, 99]
    assert replies[-1][2] is True
    assert 99 not in scheduler.states

    with pytest.raises(KeyboardInterrupt):
        scheduler.handle_message(ExitMsg())


def test_abort_replies_finished_and_clears_state() -> None:
    model, config = _tiny_model()
    replies: list[tuple[int, int, bool, bool]] = []
    llm = _make_llm(model, config, replies)
    scheduler = llm.scheduler

    uid = scheduler.add_request([1, 2, 3, 4], SamplingParams(max_tokens=30))
    scheduler.step()
    scheduler.handle_message(AbortBackendMsg(uid=uid))

    assert replies[-1] == (uid, 0, True, True)
    assert uid not in scheduler.states
    assert scheduler.is_idle


def test_dropped_overlong_request_still_replies_finished() -> None:
    model, config = _tiny_model()
    replies: list[tuple[int, int, bool, bool]] = []
    llm = _make_llm(model, config, replies)
    scheduler = llm.scheduler

    too_long = torch.zeros(scheduler.engine.max_seq_len + 1, dtype=torch.int32)
    scheduler.handle_message(
        UserMsg(uid=7, input_ids=too_long, sampling_params=SamplingParams(max_tokens=1))
    )
    assert replies == [(7, 0, True, True)]
