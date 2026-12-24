"""P3：profile 加载、校验与负载矩阵展开（CPU）。"""

from __future__ import annotations

import json

import pytest

from tools.benchkit.profiles import (
    BENCH_DEFAULTS,
    Profile,
    available_profiles,
    load_profile,
)


def test_builtin_profiles() -> None:
    assert {"smoke", "matrix", "offline"} <= set(available_profiles())
    smoke = load_profile("smoke")
    assert smoke.mode == "serving"
    assert smoke.server["model"] == "Qwen/Qwen3-0.6B"
    cases = smoke.cases()
    assert len(cases) == 1
    assert cases[0]["concurrency"] == 2
    assert cases[0]["num_requests"] == 4
    assert cases[0]["stream"] is True
    assert cases[0]["exact_input"] is False
    assert "timeout_s" in cases[0]

    offline = load_profile("offline")
    assert offline.mode == "offline"
    assert offline.offline["model"] == "Qwen/Qwen3-0.6B"
    assert len(offline.cases()) == 1

    with pytest.raises(ValueError, match="unknown profile"):
        load_profile("does-not-exist")


def test_matrix_expansion() -> None:
    matrix = load_profile("matrix")
    cases = matrix.cases()
    assert len(cases) == 6
    combos = {(case["concurrency"], case["input_len"]) for case in cases}
    assert combos == {(1, 128), (1, 512), (4, 128), (4, 512), (16, 128), (16, 512)}
    assert all(case["output_len"] == 32 for case in cases)


def test_load_profile_json_file(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "custom.json"
    path.write_text(
        json.dumps(
            {
                "name": "custom",
                "mode": "serving",
                "server": {"model": "m"},
                "bench": {"num_requests": 2, "concurrency": [1, 2]},
                "repeats": 2,
                "tags": ["custom"],
            }
        ),
        encoding="utf-8",
    )
    profile = load_profile(str(path))
    assert profile.name == "custom"
    assert profile.repeats == 2
    assert profile.tags == ["custom"]
    cases = profile.cases()
    assert [case["concurrency"] for case in cases] == [1, 2]
    assert cases[0]["input_len"] == BENCH_DEFAULTS["input_len"]


def test_profile_validation_errors() -> None:
    with pytest.raises(ValueError, match="missing server.model"):
        Profile.from_dict({"name": "x", "bench": {"num_requests": 1}})
    with pytest.raises(ValueError, match="missing offline.model"):
        Profile.from_dict({"name": "x", "mode": "offline", "bench": {"num_requests": 1}})
    with pytest.raises(ValueError, match="unknown profile mode"):
        Profile.from_dict({"name": "x", "mode": "bad", "bench": {"num_requests": 1}})
    with pytest.raises(ValueError, match="empty bench"):
        Profile.from_dict({"name": "x", "server": {"model": "m"}})
    with pytest.raises(ValueError, match="repeats"):
        Profile.from_dict(
            {"name": "x", "server": {"model": "m"}, "bench": {"num_requests": 1}, "repeats": 0}
        )
    profile = Profile.from_dict(
        {"name": "x", "server": {"model": "m"}, "bench": {"concurrency": []}}
    )
    with pytest.raises(ValueError, match="must not be empty"):
        profile.cases()


def test_workload_scenario_profiles() -> None:
    interactive = load_profile("interactive")
    case = interactive.cases()[0]
    assert case["scenario"] == "interactive"
    assert case["concurrency"] == 1
    assert case["input_len"] == 1024
    assert case["output_len"] == 256

    long_context = load_profile("long_context")
    assert [case["input_len"] for case in long_context.cases()] == [
        8192,
        16384,
        32768,
        65536,
    ]

    sweep = load_profile("concurrency_sweep")
    cases = sweep.cases()
    assert [case["concurrency"] for case in cases] == [1, 2, 4, 8, 16, 32, 64, 128]
    # num_requests=auto 按并发 × requests_per_concurrency 计算
    assert cases[0]["num_requests"] == 4
    assert cases[-1]["num_requests"] == 256

    prefix = load_profile("prefix_cache")
    prefix_case = prefix.cases()[0]
    assert prefix_case["scenario"] == "prefix_cache"
    assert prefix_case["shared_prefix_len"] == 4096
    assert prefix_case["cache_state"] == "mixed"
    assert prefix_case["concurrency"] == 1
