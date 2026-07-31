# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from argparse import Namespace

import pytest

from benchmarks.orbitflow.benchmark_long_context import (
    generate_arrival_offsets,
    load_slo_profile,
    load_trace_lengths,
    request_tbt_slos,
)


def test_poisson_arrivals_are_deterministic_and_monotonic() -> None:
    first = generate_arrival_offsets(8, rate_rpm=60, cv=1, seed=7)
    second = generate_arrival_offsets(8, rate_rpm=60, cv=1, seed=7)

    assert first == second
    assert first[0] == 0
    assert all(current > previous for previous, current in zip(first, first[1:]))


def test_arrival_generator_validates_parameters() -> None:
    with pytest.raises(ValueError, match="rate"):
        generate_arrival_offsets(1, rate_rpm=0, cv=1, seed=0)
    with pytest.raises(ValueError, match="CV"):
        generate_arrival_offsets(1, rate_rpm=1, cv=0, seed=0)


def test_arrival_generator_uses_requested_workload_size() -> None:
    assert len(generate_arrival_offsets(4, rate_rpm=60, cv=1, seed=0)) == 4


def test_lognormal_arrivals_are_deterministic_and_monotonic() -> None:
    first = generate_arrival_offsets(
        8, rate_rpm=60, cv=3, seed=7, distribution="lognormal"
    )
    second = generate_arrival_offsets(
        8, rate_rpm=60, cv=3, seed=7, distribution="lognormal"
    )

    assert first == second
    assert all(current > previous for previous, current in zip(first, first[1:]))


def test_arrival_generator_rejects_unknown_distribution() -> None:
    with pytest.raises(ValueError, match="distribution"):
        generate_arrival_offsets(2, rate_rpm=60, cv=1, seed=0, distribution="bad")


def test_load_trace_lengths_sorts_by_arrival_and_applies_limit(tmp_path) -> None:
    path = tmp_path / "trace.json"
    path.write_text(
        json.dumps(
            {
                "requests": {
                    "late": {
                        "arrival_time": 3,
                        "input_length": 30,
                        "output_length": 4,
                    },
                    "early": {
                        "arrival_time": 1,
                        "input_length": 10,
                        "output_length": 2,
                    },
                }
            }
        )
    )

    assert load_trace_lengths(path, limit=1) == ([10], [2])
    assert load_trace_lengths(path, limit=0, scale=6) == ([60, 180], [12, 24])


@pytest.mark.parametrize("scale", [0, -1, float("inf"), float("nan")])
def test_load_trace_lengths_rejects_invalid_scale(tmp_path, scale) -> None:
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"requests": {}}))

    with pytest.raises(ValueError, match="scale"):
        load_trace_lengths(path, limit=0, scale=scale)


def test_profile_derived_request_slos_use_total_length_and_scale() -> None:
    args = Namespace(
        slo_profile_a=0.000001,
        slo_profile_b=0.05,
        slo_scale=1.5,
        request_tbt_slos=None,
        tbt_slo_ms=100,
    )

    assert request_tbt_slos(args, [1000, 2000], [100, 200]) == pytest.approx(
        [76.65, 78.3]
    )


def test_versioned_slo_profile_loads_coefficients(tmp_path) -> None:
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "a_seconds_per_token": 0.000001,
                "b_seconds": 0.05,
                "model": "model",
                "model_revision": "revision",
                "tensor_parallel_size": 1,
                "vllm_kv_cache_gb": 12,
            }
        )
    )
    args = Namespace(
        slo_profile_file=path,
        slo_profile_a=None,
        slo_profile_b=None,
        model="model",
        revision="revision",
        tensor_parallel_size=1,
        vllm_kv_cache_gb=12,
    )

    load_slo_profile(args)

    assert args.slo_profile_a == 0.000001
    assert args.slo_profile_b == 0.05


def test_versioned_slo_profile_rejects_inline_override(tmp_path) -> None:
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps({"a_seconds_per_token": 0.000001, "b_seconds": 0.05})
    )
    args = Namespace(
        slo_profile_file=path,
        slo_profile_a=0.1,
        slo_profile_b=0.2,
    )

    with pytest.raises(ValueError, match="mutually exclusive"):
        load_slo_profile(args)


def test_versioned_slo_profile_rejects_wrong_tp(tmp_path) -> None:
    path = tmp_path / "profile.json"
    path.write_text(
        json.dumps(
            {
                "a_seconds_per_token": 0.000001,
                "b_seconds": 0.05,
                "model": "model",
                "model_revision": "revision",
                "tensor_parallel_size": 1,
                "vllm_kv_cache_gb": 12,
            }
        )
    )
    args = Namespace(
        slo_profile_file=path,
        slo_profile_a=None,
        slo_profile_b=None,
        model="model",
        revision="revision",
        tensor_parallel_size=2,
        vllm_kv_cache_gb=12,
    )

    with pytest.raises(ValueError, match="does not match"):
        load_slo_profile(args)
