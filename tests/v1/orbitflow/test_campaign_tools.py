# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tools.orbitflow.audit_stage1_results import (
    audit_companion_artifacts,
    audit_correctness_pair,
    audit_planner_trace,
    audit_result,
    normalized_command,
    portable_path,
    sha256,
)
from tools.orbitflow.build_slo_profile import build_profile
from tools.orbitflow.package_stage1_evidence import sha256 as evidence_sha256
from tools.orbitflow.package_stage1_evidence import split_file, validate_complete_audit
from tools.orbitflow.render_stage1_tables import render_report
from tools.orbitflow.run_stage1_campaign import (
    expand_runs,
    repository_environment,
    suite_environment_output,
    validate_sharding,
)
from tools.orbitflow.summarize_stage1_results import (
    bootstrap_median_ci,
    fit_resident_profile,
    fit_resident_profiles,
    summarize_metrics,
    summarize_planner_trace,
)
from tools.orbitflow.validate_stage1_environment import selected_gpu_indices


def test_selected_gpu_indices_defaults_to_all_physical_gpus() -> None:
    assert selected_gpu_indices(None, 4) == [0, 1, 2, 3]


def test_selected_gpu_indices_accepts_disjoint_numeric_assignment() -> None:
    assert selected_gpu_indices("1,3", 4) == [1, 3]


@pytest.mark.parametrize("value", ["", "0,0", "4", "GPU-uuid"])
def test_selected_gpu_indices_rejects_ambiguous_assignment(value: str) -> None:
    with pytest.raises(ValueError):
        selected_gpu_indices(value, 4)


@pytest.mark.parametrize(
    ("script_name", "expected_option"),
    [
        ("audit_stage1_results.py", "--allow-incomplete"),
        ("build_slo_profile.py", "--expected-count"),
        ("render_stage1_tables.py", "--bootstrap-samples"),
        ("package_stage1_evidence.py", "--part-size-mib"),
    ],
)
def test_campaign_tool_is_standalone_runnable(
    tmp_path: Path, script_name: str, expected_option: str
) -> None:
    script = Path(__file__).parents[3] / "tools/orbitflow" / script_name
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert expected_option in completed.stdout


def test_audit_command_normalization_preserves_args_across_checkouts() -> None:
    first = [
        "/first/.venv/bin/python",
        "/first/benchmarks/orbitflow/benchmark_long_context.py",
        "--output",
        "/first/results/run.json",
        "--model",
        "org/model",
    ]
    second = [argument.replace("/first", "/second") for argument in first]
    assert normalized_command(first) == normalized_command(second)
    second[0] = "/shared/environment/bin/python3"
    assert normalized_command(first) == normalized_command(second)
    changed = second.copy()
    changed[-1] = "org/different-model"
    assert normalized_command(first) != normalized_command(changed)


def test_audit_paths_are_repository_relative() -> None:
    path = Path(__file__).parents[3] / "benchmarks/orbitflow/README.md"
    assert portable_path(path) == "benchmarks/orbitflow/README.md"


def test_evidence_packager_requires_complete_audit(tmp_path: Path) -> None:
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "complete": True,
                "expected_count": 460,
                "counts": {"valid": 460, "invalid": 0, "missing": 0},
            }
        )
    )
    assert validate_complete_audit(audit)["expected_count"] == 460
    audit.write_text(
        json.dumps(
            {
                "complete": False,
                "expected_count": 460,
                "counts": {"valid": 459, "invalid": 0, "missing": 1},
            }
        )
    )
    with pytest.raises(ValueError, match="incomplete"):
        validate_complete_audit(audit)


def test_evidence_splitter_preserves_bytes_and_hash(tmp_path: Path) -> None:
    archive = tmp_path / "evidence.tar.zst"
    payload = bytes(range(251)) * 20
    archive.write_bytes(payload)
    expected_hash = evidence_sha256(archive)
    parts = split_file(archive, part_size=777)
    assert not archive.exists()
    assert len(parts) > 1
    assert b"".join(part.read_bytes() for part in parts) == payload
    reassembled = tmp_path / "reassembled.tar.zst"
    reassembled.write_bytes(b"".join(part.read_bytes() for part in parts))
    assert evidence_sha256(reassembled) == expected_hash


def test_campaign_expansion_is_a_cartesian_product(tmp_path) -> None:
    spec = {
        "output_root": str(tmp_path),
        "defaults": {"model": "model"},
        "cases": [
            {
                "suite": "selected",
                "name": "case",
                "args": {"mode": "baseline"},
                "matrix": {"seed": [1, 2], "tensor_parallel_size": [1, 2]},
            },
            {"suite": "ignored", "name": "case", "matrix": {}},
        ],
    }

    runs = expand_runs(spec, {"selected"})

    assert len(runs) == 4
    assert {run["name"] for run in runs} == {"case"}
    assert len({run["run_id"] for run in runs}) == 4
    assert all("--output" in run["command"] for run in runs)
    assert all(run["console_log"].endswith("__console.log") for run in runs)


def test_suite_preflight_does_not_rewrite_legacy_tracked_environment(
    tmp_path: Path,
) -> None:
    output = suite_environment_output({"output_root": str(tmp_path)}, "correctness")

    assert output == tmp_path / "environment__correctness__preflight.json"
    assert output.name != "environment__correctness.json"


def test_campaign_subprocesses_import_from_declaring_checkout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/another/checkout")

    environment = repository_environment()

    repository = str(Path(__file__).parents[3])
    assert environment["PYTHONPATH"].split(":", maxsplit=1) == [
        repository,
        "/another/checkout",
    ]


def test_suite_preflight_is_git_ignored() -> None:
    output = suite_environment_output(
        {"output_root": "results/orbitflow/stage1-campaign"}, "correctness"
    )

    completed = subprocess.run(
        ["git", "check-ignore", "--quiet", str(output)],
        cwd=Path(__file__).parents[3],
        check=False,
    )
    assert completed.returncode == 0


def test_stage1_table_renderer_emits_suite_metrics(tmp_path: Path) -> None:
    identity = json.dumps(
        {
            "suite": "headline",
            "name": "orbitflow",
            "dimensions": {"arrival_rate_rpm": 150},
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    groups = {
        identity: [
            {
                "result": {
                    "output_token_throughput": 12.5,
                    "p99_itl_ms": 42.0,
                    "request_tbt_slo_attainment": 0.9,
                    "request_tpot_slo_attainment": 1.0,
                    "ttft_ms": {"median": 100.0},
                    "e2e_ms": {"median": 200.0},
                },
                "planner_path": tmp_path / "absent-planner.json",
            }
        ]
    }
    rendered = render_report(groups, missing=[], invalid=[], bootstrap_samples=10)
    assert "## headline" in rendered
    assert "| orbitflow |" in rendered
    assert "| --- | ---: | ---: |" in rendered
    assert "12.500 [12.500, 12.500]" in rendered
    assert "누락 run: 0" in rendered


def test_sharding_rejects_performance_suites_without_interference_gate() -> None:
    runs = [{"suite": "headline"}, {"suite": "correctness"}]
    with pytest.raises(ValueError, match="interference study"):
        validate_sharding(runs, shard_count=4, allow_performance=False)


def test_sharding_allows_correctness_or_explicitly_qualified_hardware() -> None:
    validate_sharding(
        [{"suite": "correctness-70b"}],
        shard_count=2,
        allow_performance=False,
    )
    validate_sharding([{"suite": "headline"}], shard_count=4, allow_performance=True)


def test_stage1_publication_campaign_uses_full_orbitflow_treatments() -> None:
    spec = json.loads(Path("benchmarks/orbitflow/stage1_campaign.json").read_text())
    all_runs = expand_runs(spec, None)
    assert len(all_runs) == 384
    assert all(
        run["command"][run["command"].index("--solver-backend") + 1] == "gurobi"
        for run in all_runs
    )

    correctness = expand_runs(spec, {"correctness"})
    assert len(correctness) == 12
    assert all("--enforce-eager" in run["command"] for run in correctness)
    assert all(
        run["command"][run["command"].index("--tbt-slo-ms") + 1] == "40"
        for run in correctness
        if run["name"] in {"stock-control", "orbitflow-validated"}
    )
    assert {run["name"] for run in correctness} == {
        "stock-control",
        "orbitflow-validated",
        "pause-stock-control",
        "pause-transaction",
    }
    assert (
        sum(
            run["command"][run["command"].index("--tensor-parallel-size") + 1] == "4"
            for run in correctness
        )
        == 4
    )
    pause_runs = [run for run in correctness if run["name"] == "pause-transaction"]
    assert len(pause_runs) == 3
    assert all("--validate-transfers" in run["command"] for run in pause_runs)
    assert all(
        run["command"][run["command"].index("--tbt-slo-ms") + 1] == "0.001"
        for run in pause_runs
    )

    headline = expand_runs(spec, {"headline"})
    assert len(headline) == 144
    assert all(
        run["command"][run["command"].index("--trace-length-scale") + 1] == "3"
        for run in headline
    )
    orbitflow = [run for run in headline if "--enable-token-deposit" in run["command"]]
    assert len(orbitflow) == 18
    assert all(
        run["command"][run["command"].index("--mode") + 1] == "request-wise"
        for run in orbitflow
    )

    components = expand_runs(spec, {"components"})
    assert len(components) == 12
    placement = [
        run["command"]
        for run in components
        if run["run_id"].startswith("components__placement")
    ]
    assert all("--no-pause-resume" in command for command in placement)
    assert all(
        run["command"][run["command"].index("--trace-length-scale") + 1] == "3"
        for run in components
    )
    pause_resume = next(
        run["command"]
        for run in components
        if run["run_id"].startswith("components__pause-resume")
    )
    token_deposit = next(
        run["command"]
        for run in components
        if run["run_id"].startswith("components__token-deposit")
    )
    assert "--no-pause-resume" not in pause_resume
    assert "--enable-token-deposit" not in pause_resume
    assert "--enable-token-deposit" in token_deposit

    components_loose = expand_runs(spec, {"components-loose"})
    assert len(components_loose) == 12
    assert all(
        run["command"][run["command"].index("--slo-scale") + 1] == "3.5"
        for run in components_loose
    )

    expected_comparative_counts = {
        "context-comparative": 45,
        "batch-comparative": 18,
        "burstiness-comparative": 18,
        "tensor-parallel-comparative": 42,
    }
    for suite, count in expected_comparative_counts.items():
        assert len(expand_runs(spec, {suite})) == count

    for suite in ("context", "batch", "burstiness", "tensor-parallel"):
        original = expand_runs(spec, {suite})
        assert all("--enable-token-deposit" in run["command"] for run in original)

    for suite in (
        "context-comparative",
        "batch-comparative",
        "burstiness-comparative",
        "tensor-parallel-comparative",
    ):
        for run in expand_runs(spec, {suite}):
            command = run["command"]
            mode = command[command.index("--mode") + 1]
            if mode == "request-wise":
                assert "--enable-token-deposit" in command
            else:
                assert mode in {
                    "flexgen-plus",
                    "slo-aware",
                    "dynamic-heuristic",
                }
                assert "--enable-token-deposit" not in command

    tp_comparative = expand_runs(spec, {"tensor-parallel-comparative"})
    assert {
        run["command"][run["command"].index("--tensor-parallel-size") + 1]
        for run in tp_comparative
    } == {"2", "4"}
    assert {
        run["command"][run["command"].index("--slo-scale") + 1]
        for run in tp_comparative
    } == {"1.5", "3.5"}


def test_stage1_70b_campaign_covers_comparative_long_context() -> None:
    spec = json.loads(Path("benchmarks/orbitflow/stage1_70b_campaign.json").read_text())
    assert len(expand_runs(spec, None)) == 82

    runs = expand_runs(spec, {"context-70b"})

    assert len(runs) == 54
    assert all(
        run["command"][run["command"].index("--tensor-parallel-size") + 1] == "4"
        for run in runs
    )
    assert {run["command"][run["command"].index("--mode") + 1] for run in runs} == {
        "flexgen-plus",
        "dynamic-heuristic",
        "request-wise",
    }
    assert {
        run["command"][run["command"].index("--trace-length-scale") + 1] for run in runs
    } == {"0.5", "2", "8"}
    assert {
        run["command"][run["command"].index("--slo-scale") + 1] for run in runs
    } == {"1.5", "3.5"}
    assert all(
        ("--enable-token-deposit" in run["command"])
        == (run["command"][run["command"].index("--mode") + 1] == "request-wise")
        for run in runs
    )

    all_runs = expand_runs(spec, None)
    first_tp4 = next(
        index
        for index, run in enumerate(all_runs)
        if "--tensor-parallel-size" in run["command"]
        and run["command"][run["command"].index("--tensor-parallel-size") + 1] == "4"
    )
    assert all(
        "--tensor-parallel-size" in run["command"]
        and run["command"][run["command"].index("--tensor-parallel-size") + 1] == "4"
        for run in all_runs[first_tp4:]
    )


def test_bootstrap_interval_is_deterministic_and_contains_median() -> None:
    first = bootstrap_median_ci([1, 2, 3], samples=1000)
    second = bootstrap_median_ci([1, 2, 3], samples=1000)

    assert first == second
    assert first[0] <= 2 <= first[1]


def test_summary_includes_nested_ttft_and_e2e_metrics() -> None:
    repetitions = [
        {
            "elapsed_s": 10,
            "ttft_ms": {"median": 100, "p95": 200},
            "e2e_ms": {"median": 300, "p95": 400},
        },
        {
            "elapsed_s": 12,
            "ttft_ms": {"median": 120, "p95": 220},
            "e2e_ms": {"median": 320, "p95": 420},
        },
    ]

    metrics = summarize_metrics(repetitions, bootstrap_samples=100)

    assert metrics["elapsed_s"]["median"] == 11
    assert metrics["median_ttft_ms"]["median"] == 110
    assert metrics["p95_ttft_ms"]["median"] == 210
    assert metrics["median_e2e_ms"]["median"] == 310
    assert metrics["p95_e2e_ms"]["median"] == 410


def test_build_slo_profile_validates_coverage_and_provenance(tmp_path) -> None:
    sources = []
    for prompt_length in (100, 200):
        for seed in (1, 2):
            path = tmp_path / f"calibration-{prompt_length}-{seed}.json"
            result = {
                "config": {
                    "mode": "baseline",
                    "trace_file": None,
                    "num_prompts": 1,
                    "output_len": 3,
                    "model": "model",
                    "revision": "revision",
                    "tensor_parallel_size": 2,
                    "vllm_kv_cache_gb": 16.0,
                },
                "manifest": {
                    "model": "model",
                    "model_revision": "revision",
                    "git_commit": "commit",
                    "git_dirty": False,
                    "git_untracked_count": 0,
                    "gpu_names": ["GPU", "GPU"],
                    "seed": seed,
                },
                "stream_token_trace": True,
                "requests": [
                    {
                        "prompt_tokens": prompt_length,
                        "output_tokens": 3,
                        "inter_token_ms": [
                            10 + 2 * (prompt_length + index + 1) for index in range(2)
                        ],
                    }
                ],
            }
            path.write_text(json.dumps(result))
            sources.append((path, result))

    profile = build_profile(
        sources,
        profile_id="profile",
        expected_count=4,
        expected_prompt_lengths=[100, 200],
        expected_seeds=[1, 2],
        minimum_r_squared=0.99,
    )

    assert profile["profile_id"] == "profile"
    assert profile["a_seconds_per_token"] == pytest.approx(0.002)
    assert profile["b_seconds"] == pytest.approx(0.01)
    assert profile["tensor_parallel_size"] == 2
    assert profile["vllm_kv_cache_gb"] == 16
    assert len(profile["source_result_sha256"]) == 4


def test_build_slo_profile_rejects_dirty_manifest(tmp_path) -> None:
    path = tmp_path / "calibration.json"
    result: dict[str, Any] = {
        "config": {
            "mode": "baseline",
            "trace_file": None,
            "num_prompts": 1,
            "output_len": 2,
            "model": "model",
            "revision": "revision",
            "tensor_parallel_size": 1,
            "vllm_kv_cache_gb": 12,
        },
        "manifest": {
            "model": "model",
            "model_revision": "revision",
            "git_commit": "commit",
            "git_dirty": True,
            "git_untracked_count": 0,
            "gpu_names": ["GPU"],
            "seed": 1,
        },
        "stream_token_trace": True,
        "requests": [
            {
                "prompt_tokens": 100,
                "output_tokens": 2,
                "inter_token_ms": [1, 2],
            }
        ],
    }
    path.write_text(json.dumps(result))

    with pytest.raises(ValueError, match="dirty calibration manifest"):
        build_profile(
            [(path, result)],
            profile_id="profile",
            expected_count=1,
            expected_prompt_lengths=[100],
            expected_seeds=[1],
            minimum_r_squared=0,
        )


def test_stage1_result_audit_checks_provenance_and_planner(tmp_path) -> None:
    trace_input = tmp_path / "trace.json"
    profile_input = tmp_path / "profile.json"
    planner_trace = tmp_path / "planner.json"
    trace_input.write_text("[]")
    profile_input.write_text("{}")
    planner_trace.write_text(
        json.dumps(
            {
                "planning_policy": "orbitflow",
                "events": [{"event": "solve", "status": "ok"}],
            }
        )
    )
    command = [
        "python",
        "benchmark.py",
        "--model",
        "model",
        "--revision",
        "revision",
        "--seed",
        "101",
    ]
    run = {"command": command, "planner_trace": str(planner_trace)}
    result: dict[str, Any] = {
        "config": {
            "num_prompts": 1,
            "trace_file": str(trace_input),
            "slo_profile_file": str(profile_input),
            "effective_planning_policy": "orbitflow",
        },
        "manifest": {
            "command": command,
            "git_commit": "commit",
            "git_dirty": False,
            "git_untracked_count": 0,
            "model": "model",
            "model_revision": "revision",
            "seed": 101,
            "trace_sha256": sha256(trace_input),
            "slo_profile_sha256": sha256(profile_input),
        },
        "requests": [
            {
                "request_id": "request-0",
                "output_tokens": 3,
                "inter_token_ms": [1, 2],
            }
        ],
        "generated_tokens": 3,
        "stream_token_trace": True,
    }

    assert audit_result(run, result) == []

    result["manifest"]["git_dirty"] = True
    planner_trace.write_text(
        json.dumps({"planning_policy": "orbitflow", "events": [{"event": "error"}]})
    )
    errors = audit_result(run, result)
    assert "manifest is dirty" in errors
    assert "planner trace contains 1 error events" in errors
    assert "planner trace contains no solve events" in errors


def test_stage1_result_audit_pins_the_resolved_solver_backend(tmp_path) -> None:
    trace_input = tmp_path / "trace.json"
    profile_input = tmp_path / "profile.json"
    planner_trace = tmp_path / "planner.json"
    trace_input.write_text("[]")
    profile_input.write_text("{}")
    command = ["python", "benchmark.py", "--model", "model", "--revision", "rev"]
    run = {"command": command, "planner_trace": str(planner_trace)}
    result = {
        "config": {
            "num_prompts": 1,
            "trace_file": str(trace_input),
            "slo_profile_file": str(profile_input),
            "effective_planning_policy": "orbitflow",
            "solver_backend": "gurobi",
        },
        "manifest": {
            "command": command,
            "git_commit": "commit",
            "git_dirty": False,
            "git_untracked_count": 0,
            "model": "model",
            "model_revision": "rev",
            "seed": None,
            "trace_sha256": sha256(trace_input),
            "slo_profile_sha256": sha256(profile_input),
        },
        "requests": [{"request_id": "request", "output_tokens": 1}],
        "generated_tokens": 1,
        "stream_token_trace": False,
    }
    planner_trace.write_text(
        json.dumps(
            {
                "planning_policy": "orbitflow",
                "configured_solver_backend": "gurobi",
                "events": [
                    {
                        "event": "solve",
                        "status": "ok",
                        "solver_backend": "gurobi",
                        "solver_status": "optimal",
                        "solver_attempts": [["gurobi", "optimal"]],
                    },
                    {
                        "event": "solve",
                        "status": "ok",
                        "solver_backend": "no_op",
                        "solver_status": "empty_batch",
                        "solver_attempts": [["no_op", "empty_batch"]],
                    },
                ],
            }
        )
    )

    assert audit_result(run, result) == []

    planner_trace.write_text(
        json.dumps(
            {
                "planning_policy": "orbitflow",
                "configured_solver_backend": "gurobi",
                "events": [
                    {
                        "event": "solve",
                        "status": "ok",
                        "solver_backend": "capacity_fallback",
                        "solver_status": "exhaustive_optimal",
                        "solver_attempts": [
                            ["gurobi", "infeasible"],
                            ["capacity_fallback", "exhaustive_optimal"],
                        ],
                    }
                ],
            }
        )
    )
    assert audit_result(run, result) == []

    planner_trace.write_text(
        json.dumps(
            {
                "planning_policy": "orbitflow",
                "configured_solver_backend": "gurobi",
                "events": [
                    {
                        "event": "solve",
                        "status": "ok",
                        "solver_backend": "capacity_fallback",
                        "solver_status": "deadline_incumbent",
                        "solver_attempts": [
                            ["gurobi", "deadline_no_incumbent"],
                            ["capacity_fallback", "deadline_incumbent"],
                        ],
                    }
                ],
            }
        )
    )
    errors = audit_result(run, result)
    assert any("non-optimal/error attempts" in error for error in errors)
    assert any("not resolved by the configured backend" in error for error in errors)

    planner_trace.write_text(
        json.dumps(
            {
                "planning_policy": "orbitflow",
                "configured_solver_backend": "gurobi",
                "events": [
                    {
                        "event": "solve",
                        "status": "ok",
                        "solver_backend": "search",
                        "solver_status": "deadline_incumbent",
                        "solver_attempts": [["search", "deadline_incumbent"]],
                    }
                ],
            }
        )
    )
    errors = audit_result(run, result)
    assert any("never attempted configured solver" in error for error in errors)
    assert any("unexpected optimization backends" in error for error in errors)


def test_stage1_audit_requires_a_complete_physical_pause_transaction(
    tmp_path: Path,
) -> None:
    planner_trace = tmp_path / "planner.json"
    common = {
        "planning_policy": "orbitflow",
        "configured_solver_backend": "gurobi",
    }
    solve = {
        "event": "solve",
        "status": "ok",
        "solver_backend": "gurobi",
        "solver_status": "optimal",
        "solver_attempts": [["gurobi", "optimal"]],
    }
    transaction = [
        {
            "event": "pause_requested",
            "request_id": "r",
            "generation": 1,
            "num_computed_tokens": 64,
            "expected_d2h_bytes": 4096,
        },
        {
            "event": "deposit_complete",
            "request_id": "r",
            "generation": 1,
            "num_computed_tokens": 64,
            "tp_world_size": 2,
            "tp_ack_count": 2,
            "expected_d2h_bytes": 4096,
        },
        {
            "event": "blocks_freed",
            "request_id": "r",
            "generation": 1,
            "num_computed_tokens": 64,
            "gpu_blocks_freed": 128,
            "staging_assignments_released": 8,
        },
        {
            "event": "restore_requested",
            "request_id": "r",
            "generation": 1,
            "num_computed_tokens": 64,
        },
        {
            "event": "restore_allocated",
            "request_id": "r",
            "generation": 1,
            "num_computed_tokens": 64,
            "pause_num_computed_tokens": 64,
            "gpu_blocks_allocated": 128,
            "staging_assignments_allocated": 8,
        },
        {
            "event": "resumed",
            "request_id": "r",
            "generation": 1,
            "resume_start_num_computed_tokens": 64,
            "num_computed_tokens": 65,
        },
    ]
    planner_trace.write_text(json.dumps(common | {"events": [solve, *transaction]}))

    assert (
        audit_planner_trace(
            planner_trace,
            "orbitflow",
            "gurobi",
            require_pause_transaction=True,
        )
        == []
    )

    transaction[2]["gpu_blocks_freed"] = 0
    planner_trace.write_text(json.dumps(common | {"events": [solve, *transaction]}))
    errors = audit_planner_trace(
        planner_trace,
        "orbitflow",
        "gurobi",
        require_pause_transaction=True,
    )
    assert any("positive freed/restored GPU blocks" in error for error in errors)

    transaction[2]["gpu_blocks_freed"] = 128
    transaction[4]["num_computed_tokens"] = 0
    planner_trace.write_text(json.dumps(common | {"events": [solve, *transaction]}))
    errors = audit_planner_trace(
        planner_trace,
        "orbitflow",
        "gurobi",
        require_pause_transaction=True,
    )
    assert any("computed-token state" in error for error in errors)

    transaction[4]["num_computed_tokens"] = 64
    transaction[1]["tp_ack_count"] = 1
    planner_trace.write_text(json.dumps(common | {"events": [solve, *transaction]}))
    errors = audit_planner_trace(
        planner_trace,
        "orbitflow",
        "gurobi",
        require_pause_transaction=True,
    )
    assert any("all-rank TP deposit barrier" in error for error in errors)


def test_correctness_pair_requires_exact_output_tokens_and_commit() -> None:
    control = {
        "manifest": {"git_commit": "abc"},
        "generated_tokens": 2,
        "requests": [
            {
                "request_id": "0",
                "prompt_tokens": 4,
                "output_tokens": 2,
                "output_token_ids": [7, 8],
            }
        ],
    }
    treatment = json.loads(json.dumps(control))

    assert audit_correctness_pair(treatment, control) == []

    treatment["requests"][0]["output_token_ids"] = [7, 9]
    errors = audit_correctness_pair(treatment, control)
    assert any("output tokens differ" in error for error in errors)


def test_stage1_result_audit_requires_publication_companions(tmp_path) -> None:
    output = tmp_path / "result.json"
    environment = tmp_path / "result__environment.json"
    console = tmp_path / "result__console.log"
    run = {
        "suite": "headline",
        "output": str(output),
        "console_log": str(console),
    }

    errors = audit_companion_artifacts(run)
    assert len(errors) == 2

    environment.write_text(json.dumps({"passed": True}))
    console.write_text("completed\n")
    assert audit_companion_artifacts(run) == []
    assert audit_companion_artifacts(run | {"suite": "calibration"}) == []


def test_resident_profile_recovers_linear_token_latency() -> None:
    result = {
        "config": {
            "mode": "baseline",
            "trace_file": None,
            "num_prompts": 1,
        },
        "stream_token_trace": True,
        "requests": [
            {
                "prompt_tokens": 100,
                "inter_token_ms": [202, 204, 206],
            }
        ],
    }

    profile = fit_resident_profile([result])

    assert profile is not None
    assert profile["a_seconds_per_token"] == pytest.approx(0.002)
    assert abs(profile["b_seconds"]) < 1e-12
    assert profile["r_squared"] == 1


def test_resident_profiles_do_not_pool_tensor_parallel_configs() -> None:
    def result(tp: int, base: int) -> dict:
        return {
            "model": "model",
            "manifest": {"model": "model", "model_revision": "revision"},
            "config": {
                "mode": "baseline",
                "trace_file": None,
                "num_prompts": 1,
                "tensor_parallel_size": tp,
                "vllm_kv_cache_gb": 12,
            },
            "stream_token_trace": True,
            "requests": [
                {
                    "prompt_tokens": base,
                    "inter_token_ms": [202, 204, 206],
                }
            ],
        }

    profiles = fit_resident_profiles([result(1, 100), result(2, 200)])

    assert [profile["tensor_parallel_size"] for profile in profiles] == [1, 2]


def test_planner_summary_reports_end_to_end_and_stale(tmp_path) -> None:
    path = tmp_path / "run__planner.json"
    path.write_text(
        __import__("json").dumps(
            {
                "planning_policy": "orbitflow",
                "async_planning": True,
                "events": [
                    {
                        "event": "submit",
                        "target_step": 4,
                        "monotonic_ns": 1_000_000,
                    },
                    {
                        "event": "solve",
                        "status": "ok",
                        "duration_ms": 2.5,
                        "solver_backend": "highs",
                        "solver_status": "optimal",
                        "solver_attempts": [["highs", "optimal"]],
                    },
                    {
                        "event": "consume",
                        "target_step": 4,
                        "monotonic_ns": 4_000_000,
                        "wait_ms": 0.01,
                        "blocked": True,
                    },
                    {"event": "stale", "target_step": 5, "monotonic_ns": 5},
                ],
            }
        )
    )

    summary = summarize_planner_trace(path)

    assert summary["event_counts"]["stale"] == 1
    assert summary["blocked_consumes"] == 1
    assert summary["solve_ms"]["median"] == 2.5
    assert summary["submit_to_terminal_ms"]["median"] == 3
    assert summary["solver_backend_outcomes"] == {"highs:optimal": 1}
    assert summary["solver_attempt_outcomes"] == {"highs:optimal": 1}
