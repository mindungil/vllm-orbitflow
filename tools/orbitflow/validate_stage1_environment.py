# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-closed preflight for the OrbitFlow Stage 1 publication campaign."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

import vllm
from vllm.platforms import current_platform

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_BASE = "752a3a504485790a2e8491cacbb35c137339ad34"
EXPECTED_BRANCH = "orbitflow-v1-stage1-faithful"
TRACE = REPO_ROOT / "benchmarks/orbitflow/traces/trace_mix4_all.json"
TRACE_SHA256 = "4ce13ff431d8c491d21a5ae413079b0b9e9e8fcd8416dc5129077bd32af69876"
DEFAULT_MODEL = "NousResearch/Meta-Llama-3.1-8B-Instruct"
DEFAULT_MODEL_REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"


def selected_gpu_indices(value: str | None, physical_count: int) -> list[int]:
    """Resolve the physical GPUs assigned to this campaign process."""
    if value is None:
        return list(range(physical_count))
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    if not tokens:
        raise ValueError("CUDA_VISIBLE_DEVICES selects no GPUs")
    try:
        indices = [int(token) for token in tokens]
    except ValueError as error:
        raise ValueError(
            "Stage 1 requires numeric CUDA_VISIBLE_DEVICES indices"
        ) from error
    if len(indices) != len(set(indices)):
        raise ValueError("CUDA_VISIBLE_DEVICES contains duplicate indices")
    if any(index < 0 or index >= physical_count for index in indices):
        raise ValueError(
            "CUDA_VISIBLE_DEVICES is outside physical GPU range "
            f"0..{physical_count - 1}"
        )
    return indices


def command(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True)


def add_check(
    checks: list[dict[str, Any]], name: str, passed: bool, observed: Any
) -> None:
    checks.append({"name": name, "passed": bool(passed), "observed": observed})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-gpus", type=int, default=4)
    parser.add_argument("--min-memory-mib", type=int, default=90_000)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument(
        "--solver-backend",
        choices=("auto", "gurobi", "highs", "search"),
        default="gurobi",
    )
    parser.add_argument(
        "--hf-cache",
        type=Path,
        default=Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checks: list[dict[str, Any]] = []

    head = command("git", "rev-parse", "HEAD")
    branch = command("git", "branch", "--show-current")
    ancestor = command("git", "merge-base", "--is-ancestor", UPSTREAM_BASE, "HEAD")
    status = command("git", "status", "--porcelain")
    add_check(checks, "git_head", head.returncode == 0, head.stdout.strip())
    imported_vllm = Path(vllm.__file__).resolve()
    add_check(
        checks,
        "vllm_source_checkout",
        imported_vllm.is_relative_to(REPO_ROOT),
        str(imported_vllm),
    )
    add_check(
        checks,
        "stage1_branch",
        branch.returncode == 0 and branch.stdout.strip() == EXPECTED_BRANCH,
        branch.stdout.strip(),
    )
    add_check(
        checks, "upstream_base_is_ancestor", ancestor.returncode == 0, UPSTREAM_BASE
    )
    add_check(
        checks,
        "clean_worktree",
        status.returncode == 0 and (args.allow_dirty or not status.stdout.strip()),
        status.stdout.splitlines(),
    )

    trace_hash = (
        hashlib.sha256(TRACE.read_bytes()).hexdigest() if TRACE.exists() else None
    )
    add_check(checks, "vendored_trace_sha256", trace_hash == TRACE_SHA256, trace_hash)

    model_cache_name = "models--" + args.model.replace("/", "--")
    model_dir = (
        args.hf_cache / "hub" / model_cache_name / "snapshots" / args.model_revision
    )
    index_path = model_dir / "model.safetensors.index.json"
    required_model_files = ["config.json", "tokenizer.json", index_path.name]
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text())
            required_model_files.extend(sorted(set(index["weight_map"].values())))
        except (json.JSONDecodeError, KeyError, OSError):
            required_model_files.append("<valid-model.safetensors.index.json>")
    missing_model_files = [
        name for name in required_model_files if not (model_dir / name).exists()
    ]
    add_check(
        checks, "pinned_model_snapshot", not missing_model_files, missing_model_files
    )

    add_check(
        checks,
        "torch_cuda_available",
        torch.accelerator.is_available() and current_platform.is_cuda(),
        torch.version.cuda,
    )
    gpu_names: list[str] = []
    try:
        gpu_names = [
            current_platform.get_device_name(i)
            for i in range(current_platform.device_count())
        ]
    except Exception as error:
        gpu_names = [f"ERROR: {error}"]
    try:
        selected_indices = selected_gpu_indices(
            os.environ.get("CUDA_VISIBLE_DEVICES"), args.expected_gpus
        )
    except ValueError as error:
        selected_indices = []
        add_check(checks, "gpu_selection", False, str(error))
    else:
        add_check(checks, "gpu_selection", True, selected_indices)
    add_check(checks, "gpu_count", len(gpu_names) == len(selected_indices), gpu_names)
    add_check(
        checks,
        "gpu_architecture",
        bool(gpu_names) and all("RTX PRO 6000 Blackwell" in name for name in gpu_names),
        gpu_names,
    )

    smi = command(
        "nvidia-smi",
        "--query-gpu=index,uuid,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    )
    smi_rows = [row.strip() for row in smi.stdout.splitlines() if row.strip()]
    userspace_driver_versions: list[str] = []
    memories: list[int] = []
    gpu_uuids: dict[int, str] = {}
    for row in smi_rows:
        with contextlib.suppress(IndexError, ValueError):
            index, uuid, driver_version, memory = row.split(",", maxsplit=3)
            gpu_uuids[int(index.strip())] = uuid.strip()
            userspace_driver_versions.append(driver_version.strip())
            memories.append(int(memory.strip()))
    add_check(
        checks,
        "gpu_memory",
        len(memories) == args.expected_gpus
        and min(memories, default=0) >= args.min_memory_mib,
        smi_rows if smi.returncode == 0 else smi.stderr.strip(),
    )
    compute_apps = command(
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    )
    compute_app_rows = [
        row.strip() for row in compute_apps.stdout.splitlines() if row.strip()
    ]
    selected_uuids = {
        gpu_uuids[index] for index in selected_indices if index in gpu_uuids
    }
    selected_compute_app_rows = [
        row
        for row in compute_app_rows
        if row.split(",", maxsplit=1)[0].strip() in selected_uuids
    ]
    add_check(
        checks,
        "gpu_compute_idle",
        compute_apps.returncode == 0
        and len(selected_uuids) == len(selected_indices)
        and not selected_compute_app_rows,
        selected_compute_app_rows
        if compute_apps.returncode == 0
        else compute_apps.stderr.strip(),
    )
    kernel_driver_version = None
    driver_version_path = Path("/sys/module/nvidia/version")
    if driver_version_path.exists():
        kernel_driver_version = driver_version_path.read_text().strip()
    add_check(
        checks,
        "kernel_userspace_driver_match",
        bool(kernel_driver_version)
        and len(userspace_driver_versions) == args.expected_gpus
        and all(
            version == kernel_driver_version for version in userspace_driver_versions
        ),
        {
            "kernel": kernel_driver_version,
            "userspace": userspace_driver_versions,
            "override_root": os.environ.get("NVIDIA_USERSPACE_ROOT"),
        },
    )
    add_check(
        checks,
        "flashinfer_sampler_disabled",
        os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") == "0",
        os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
    )
    if args.solver_backend == "gurobi":
        solver_observed: dict[str, Any] = {}
        try:
            import gurobipy as gp
            from gurobipy import GRB
        except ImportError as error:
            solver_observed = {
                "error_type": type(error).__name__,
                "error": str(error),
            }
            solver_passed = False
        else:
            try:
                model = gp.Model("orbitflow_stage1_preflight")
                model.Params.OutputFlag = 0
                variable = model.addVar(vtype=GRB.BINARY, name="x")
                model.setObjective(variable, GRB.MAXIMIZE)
                model.optimize()
                solver_observed = {
                    "gurobipy": ".".join(str(value) for value in gp.gurobi.version()),
                    "status": int(model.Status),
                    "solution_count": int(model.SolCount),
                }
                solver_passed = (
                    model.Status == GRB.OPTIMAL
                    and model.SolCount == 1
                    and variable.X == 1.0
                )
            except gp.GurobiError as error:
                solver_observed = {
                    "gurobipy": ".".join(str(value) for value in gp.gurobi.version()),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                solver_passed = False
        add_check(checks, "gurobi_milp_backend", solver_passed, solver_observed)
    elif args.solver_backend == "highs":
        solver_observed: dict[str, Any] = {}
        try:
            import scipy
            from packaging.version import Version
            from scipy.optimize._highspy import _core as highs

            api_present = all(
                hasattr(highs, name)
                for name in ("_Highs", "HighsLp", "HighsLinearObjective")
            )
            version_supported = (
                Version("1.18") <= Version(scipy.__version__) < Version("1.19")
            )
            solver_observed = {
                "scipy": scipy.__version__,
                "native_highs_api": api_present,
                "hierarchical_objective_api": hasattr(highs, "HighsLinearObjective"),
                "supported_version": version_supported,
            }
            solver_passed = api_present and version_supported
        except (ImportError, RuntimeError, ValueError) as error:
            solver_observed = {
                "error_type": type(error).__name__,
                "error": str(error),
            }
            solver_passed = False
        add_check(checks, "highs_milp_backend", solver_passed, solver_observed)

    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "passed": all(item["passed"] for item in checks),
        "expected": {
            "upstream_base": UPSTREAM_BASE,
            "branch": EXPECTED_BRANCH,
            "model": args.model,
            "model_revision": args.model_revision,
            "solver_backend": args.solver_backend,
            "vllm_version": vllm.__version__,
            "selected_gpu_indices": selected_indices,
        },
        "checks": checks,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    if not payload["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
