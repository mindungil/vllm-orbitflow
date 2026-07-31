# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expand and run the declarative OrbitFlow Stage 1 experiment matrix."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shlex
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = REPO_ROOT / "benchmarks/orbitflow/benchmark_long_context.py"


def repository_environment() -> dict[str, str]:
    """Make subprocess imports resolve to the checkout running the campaign."""
    environment = os.environ.copy()
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(REPO_ROOT) if not existing else os.pathsep.join((str(REPO_ROOT), existing))
    )
    return environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spec",
        type=Path,
        default=REPO_ROOT / "benchmarks/orbitflow/stage1_campaign.json",
    )
    parser.add_argument("--suite", action="append")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--allow-performance-sharding", action="store_true")
    parser.add_argument("--index-output", type=Path)
    return parser.parse_args()


def expand_environment(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    return os.path.expandvars(value)


def slug(value: Any) -> str:
    return str(value).lower().replace(".", "p").replace("/", "-").replace("_", "-")


def append_argument(command: list[str], key: str, value: Any) -> None:
    flag = "--" + key.replace("_", "-")
    if value is True:
        command.append(flag)
    elif value is False or value is None:
        return
    else:
        command.extend((flag, str(expand_environment(value))))


def validate_environment(
    model: str,
    revision: str,
    output: Path,
    *,
    solver_backend: str = "auto",
    allow_dirty: bool = False,
) -> subprocess.CompletedProcess[str]:
    validation_command = [
        sys.executable,
        str(REPO_ROOT / "tools/orbitflow/validate_stage1_environment.py"),
        "--output",
        str(output),
        "--model",
        model,
        "--model-revision",
        revision,
        "--solver-backend",
        solver_backend,
    ]
    if allow_dirty:
        validation_command.append("--allow-dirty")
    return subprocess.run(
        validation_command,
        cwd=REPO_ROOT,
        env=repository_environment(),
        check=False,
    )


def suite_environment_output(spec: dict[str, Any], suite_label: str) -> Path:
    """Return an ignored suite-preflight path that cannot dirty the source tree.

    Historical suite environment files are tracked publication artifacts. Updating
    one before the first benchmark would make every benchmark manifest report a
    dirty checkout even when only campaign evidence changed. Per-run environment
    files remain the authoritative companion evidence for the auditor.
    """
    return (
        REPO_ROOT / spec["output_root"] / f"environment__{suite_label}__preflight.json"
    )


def expand_runs(
    spec: dict[str, Any], selected: set[str] | None
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for case in spec["cases"]:
        if selected and case["suite"] not in selected:
            continue
        matrix = case.get("matrix", {})
        keys = list(matrix)
        products = itertools.product(*(matrix[key] for key in keys))
        for values in products:
            dimensions = dict(zip(keys, values))
            arguments = spec["defaults"] | case.get("args", {}) | dimensions
            labels = [case["suite"], case["name"]]
            labels.extend(f"{key}-{slug(value)}" for key, value in dimensions.items())
            run_id = "__".join(labels)
            output = REPO_ROOT / spec["output_root"] / f"{run_id}.json"
            planner_trace = output.with_name(output.stem + "__planner.json")
            console_log = output.with_name(output.stem + "__console.log")
            command = [sys.executable, str(BENCHMARK)]
            for key, value in arguments.items():
                append_argument(command, key, value)
            append_argument(command, "planner_trace", planner_trace)
            append_argument(command, "output", output)
            runs.append(
                {
                    "run_id": run_id,
                    "suite": case["suite"],
                    "name": case["name"],
                    "dimensions": dimensions,
                    "output": str(output),
                    "planner_trace": str(planner_trace),
                    "console_log": str(console_log),
                    "command": command,
                }
            )
    if spec.get("defer_tp4", False):
        # Keep the original Cartesian order while moving every TP=4 process
        # to the end. On the qualified V1/driver stack, TP=4 teardown can
        # invalidate CUDA visibility for a later process even after its own
        # result was written.
        def uses_tp4(run: dict[str, Any]) -> bool:
            command = run["command"]
            if "--tensor-parallel-size" not in command:
                return False
            index = command.index("--tensor-parallel-size")
            return int(command[index + 1]) == 4

        runs.sort(key=uses_tp4)
    return runs


def validate_sharding(
    runs: list[dict[str, Any]], shard_count: int, allow_performance: bool
) -> None:
    if shard_count == 1 or allow_performance:
        return
    timing_suites = sorted(
        {run["suite"] for run in runs if not run["suite"].startswith("correctness")}
    )
    if timing_suites:
        raise ValueError(
            "refusing to shard publication performance suites without an "
            f"interference study: {timing_suites}; pass "
            "--allow-performance-sharding only for qualified hardware"
        )


def main() -> None:
    args = parse_args()
    spec = json.loads(args.spec.read_text())
    selected = set(args.suite) if args.suite else None
    runs = expand_runs(spec, selected)
    if args.shard_count < 1:
        raise ValueError("--shard-count must be positive")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("--shard-index must be in [0, shard-count)")
    validate_sharding(runs, args.shard_count, args.allow_performance_sharding)
    runs = runs[args.shard_index :: args.shard_count]
    runs = runs[args.start : None if args.limit is None else args.start + args.limit]
    suite_label = "all" if selected is None else "__".join(sorted(selected))
    if args.shard_count > 1:
        suite_label += f"__shard-{args.shard_index}-of-{args.shard_count}"

    if args.execute:
        unresolved = sorted(
            argument for run in runs for argument in run["command"] if "${" in argument
        )
        if unresolved:
            raise ValueError(f"unresolved campaign environment values: {unresolved}")
        model_snapshots = {
            (
                run["command"][run["command"].index("--model") + 1],
                run["command"][run["command"].index("--revision") + 1],
            )
            for run in runs
        }
        if len(model_snapshots) != 1:
            raise ValueError(
                "one execution must use exactly one model snapshot; split suites"
            )
        model, revision = next(iter(model_snapshots))
        solver_backends = {
            run["command"][run["command"].index("--solver-backend") + 1] for run in runs
        }
        if len(solver_backends) != 1:
            raise ValueError(
                "one execution must use exactly one solver backend; split suites"
            )
        solver_backend = next(iter(solver_backends))
        suite_environment = suite_environment_output(spec, suite_label)
        validation = validate_environment(
            model,
            revision,
            suite_environment,
            solver_backend=solver_backend,
        )
        if validation.returncode != 0:
            sys.exit(validation.returncode)
    else:
        suite_environment = None

    records = []
    failed = False
    for index, run in enumerate(runs):
        output = Path(run["output"])
        record = run | {"ordinal": index, "status": "planned"}
        print(f"[{index + 1}/{len(runs)}] {shlex.join(run['command'])}", flush=True)
        if args.execute:
            if output.exists() and args.skip_existing:
                record["status"] = "skipped-existing"
            elif output.exists():
                raise FileExistsError(f"refusing to overwrite {output}")
            else:
                run_environment = output.with_name(output.stem + "__environment.json")
                record["environment"] = str(run_environment)
                validation = validate_environment(
                    model,
                    revision,
                    run_environment,
                    solver_backend=solver_backend,
                    allow_dirty=True,
                )
                if validation.returncode != 0:
                    record |= {
                        "status": "preflight-failed",
                        "returncode": validation.returncode,
                    }
                    records.append(record)
                    failed = True
                    break
                started = datetime.now(UTC).isoformat()
                console_log = Path(run["console_log"])
                with console_log.open("w") as log_file:
                    completed = subprocess.run(
                        run["command"],
                        cwd=REPO_ROOT,
                        env=repository_environment(),
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                    )
                record |= {
                    "status": "passed" if completed.returncode == 0 else "failed",
                    "returncode": completed.returncode,
                    "started_at_utc": started,
                    "finished_at_utc": datetime.now(UTC).isoformat(),
                }
                if completed.returncode != 0:
                    tail = console_log.read_text(errors="replace").splitlines()[-120:]
                    print(
                        "\n".join([f"--- failure tail: {console_log} ---", *tail]),
                        file=sys.stderr,
                        flush=True,
                    )
                    records.append(record)
                    failed = True
                    break
        records.append(record)

    index_output = args.index_output or (
        REPO_ROOT / spec["output_root"] / f"campaign-index__{suite_label}.json"
    )
    payload = {
        "schema_version": 1,
        "spec": str(args.spec),
        "execute": args.execute,
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "allow_performance_sharding": args.allow_performance_sharding,
        "suite_environment": (
            str(suite_environment) if suite_environment is not None else None
        ),
        "records": records,
    }
    if args.execute or args.index_output:
        index_output.parent.mkdir(parents=True, exist_ok=True)
        index_output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
