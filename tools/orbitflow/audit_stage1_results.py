# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audit declared OrbitFlow Stage 1 runs against their raw result artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# Make the documented `python tools/orbitflow/audit_stage1_results.py` form work
# even though Python initially places only tools/orbitflow on sys.path.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.orbitflow.run_stage1_campaign import (  # noqa: E402
    REPO_ROOT,
    expand_runs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", action="append", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_input(path_value: str | None) -> Path | None:
    if path_value is None:
        return None
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def command_repository_root(command: list[str]) -> Path | None:
    if len(command) < 2:
        return None
    benchmark = Path(command[1])
    suffix = Path("benchmarks/orbitflow/benchmark_long_context.py")
    if not benchmark.is_absolute() or tuple(benchmark.parts[-len(suffix.parts) :]) != (
        suffix.parts
    ):
        return None
    return benchmark.parents[2]


def normalized_command(command: list[str]) -> list[str]:
    root = command_repository_root(command)
    if root is None:
        return command
    normalized = []
    for index, argument in enumerate(command):
        path = Path(argument)
        if index == 0 and path.name.startswith("python"):
            normalized.append("$PYTHON")
            continue
        if path.is_absolute():
            try:
                relative = path.relative_to(root)
            except ValueError:
                pass
            else:
                normalized.append(f"$REPO_ROOT/{relative}")
                continue
        normalized.append(argument)
    return normalized


def audit_planner_trace(
    path: Path,
    expected_policy: str,
    expected_solver_backend: str,
    *,
    require_pause_transaction: bool = False,
) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"missing planner trace: {path}"]
    try:
        trace = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as error:
        return [f"invalid planner trace {path}: {error}"]
    events = trace.get("events")
    if not isinstance(events, list) or not events:
        return [f"planner trace has no events: {path}"]
    if trace.get("planning_policy") != expected_policy:
        errors.append(
            "planner trace policy differs from result config: "
            f"{trace.get('planning_policy')} != {expected_policy}"
        )
    configured_backend = trace.get("configured_solver_backend")
    if expected_solver_backend != "auto" and configured_backend != (
        expected_solver_backend
    ):
        errors.append(
            "planner trace configured solver differs from result config: "
            f"{configured_backend} != {expected_solver_backend}"
        )
    event_errors = [event for event in events if event.get("event") == "error"]
    solves = [event for event in events if event.get("event") == "solve"]
    failed_solves = [event for event in solves if event.get("status") != "ok"]
    if not solves:
        errors.append("planner trace contains no solve events")
    if event_errors:
        errors.append(f"planner trace contains {len(event_errors)} error events")
    if failed_solves:
        errors.append(f"planner trace contains {len(failed_solves)} failed solves")
    if require_pause_transaction:
        transactions: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for event in events:
            request_id = event.get("request_id")
            generation = event.get("generation")
            if request_id is None or not isinstance(generation, int):
                continue
            transactions.setdefault((request_id, generation), []).append(event)
        expected_sequence = [
            "pause_requested",
            "deposit_complete",
            "blocks_freed",
            "restore_requested",
            "restore_allocated",
            "resumed",
        ]
        completed = []
        for key, transaction_events in transactions.items():
            names = [event.get("event") for event in transaction_events]
            cursor = 0
            for name in names:
                if (
                    cursor < len(expected_sequence)
                    and name == expected_sequence[cursor]
                ):
                    cursor += 1
            freed = [
                int(event.get("gpu_blocks_freed", 0))
                for event in transaction_events
                if event.get("event") == "blocks_freed"
            ]
            by_name = {
                event.get("event"): event
                for event in transaction_events
                if event.get("event") in expected_sequence
            }
            token_values = [
                by_name[name].get("num_computed_tokens")
                for name in expected_sequence[:-1]
                if name in by_name
            ]
            resumed_tokens = by_name.get("resumed", {}).get("num_computed_tokens")
            token_state_preserved = (
                len(token_values) == len(expected_sequence) - 1
                and all(isinstance(value, int) for value in token_values)
                and len(set(token_values)) == 1
                and by_name.get("restore_allocated", {}).get(
                    "pause_num_computed_tokens"
                )
                == token_values[0]
                and by_name.get("resumed", {}).get("resume_start_num_computed_tokens")
                == token_values[0]
                and isinstance(resumed_tokens, int)
                and resumed_tokens >= token_values[0]
            )
            deposit = by_name.get("deposit_complete", {})
            tp_barrier_proven = (
                isinstance(deposit.get("tp_world_size"), int)
                and deposit.get("tp_world_size", 0) > 0
                and deposit.get("tp_ack_count") == deposit.get("tp_world_size")
            )
            expected_d2h_bytes = deposit.get("expected_d2h_bytes")
            full_deposit_accounted = (
                isinstance(expected_d2h_bytes, int)
                and expected_d2h_bytes > 0
                and by_name.get("pause_requested", {}).get("expected_d2h_bytes")
                == expected_d2h_bytes
            )
            allocated = by_name.get("restore_allocated", {}).get("gpu_blocks_allocated")
            staging_release = by_name.get("blocks_freed", {}).get(
                "staging_assignments_released"
            )
            if (
                cursor == len(expected_sequence)
                and any(value > 0 for value in freed)
                and isinstance(allocated, int)
                and allocated > 0
                and isinstance(staging_release, int)
                and staging_release >= 0
                and token_state_preserved
                and tp_barrier_proven
                and full_deposit_accounted
            ):
                completed.append(key)
        if not completed:
            errors.append(
                "planner trace contains no complete pause/deposit/free/restore-"
                "allocation/resume transaction proving positive freed/restored GPU "
                "blocks, staging release accounting, unchanged computed-token state, "
                "full-deposit byte accounting, and an all-rank TP deposit barrier"
            )
    if expected_policy in {"orbitflow", "slo_aware"} and (
        expected_solver_backend != "auto"
    ):
        missing_provenance = [
            event for event in solves if not event.get("solver_attempts")
        ]
        if missing_provenance:
            errors.append(
                "planner trace contains "
                f"{len(missing_provenance)} solves without backend provenance"
            )
        attempts_by_solve = [
            [
                attempt
                for attempt in event.get("solver_attempts", [])
                if isinstance(attempt, list) and len(attempt) == 2
            ]
            for event in solves
        ]
        attempts = [attempt for group in attempts_by_solve for attempt in group]
        attempted_backends = {attempt[0] for attempt in attempts}
        if expected_solver_backend not in attempted_backends:
            errors.append(
                "planner trace never attempted configured solver backend: "
                f"{expected_solver_backend}"
            )
        unexpected = attempted_backends.intersection(
            {"gurobi", "highs", "search"} - {expected_solver_backend}
        )
        if unexpected:
            errors.append(
                "planner trace used unexpected optimization backends: "
                f"{sorted(unexpected)}"
            )
        proven_infeasible_status = {
            "gurobi": "infeasible",
            "highs": "highs_status_2",
        }.get(expected_solver_backend)
        accepted_statuses = {"optimal"}
        if proven_infeasible_status is not None:
            accepted_statuses.add(proven_infeasible_status)
        failed_backend_attempts = [
            attempt
            for attempt in attempts
            if attempt[0] == expected_solver_backend
            and attempt[1] not in accepted_statuses
        ]
        if failed_backend_attempts:
            errors.append(
                "configured solver backend had "
                f"{len(failed_backend_attempts)} non-optimal/error attempts"
            )
        invalid_final_backends = []
        for event, event_attempts in zip(solves, attempts_by_solve, strict=True):
            final_backend = event.get("solver_backend")
            if (
                final_backend == "no_op"
                and event.get("solver_status") == "empty_batch"
                and event_attempts == [["no_op", "empty_batch"]]
            ):
                # The controller records terminal empty-batch planning as an
                # explicit no-op rather than falsely attributing it to a MILP
                # backend that was never called.
                continue
            if (
                final_backend == expected_solver_backend
                and event.get("solver_status") == "optimal"
            ):
                continue
            if final_backend == "capacity_fallback" and len(event_attempts) >= 2:
                prior, fallback = event_attempts[-2:]
                if (
                    prior == [expected_solver_backend, proven_infeasible_status]
                    and fallback[0] == "capacity_fallback"
                ):
                    # The MILP proved the final runnable set SLO/capacity
                    # infeasible.  OrbitFlow's final-request liveness fallback
                    # is a policy outcome, not a missing solver execution.
                    continue
            invalid_final_backends.append(final_backend)
        if invalid_final_backends:
            errors.append(
                "planner trace contains solves not resolved by the configured "
                f"backend: {invalid_final_backends}"
            )
    return errors


def audit_result(run: dict[str, Any], result: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    required = {"config", "manifest", "requests", "generated_tokens"}
    missing_fields = sorted(required - result.keys())
    if missing_fields:
        return [f"missing result fields: {missing_fields}"]

    config = result["config"]
    manifest = result["manifest"]
    requests = result["requests"]
    if manifest.get("git_dirty") is not False:
        errors.append("manifest is dirty")
    if manifest.get("git_untracked_count") != 0:
        errors.append("manifest records untracked files")
    if not manifest.get("git_commit"):
        errors.append("manifest has no git commit")
    manifest_command = manifest.get("command")
    if not isinstance(manifest_command, list) or normalized_command(
        manifest_command
    ) != normalized_command(run["command"]):
        errors.append("manifest command differs from declared command")

    def command_value(flag: str) -> str | None:
        command = run["command"]
        return command[command.index(flag) + 1] if flag in command else None

    if manifest.get("model") != command_value("--model"):
        errors.append("manifest model differs from declared model")
    if manifest.get("model_revision") != command_value("--revision"):
        errors.append("manifest revision differs from declared revision")
    expected_seed = command_value("--seed")
    if expected_seed is not None and manifest.get("seed") != int(expected_seed):
        errors.append("manifest seed differs from declared seed")

    expected_requests = int(config.get("num_prompts", -1))
    if len(requests) != expected_requests:
        errors.append(f"request count {len(requests)} differs from {expected_requests}")
    request_ids = [request.get("request_id") for request in requests]
    if len(request_ids) != len(set(request_ids)):
        errors.append("request IDs are not unique")
    generated_tokens = sum(int(request.get("output_tokens", 0)) for request in requests)
    if int(result["generated_tokens"]) != generated_tokens:
        errors.append("top-level generated token count is inconsistent")
    if generated_tokens <= 0:
        errors.append("result generated no tokens")
    if result.get("stream_token_trace"):
        incomplete = [
            request.get("request_id")
            for request in requests
            if len(request.get("inter_token_ms", []))
            != max(int(request.get("output_tokens", 0)) - 1, 0)
        ]
        if incomplete:
            errors.append(f"incomplete inter-token traces: {incomplete}")

    for config_key, manifest_key in (
        ("trace_file", "trace_sha256"),
        ("slo_profile_file", "slo_profile_sha256"),
    ):
        input_path = resolve_input(config.get(config_key))
        if input_path is None:
            if manifest.get(manifest_key) is not None:
                errors.append(f"unexpected {manifest_key}")
            continue
        if not input_path.exists():
            errors.append(f"missing declared input: {input_path}")
        elif manifest.get(manifest_key) != sha256(input_path):
            errors.append(f"{manifest_key} differs from current input")

    if config.get("effective_planning_policy") is not None:
        errors.extend(
            audit_planner_trace(
                Path(run["planner_trace"]),
                config["effective_planning_policy"],
                config.get("solver_backend", "auto"),
                require_pause_transaction=run.get("name") == "pause-transaction",
            )
        )
    if run.get("name") == "orbitflow-validated" and not config.get(
        "validate_transfers"
    ):
        errors.append("OrbitFlow correctness run did not validate KV transfers")
    return errors


def audit_companion_artifacts(run: dict[str, Any]) -> list[str]:
    if run["suite"].startswith("calibration"):
        return []
    errors: list[str] = []
    output = Path(run["output"])
    environment = output.with_name(output.stem + "__environment.json")
    console = Path(run["console_log"])
    if not environment.exists():
        errors.append(f"missing per-run environment: {environment}")
    else:
        try:
            payload = json.loads(environment.read_text())
        except (json.JSONDecodeError, OSError) as error:
            errors.append(f"invalid per-run environment {environment}: {error}")
        else:
            if payload.get("passed") is not True:
                errors.append(f"per-run environment did not pass: {environment}")
    if not console.exists():
        errors.append(f"missing console log: {console}")
    return errors


def audit_correctness_pair(
    treatment: dict[str, Any], control: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    if treatment.get("manifest", {}).get("git_commit") != control.get(
        "manifest", {}
    ).get("git_commit"):
        errors.append("correctness treatment and control use different commits")
    if treatment.get("generated_tokens") != control.get("generated_tokens"):
        errors.append("correctness treatment and control generated-token counts differ")
    treatment_requests = treatment.get("requests", [])
    control_requests = control.get("requests", [])
    if len(treatment_requests) != len(control_requests):
        errors.append("correctness treatment and control request counts differ")
        return errors
    for index, (actual, expected) in enumerate(
        zip(treatment_requests, control_requests, strict=True)
    ):
        for field in ("request_id", "prompt_tokens", "output_tokens"):
            if actual.get(field) != expected.get(field):
                errors.append(f"correctness request {index} differs in {field}")
        if actual.get("output_token_ids") != expected.get("output_token_ids"):
            errors.append(
                f"correctness request {index} output tokens differ from control"
            )
    return errors


def main() -> None:
    args = parse_args()
    specs = args.spec or [
        REPO_ROOT / "benchmarks/orbitflow/stage1_campaign.json",
        REPO_ROOT / "benchmarks/orbitflow/stage1_70b_campaign.json",
    ]
    records: list[dict[str, Any]] = []
    results_by_run_id: dict[str, dict[str, Any]] = {}
    seen_outputs: set[str] = set()
    for spec_path in specs:
        spec = json.loads(spec_path.read_text())
        for run in expand_runs(spec, None):
            output = Path(run["output"])
            if str(output) in seen_outputs:
                raise ValueError(f"duplicate declared output: {output}")
            seen_outputs.add(str(output))
            record = {
                "spec": portable_path(spec_path),
                "run_id": run["run_id"],
                "output": portable_path(output),
            }
            if not output.exists():
                records.append(record | {"status": "missing", "errors": []})
                continue
            try:
                result = json.loads(output.read_text())
            except (json.JSONDecodeError, OSError) as error:
                records.append(record | {"status": "invalid", "errors": [str(error)]})
                continue
            errors = audit_result(run, result)
            errors.extend(audit_companion_artifacts(run))
            results_by_run_id[run["run_id"]] = result
            records.append(
                record
                | {
                    "status": "valid" if not errors else "invalid",
                    "errors": errors,
                    "git_commit": result.get("manifest", {}).get("git_commit"),
                }
            )

    records_by_run_id = {record["run_id"]: record for record in records}
    # Forced pause uses a batch-shape-matched control, so exact greedy tokens
    # are required. The broader stock-vs-OrbitFlow correctness pair exercises
    # different admission/batch shapes; there, bitwise D2H/H2D validation is
    # the relevant invariant and exact greedy continuation is not.
    for treatment_name, control_name in (("pause-transaction", "pause-stock-control"),):
        for run_id, treatment in tuple(results_by_run_id.items()):
            marker = f"__{treatment_name}__"
            if marker not in run_id:
                continue
            control_id = run_id.replace(marker, f"__{control_name}__", 1)
            record = records_by_run_id[run_id]
            control = results_by_run_id.get(control_id)
            if control is None:
                record["status"] = "invalid"
                record["errors"].append(
                    f"missing correctness control result: {control_id}"
                )
                continue
            pair_errors = audit_correctness_pair(treatment, control)
            if pair_errors:
                record["status"] = "invalid"
                record["errors"].extend(pair_errors)

    counts = {
        status: sum(record["status"] == status for record in records)
        for status in ("valid", "invalid", "missing")
    }
    payload = {
        "schema_version": 1,
        "specs": [portable_path(path) for path in specs],
        "expected_count": len(records),
        "counts": counts,
        "complete": counts["invalid"] == 0 and counts["missing"] == 0,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if counts["invalid"] or (counts["missing"] and not args.allow_incomplete):
        sys.exit(1)


if __name__ == "__main__":
    main()
