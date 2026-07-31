# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate Stage 1 raw results and produce calibration/statistical summaries."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

METRICS = (
    "elapsed_s",
    "output_token_throughput",
    "mean_itl_ms",
    "p95_itl_ms",
    "p99_itl_ms",
    "max_itl_ms",
    "token_interval_slo_attainment",
    "request_tbt_slo_attainment",
    "request_tpot_slo_attainment",
)
NESTED_METRICS = {
    "median_ttft_ms": ("ttft_ms", "median"),
    "p95_ttft_ms": ("ttft_ms", "p95"),
    "median_e2e_ms": ("e2e_ms", "median"),
    "p95_e2e_ms": ("e2e_ms", "p95"),
}
IGNORED_CONFIG = {"output", "planner_trace", "seed"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser.parse_args()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_median_ci(
    values: list[float], samples: int, seed: int = 0
) -> list[float]:
    if len(values) == 1:
        return [values[0], values[0]]
    rng = random.Random(seed)
    medians = [
        statistics.median(rng.choices(values, k=len(values))) for _ in range(samples)
    ]
    return [percentile(medians, 0.025), percentile(medians, 0.975)]


def describe(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    return {
        "count": len(values),
        "median": statistics.median(values),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
        "sum": sum(values),
    }


def summarize_planner_trace(path: Path) -> dict[str, Any]:
    trace = json.loads(path.read_text())
    events = trace["events"]
    solve_events = [
        event
        for event in events
        if event.get("event") == "solve" and event.get("status") == "ok"
    ]
    solves = [float(event["duration_ms"]) for event in solve_events]
    backend_outcomes: defaultdict[str, int] = defaultdict(int)
    attempt_outcomes: defaultdict[str, int] = defaultdict(int)
    for event in solve_events:
        backend = event.get("solver_backend")
        status = event.get("solver_status")
        if backend is not None or status is not None:
            backend_outcomes[f"{backend}:{status}"] += 1
        for attempt in event.get("solver_attempts", []):
            if isinstance(attempt, list) and len(attempt) == 2:
                attempt_outcomes[f"{attempt[0]}:{attempt[1]}"] += 1
    waits = [
        float(event["wait_ms"]) for event in events if event.get("event") == "consume"
    ]
    submitted = {
        int(event["target_step"]): int(event["monotonic_ns"])
        for event in events
        if event.get("event") == "submit"
    }
    end_to_end = []
    for event in events:
        if event.get("event") not in ("consume", "stale"):
            continue
        started = submitted.get(int(event["target_step"]))
        if started is not None:
            end_to_end.append((int(event["monotonic_ns"]) - started) / 1_000_000)
    counts = {
        name: sum(event.get("event") == name for event in events)
        for name in ("submit", "solve", "consume", "stale", "error")
    }
    return {
        "path": str(path),
        "planning_policy": trace.get("planning_policy"),
        "configured_solver_backend": trace.get("configured_solver_backend"),
        "solver_runtime_versions": trace.get("solver_runtime_versions", {}),
        "solver_backend_outcomes": dict(sorted(backend_outcomes.items())),
        "solver_attempt_outcomes": dict(sorted(attempt_outcomes.items())),
        "async_planning": trace.get("async_planning"),
        "event_counts": counts,
        "blocked_consumes": sum(
            event.get("event") == "consume" and event.get("blocked") is True
            for event in events
        ),
        "solve_ms": describe(solves),
        "scheduler_wait_ms": describe(waits),
        "submit_to_terminal_ms": describe(end_to_end),
    }


def treatment_key(result: dict[str, Any]) -> str:
    config = {
        key: value
        for key, value in result["config"].items()
        if key not in IGNORED_CONFIG
    }
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def fit_resident_profile(results: list[dict[str, Any]]) -> dict[str, float] | None:
    points: list[tuple[float, float]] = []
    for result in results:
        config = result.get("config", {})
        if config.get("mode") != "baseline" or config.get("trace_file") is not None:
            continue
        if config.get("num_prompts") != 1 or not result.get("stream_token_trace"):
            continue
        for request in result["requests"]:
            prompt = request["prompt_tokens"]
            points.extend(
                (prompt + index + 1, interval / 1000)
                for index, interval in enumerate(request["inter_token_ms"])
            )
    if len(points) < 2:
        return None
    mean_x = statistics.mean(point[0] for point in points)
    mean_y = statistics.mean(point[1] for point in points)
    denominator = sum((x - mean_x) ** 2 for x, _ in points)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / denominator
    intercept = mean_y - slope * mean_x
    residual = sum((y - (slope * x + intercept)) ** 2 for x, y in points)
    total = sum((y - mean_y) ** 2 for _, y in points)
    return {
        "a_seconds_per_token": slope,
        "b_seconds": intercept,
        "r_squared": 1 - residual / total if total else 1.0,
        "observations": len(points),
    }


def fit_resident_profiles(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        config = result.get("config", {})
        manifest = result.get("manifest", {})
        identity = {
            "model": manifest.get("model", result.get("model")),
            "model_revision": manifest.get("model_revision"),
            "tensor_parallel_size": config.get("tensor_parallel_size"),
            "vllm_kv_cache_gb": config.get("vllm_kv_cache_gb"),
        }
        grouped[json.dumps(identity, sort_keys=True)].append(result)
    profiles = []
    for key, repetitions in sorted(grouped.items()):
        profile = fit_resident_profile(repetitions)
        if profile is not None:
            profiles.append(json.loads(key) | profile)
    return profiles


def summarize_metrics(
    repetitions: list[dict[str, Any]], bootstrap_samples: int
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    sources = {metric: (metric, None) for metric in METRICS} | NESTED_METRICS
    for metric, (parent, child) in sources.items():
        values = []
        for result in repetitions:
            value = result.get(parent)
            if child is not None:
                if not isinstance(value, dict):
                    continue
                value = value.get(child)
            if value is not None:
                values.append(float(value))
        if values:
            metrics[metric] = {
                "values": values,
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
                "median_bootstrap_95ci": bootstrap_median_ci(values, bootstrap_samples),
            }
    return metrics


def main() -> None:
    args = parse_args()
    results = []
    invalid = []
    for path in sorted(args.input.rglob("*.json")):
        try:
            result = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as error:
            invalid.append({"path": str(path), "error": str(error)})
            continue
        if (
            "config" not in result
            or "manifest" not in result
            or "requests" not in result
        ):
            continue
        result["_path"] = str(path)
        results.append(result)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        groups[treatment_key(result)].append(result)

    summaries = []
    for key, repetitions in sorted(groups.items()):
        config = json.loads(key)
        metrics = summarize_metrics(repetitions, args.bootstrap_samples)
        summaries.append(
            {
                "config": config,
                "repetitions": len(repetitions),
                "paths": [result["_path"] for result in repetitions],
                "git_commits": sorted(
                    {result["manifest"].get("git_commit") for result in repetitions}
                ),
                "all_manifests_clean": all(
                    result["manifest"].get("git_dirty") is False
                    and result["manifest"].get("git_untracked_count") == 0
                    for result in repetitions
                ),
                "metrics": metrics,
            }
        )

    payload = {
        "schema_version": 1,
        "raw_result_count": len(results),
        "invalid_files": invalid,
        "resident_slo_profiles": fit_resident_profiles(results),
        "planner_traces": [
            summarize_planner_trace(path)
            for path in sorted(args.input.rglob("*__planner.json"))
        ],
        "treatments": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
