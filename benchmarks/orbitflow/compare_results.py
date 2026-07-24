# SPDX-License-Identifier: Apache-2.0
"""Compare paired OrbitFlow long-context benchmark results."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [json.loads(path.read_text()) for path in args.results]
    by_mode = defaultdict(list)
    for row in rows:
        by_mode[row["mode"]].append(row)
    baselines = by_mode.get("baseline", [])
    baseline = baselines[0] if baselines else None
    baseline_throughput = (
        statistics.median(
            row["output_token_throughput"] for row in baselines
        )
        if baselines
        else None
    )
    comparison = []
    for row in rows:
        item = {
            "mode": row["mode"],
            "elapsed_s": row["elapsed_s"],
            "output_token_throughput": row["output_token_throughput"],
            "median_ttft_ms": row["ttft_ms"]["median"],
            "median_tbt_ms": row["mean_tbt_ms"]["median"],
            "tbt_slo_violations": row["tbt_slo_violations"],
        }
        if baseline is not None and baseline_throughput is not None:
            item["throughput_vs_baseline"] = (
                row["output_token_throughput"]
                / baseline_throughput
            )
            item["outputs_matching_baseline"] = sum(
                request["output_sha256"]
                == baseline["requests"][index]["output_sha256"]
                for index, request in enumerate(row["requests"])
            )
            item["outputs_total"] = len(row["requests"])
        comparison.append(item)
    aggregates = {
        mode: {
            "repetitions": len(group),
            "median_output_token_throughput": statistics.median(
                row["output_token_throughput"] for row in group
            ),
            "median_ttft_ms": statistics.median(
                row["ttft_ms"]["median"] for row in group
            ),
            "median_tbt_ms": statistics.median(
                row["mean_tbt_ms"]["median"] for row in group
            ),
            "median_p95_tbt_ms": statistics.median(
                row["mean_tbt_ms"]["p95"] for row in group
            ),
            "total_tbt_slo_violations": sum(
                row["tbt_slo_violations"] for row in group
            ),
        }
        for mode, group in sorted(by_mode.items())
    }
    if "request-wise" in aggregates and "uniform" in aggregates:
        request_wise = aggregates["request-wise"]
        uniform = aggregates["uniform"]
        ablation = {
            "request_wise_throughput_gain": (
                request_wise["median_output_token_throughput"]
                / uniform["median_output_token_throughput"]
                - 1
            ),
            "request_wise_tbt_reduction": (
                1
                - request_wise["median_tbt_ms"]
                / uniform["median_tbt_ms"]
            ),
            "request_wise_p95_tbt_reduction": (
                1
                - request_wise["median_p95_tbt_ms"]
                / uniform["median_p95_tbt_ms"]
            ),
        }
    else:
        ablation = None
    print(
        "[ORBITFLOW-COMPARISON] "
        + json.dumps(
            {
                "results": comparison,
                "aggregates": aggregates,
                "ablation": ablation,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
