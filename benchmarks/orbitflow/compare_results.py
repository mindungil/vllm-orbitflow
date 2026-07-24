# SPDX-License-Identifier: Apache-2.0
"""Compare paired OrbitFlow long-context benchmark results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [json.loads(path.read_text()) for path in args.results]
    baseline = next((row for row in rows if row["mode"] == "baseline"), None)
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
        if baseline is not None:
            item["throughput_vs_baseline"] = (
                row["output_token_throughput"]
                / baseline["output_token_throughput"]
            )
            item["outputs_matching_baseline"] = sum(
                request["output_sha256"]
                == baseline["requests"][index]["output_sha256"]
                for index, request in enumerate(row["requests"])
            )
            item["outputs_total"] = len(row["requests"])
        comparison.append(item)
    modes = {row["mode"]: row for row in rows}
    if "request-wise" in modes and "uniform" in modes:
        request_wise = modes["request-wise"]
        uniform = modes["uniform"]
        ablation = {
            "request_wise_throughput_gain": (
                request_wise["output_token_throughput"]
                / uniform["output_token_throughput"]
                - 1
            ),
            "request_wise_tbt_reduction": (
                1
                - request_wise["mean_tbt_ms"]["median"]
                / uniform["mean_tbt_ms"]["median"]
            ),
        }
    else:
        ablation = None
    print(
        "[ORBITFLOW-COMPARISON] "
        + json.dumps({"results": comparison, "ablation": ablation}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
