# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a versioned OrbitFlow resident SLO profile from calibration results."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

# Support the documented direct script invocation from any working directory.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.orbitflow.summarize_stage1_results import (  # noqa: E402
    fit_resident_profile,
)


def parse_csv_ints(value: str) -> list[int]:
    values = [int(item) for item in value.split(",") if item]
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError(
            "expected a non-empty comma-separated list of unique integers"
        )
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--result-prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--expected-prompt-lengths", type=parse_csv_ints, required=True)
    parser.add_argument("--expected-seeds", type=parse_csv_ints, required=True)
    parser.add_argument("--minimum-r-squared", type=float, default=0.90)
    return parser.parse_args()


def load_calibration_results(
    root: Path, prefix: str
) -> list[tuple[Path, dict[str, Any]]]:
    selected: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(root.rglob(f"{prefix}*.json")):
        try:
            result = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if all(key in result for key in ("config", "manifest", "requests")):
            selected.append((path, result))
    return selected


def only_value(values: set[Any], label: str) -> Any:
    if len(values) != 1:
        raise ValueError(f"calibration results disagree on {label}: {values}")
    return next(iter(values))


def normalized_number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else float(value)


def build_profile(
    sources: list[tuple[Path, dict[str, Any]]],
    *,
    profile_id: str,
    expected_count: int,
    expected_prompt_lengths: list[int],
    expected_seeds: list[int],
    minimum_r_squared: float,
) -> dict[str, Any]:
    if len(sources) != expected_count:
        raise ValueError(
            f"expected {expected_count} calibration results, found {len(sources)}"
        )

    results = [result for _, result in sources]
    for path, result in sources:
        config = result["config"]
        manifest = result["manifest"]
        if config.get("mode") != "baseline" or config.get("trace_file") is not None:
            raise ValueError(f"not a resident baseline calibration: {path}")
        if config.get("num_prompts") != 1 or not result.get("stream_token_trace"):
            raise ValueError(f"invalid resident calibration shape: {path}")
        if manifest.get("git_dirty") is not False:
            raise ValueError(f"dirty calibration manifest: {path}")
        if manifest.get("git_untracked_count") != 0:
            raise ValueError(f"untracked files in calibration manifest: {path}")
        if len(result["requests"]) != 1:
            raise ValueError(f"expected one completed request: {path}")
        request = result["requests"][0]
        if int(request.get("output_tokens", -1)) != int(config["output_len"]):
            raise ValueError(f"incomplete calibration output: {path}")
        if len(request.get("inter_token_ms", [])) != int(config["output_len"]) - 1:
            raise ValueError(f"incomplete inter-token trace: {path}")
        if config.get("model") != manifest.get("model"):
            raise ValueError(f"manifest/config model mismatch: {path}")
        if config.get("revision") != manifest.get("model_revision"):
            raise ValueError(f"manifest/config revision mismatch: {path}")

    model = only_value({result["manifest"].get("model") for result in results}, "model")
    revision = only_value(
        {result["manifest"].get("model_revision") for result in results},
        "model revision",
    )
    commit = only_value(
        {result["manifest"].get("git_commit") for result in results},
        "git commit",
    )
    tensor_parallel_size = only_value(
        {int(result["config"]["tensor_parallel_size"]) for result in results},
        "tensor parallel size",
    )
    kv_cache_gb = only_value(
        {float(result["config"]["vllm_kv_cache_gb"]) for result in results},
        "KV cache budget",
    )
    output_length = only_value(
        {int(result["config"]["output_len"]) for result in results},
        "output length",
    )
    gpu_names = only_value(
        {tuple(result["manifest"].get("gpu_names", [])) for result in results},
        "visible GPU names",
    )
    if not gpu_names or len(set(gpu_names)) != 1:
        raise ValueError(f"expected one homogeneous GPU architecture: {gpu_names}")
    source_names = [path.name for path, _ in sources]
    if len(source_names) != len(set(source_names)):
        raise ValueError("calibration result basenames must be unique")

    observed_pairs = {
        (
            int(result["requests"][0]["prompt_tokens"]),
            int(result["manifest"]["seed"]),
        )
        for result in results
    }
    expected_pairs = {
        (prompt_length, seed)
        for prompt_length in expected_prompt_lengths
        for seed in expected_seeds
    }
    if observed_pairs != expected_pairs:
        raise ValueError(
            "calibration prompt/seed coverage mismatch: "
            f"missing={sorted(expected_pairs - observed_pairs)}, "
            f"unexpected={sorted(observed_pairs - expected_pairs)}"
        )

    fit = fit_resident_profile(results)
    if fit is None:
        raise ValueError("not enough token observations to fit a profile")
    if fit["r_squared"] < minimum_r_squared:
        raise ValueError(
            f"profile R-squared {fit['r_squared']} is below {minimum_r_squared}"
        )
    if fit["a_seconds_per_token"] <= 0 or fit["b_seconds"] <= 0:
        raise ValueError(f"profile coefficients must be positive: {fit}")

    return {
        "schema_version": 1,
        "profile_id": profile_id,
        **fit,
        "fit_target": "inter_token_seconds",
        "fit_predictor": "prompt_tokens_plus_generated_token_index",
        "model": model,
        "model_revision": revision,
        "vllm_git_commit": commit,
        "tensor_parallel_size": tensor_parallel_size,
        "vllm_kv_cache_gb": normalized_number(kv_cache_gb),
        "gpu": gpu_names[0],
        "prompt_lengths": sorted(expected_prompt_lengths),
        "output_length": output_length,
        "seeds": sorted(expected_seeds),
        "source_result_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path, _ in sources
        },
    }


def main() -> None:
    args = parse_args()
    if args.expected_count <= 0:
        raise ValueError("--expected-count must be positive")
    if not 0 <= args.minimum_r_squared <= 1:
        raise ValueError("--minimum-r-squared must be between zero and one")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    sources = load_calibration_results(args.input, args.result_prefix)
    profile = build_profile(
        sources,
        profile_id=args.profile_id,
        expected_count=args.expected_count,
        expected_prompt_lengths=args.expected_prompt_lengths,
        expected_seeds=args.expected_seeds,
        minimum_r_squared=args.minimum_r_squared,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
