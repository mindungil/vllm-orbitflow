# SPDX-License-Identifier: Apache-2.0
"""Reproducible long-context benchmark for OrbitFlow V1."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.inputs import TokensPrompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--mode",
        choices=("baseline", "request-wise", "uniform"),
        required=True,
    )
    parser.add_argument("--prompt-lengths", default="8192,16384,32768")
    parser.add_argument(
        "--prompt-pattern",
        choices=("varied", "repeated"),
        default="varied",
        help="Use deterministic varied token IDs or one repeated token.",
    )
    parser.add_argument("--num-prompts", type=int, default=6)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--cpu-cache-gb", type=float, default=64)
    parser.add_argument("--gpu-capacity-gb", type=float)
    parser.add_argument("--num-resident-layers", type=int, default=16)
    parser.add_argument("--num-staging-banks", type=int, default=3)
    parser.add_argument("--num-staging-blocks", type=int)
    parser.add_argument("--prefetch-distance", type=int, default=2)
    parser.add_argument("--tbt-slo-ms", type=float, default=100)
    parser.add_argument(
        "--request-tbt-slos",
        help="Comma-separated per-request TBT SLOs, cycled by request index.",
    )
    parser.add_argument("--max-slo-violations", type=int, default=0)
    parser.add_argument(
        "--solver-backend",
        choices=("auto", "gurobi", "search"),
        default="auto",
    )
    parser.add_argument("--solver-timeout-ms", type=int, default=100)
    parser.add_argument("--min-replan-interval-steps", type=int, default=16)
    parser.add_argument(
        "--min-migration-remaining-tokens", type=int, default=32
    )
    parser.add_argument("--validate-transfers", action="store_true")
    parser.add_argument("--disable-transfer-coalescing", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )


def request_tbt_slos(args: argparse.Namespace) -> list[float]:
    values = (
        [float(value) for value in args.request_tbt_slos.split(",")]
        if args.request_tbt_slos
        else [args.tbt_slo_ms]
    )
    if not values or min(values) <= 0:
        raise ValueError("request TBT SLOs must be positive")
    return values


def connector_config(args: argparse.Namespace) -> KVTransferConfig | None:
    if args.mode == "baseline":
        return None
    extra: dict[str, Any] = {
        "cpu_cache_bytes": int(args.cpu_cache_gb * (1 << 30)),
        "num_resident_layers": args.num_resident_layers,
        "num_staging_banks": args.num_staging_banks,
        "prefetch_distance": args.prefetch_distance,
        "tbt_slo_ms": args.tbt_slo_ms,
        "max_slo_violations": args.max_slo_violations,
        "solver_backend": args.solver_backend,
        "solver_timeout_ms": args.solver_timeout_ms,
        "min_replan_interval_steps": args.min_replan_interval_steps,
        "min_migration_remaining_tokens": (
            args.min_migration_remaining_tokens
        ),
        "uniform_prefetch_distance": args.mode == "uniform",
        "validate_transfers": args.validate_transfers,
        "coalesce_transfers": not args.disable_transfer_coalescing,
    }
    if args.gpu_capacity_gb is not None:
        extra["gpu_capacity_bytes"] = int(args.gpu_capacity_gb * (1 << 30))
    if args.num_staging_blocks is not None:
        extra["num_staging_blocks"] = args.num_staging_blocks
    return KVTransferConfig(
        kv_connector="OrbitFlowConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
    )


def build_prompts(
    tokenizer: Any,
    lengths: list[int],
    num_prompts: int,
    seed: int,
    pattern: str,
) -> list[TokensPrompt]:
    bos = tokenizer.bos_token_id
    repeated_token = tokenizer.encode(
        " context", add_special_tokens=False
    )[0]
    special_ids = set(tokenizer.all_special_ids)
    vocab_size = tokenizer.vocab_size
    prompts = []
    for index in range(num_prompts):
        length = lengths[index % len(lengths)]
        prefix = [] if bos is None else [bos]
        if pattern == "repeated":
            body = [repeated_token] * (length - len(prefix))
        else:
            rng = random.Random(seed + index * 1_000_003)
            body = []
            while len(body) < length - len(prefix):
                token = rng.randrange(vocab_size)
                if token not in special_ids:
                    body.append(token)
        prompts.append(
            TokensPrompt(
                prompt_token_ids=prefix + body
            )
        )
    return prompts


def summarize(args: argparse.Namespace, outputs: list[Any], elapsed: float) -> dict:
    requests = []
    all_ttft = []
    all_tbt = []
    all_e2e = []
    generated = 0
    prompt_tokens = 0
    request_slos = request_tbt_slos(args)
    for output in outputs:
        stats = output.metrics
        token_ids = output.outputs[0].token_ids
        num_output = len(token_ids)
        generated += num_output
        prompt_tokens += len(output.prompt_token_ids)
        ttft_ms = float(stats.first_token_latency * 1000)
        tbt_ms = (
            float((stats.last_token_ts - stats.first_token_ts) * 1000)
            / max(num_output - 1, 1)
        )
        e2e_ms = float((stats.last_token_ts - stats.queued_ts) * 1000)
        request_slo = request_slos[int(output.request_id) % len(request_slos)]
        all_ttft.append(ttft_ms)
        all_tbt.append(tbt_ms)
        all_e2e.append(e2e_ms)
        requests.append(
            {
                "request_id": output.request_id,
                "prompt_tokens": len(output.prompt_token_ids),
                "output_tokens": num_output,
                "ttft_ms": ttft_ms,
                "mean_tbt_ms": tbt_ms,
                "e2e_ms": e2e_ms,
                "tbt_slo_ms": request_slo,
                "violates_tbt_slo": tbt_ms > request_slo,
                "output_sha256": hashlib.sha256(
                    json.dumps(token_ids).encode()
                ).hexdigest(),
                "output_token_ids": token_ids,
            }
        )
    return {
        "schema_version": 1,
        "mode": args.mode,
        "model": args.model,
        "config": vars(args) | {"output": str(args.output)},
        "elapsed_s": elapsed,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated,
        "total_token_throughput": (prompt_tokens + generated) / elapsed,
        "output_token_throughput": generated / elapsed,
        "ttft_ms": {
            "median": statistics.median(all_ttft),
            "p95": percentile(all_ttft, 0.95),
        },
        "mean_tbt_ms": {
            "median": statistics.median(all_tbt),
            "p95": percentile(all_tbt, 0.95),
        },
        "e2e_ms": {
            "median": statistics.median(all_e2e),
            "p95": percentile(all_e2e, 0.95),
        },
        "tbt_slo_violations": sum(
            request["violates_tbt_slo"] for request in requests
        ),
        "requests": requests,
    }


def main() -> None:
    args = parse_args()
    lengths = [int(value) for value in args.prompt_lengths.split(",")]
    if not lengths or min(lengths) <= 0:
        raise ValueError("prompt lengths must be positive")
    if max(lengths) + args.output_len > args.max_model_len:
        raise ValueError("prompt plus output exceeds max-model-len")
    request_slos = request_tbt_slos(args)

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_prefix_caching=False,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
        disable_log_stats=False,
        kv_transfer_config=connector_config(args),
    )
    prompts = build_prompts(
        llm.get_tokenizer(),
        lengths,
        args.num_prompts,
        args.seed,
        args.prompt_pattern,
    )
    sampling = [
        SamplingParams(
            temperature=0,
            ignore_eos=True,
            max_tokens=args.output_len,
            detokenize=False,
            extra_args=(
                {
                    "kv_transfer_params": {
                        "orbitflow_tbt_slo_ms": request_slos[
                            index % len(request_slos)
                        ]
                    }
                }
                if args.mode != "baseline"
                else None
            ),
        )
        for index in range(args.num_prompts)
    ]
    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling, use_tqdm=False)
    elapsed = time.perf_counter() - start
    result = summarize(args, outputs, elapsed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("[ORBITFLOW-BENCHMARK] " + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
