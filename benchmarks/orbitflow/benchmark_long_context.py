# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reproducible long-context benchmark for OrbitFlow V1."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

import vllm
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine.async_llm import AsyncLLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", help="Pinned Hugging Face model revision")
    parser.add_argument(
        "--mode",
        choices=(
            "baseline",
            "native-offload",
            "request-wise",
            "uniform",
            "deepspeed",
            "flexgen",
            "flexgen-plus",
            "slo-aware",
            "dynamic-heuristic",
        ),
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
    parser.add_argument(
        "--reuse-rounds",
        type=int,
        default=1,
        help="Run the same prompt batch sequentially to exercise prefix restore",
    )
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument(
        "--trace-file",
        type=Path,
        help="Use request input/output lengths from an OrbitFlow trace JSON",
    )
    parser.add_argument(
        "--trace-length-scale",
        type=float,
        default=1.0,
        help=(
            "Deterministically scale trace input/output lengths; the paper "
            "campaign uses 6.0"
        ),
    )
    parser.add_argument(
        "--arrival-rate-rpm",
        type=float,
        help="Submit requests dynamically at this mean requests/minute rate",
    )
    parser.add_argument(
        "--arrival-cv",
        type=float,
        default=1.0,
        help="Inter-arrival coefficient of variation; 1.0 is Poisson",
    )
    parser.add_argument(
        "--arrival-distribution",
        choices=("gamma", "lognormal"),
        default="gamma",
        help="Renewal family for CV sensitivity; CV=1 gamma is Poisson",
    )
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--vllm-kv-cache-gb",
        type=float,
        help="Exact physical V1 KV cache budget shared by compared modes",
    )
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--cpu-cache-gb", type=float, default=64)
    parser.add_argument("--nvme-path", type=Path)
    parser.add_argument("--nvme-gb", type=float, default=0)
    parser.add_argument("--gpu-capacity-gb", type=float)
    parser.add_argument("--num-resident-layers", type=int, default=16)
    parser.add_argument(
        "--request-resident-layers",
        help=(
            "Comma-separated zero-based layer IDs that override the planner's "
            "residence choice for every request (diagnostic/ablation only)."
        ),
    )
    parser.add_argument("--num-staging-blocks", type=int)
    parser.add_argument("--prefetch-distance", type=int, default=2)
    parser.add_argument(
        "--fixed-prefetch-distance",
        type=int,
        default=1,
        help="Offline-fixed distance for the FlexGen baseline",
    )
    parser.add_argument("--tbt-slo-ms", type=float, default=100)
    parser.add_argument(
        "--request-tbt-slos",
        help="Comma-separated per-request TBT SLOs, cycled by request index.",
    )
    parser.add_argument(
        "--slo-profile-a",
        type=float,
        help="Resident-profile slope in seconds per total request token",
    )
    parser.add_argument(
        "--slo-profile-b",
        type=float,
        help="Resident-profile intercept in seconds",
    )
    parser.add_argument(
        "--slo-profile-file",
        type=Path,
        help=(
            "Versioned resident-profile JSON. The file supplies "
            "a_seconds_per_token and b_seconds and is hashed in the manifest."
        ),
    )
    parser.add_argument(
        "--slo-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to profile-derived per-request SLOs",
    )
    parser.add_argument("--max-slo-violations", type=int, default=0)
    parser.add_argument(
        "--native-offload-prompt-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="vLLM native offloading: restrict stores to prompt blocks",
    )
    parser.add_argument("--enable-token-deposit", action="store_true")
    parser.add_argument(
        "--pause-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable request pausing when an OrbitFlow plan is infeasible",
    )
    parser.add_argument("--token-deposit-slo-ratio", type=float, default=1.0)
    parser.add_argument(
        "--stream-token-trace",
        action="store_true",
        help="Use AsyncLLM DELTA streaming and record every token arrival.",
    )
    parser.add_argument(
        "--solver-backend",
        choices=("auto", "gurobi", "highs", "search"),
        default="gurobi",
    )
    parser.add_argument("--solver-timeout-ms", type=int, default=100)
    parser.add_argument("--min-replan-interval-steps", type=int, default=16)
    parser.add_argument("--min-migration-remaining-tokens", type=int, default=32)
    parser.add_argument(
        "--planner-trace",
        type=Path,
        help="Write machine-readable planner submit/solve/wait events",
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
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def generate_arrival_offsets(
    num_requests: int,
    rate_rpm: float | None,
    cv: float,
    seed: int,
    distribution: str = "gamma",
) -> list[float]:
    """Generate a gamma-renewal arrival schedule in seconds.

    CV=1 reduces to exponential inter-arrivals, i.e. a Poisson process.
    Other CV values provide a controlled burstiness sensitivity while keeping
    the same mean arrival rate.
    """
    if num_requests < 0:
        raise ValueError("num_requests must be non-negative")
    if rate_rpm is None:
        return [0.0] * num_requests
    if rate_rpm <= 0:
        raise ValueError("arrival rate must be positive")
    if cv <= 0:
        raise ValueError("arrival CV must be positive")
    if num_requests == 0:
        return []

    rng = random.Random(seed)
    mean_s = 60.0 / rate_rpm
    offsets = [0.0]
    for _ in range(1, num_requests):
        if distribution == "gamma":
            shape = 1.0 / (cv * cv)
            scale = mean_s / shape
            interval = rng.gammavariate(shape, scale)
        elif distribution == "lognormal":
            sigma_squared = math.log(cv * cv + 1.0)
            sigma = math.sqrt(sigma_squared)
            mu = math.log(mean_s) - sigma_squared / 2
            interval = rng.lognormvariate(mu, sigma)
        else:
            raise ValueError(f"unsupported arrival distribution: {distribution}")
        offsets.append(offsets[-1] + interval)
    return offsets


def load_trace_lengths(
    path: Path, limit: int, scale: float = 1.0
) -> tuple[list[int], list[int]]:
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("trace length scale must be finite and positive")
    payload = json.loads(path.read_text())
    raw_requests = payload.get("requests")
    if not isinstance(raw_requests, dict):
        raise ValueError("trace JSON must contain a requests object")
    ordered = sorted(
        raw_requests.items(),
        key=lambda item: (float(item[1].get("arrival_time", 0)), item[0]),
    )
    if limit > 0:
        ordered = ordered[:limit]
    # ceil preserves every positive request after fractional scaling and is
    # exact for the paper's integer 6x multiplier.
    input_lengths = [
        math.ceil(int(request["input_length"]) * scale) for _, request in ordered
    ]
    output_lengths = [
        math.ceil(int(request["output_length"]) * scale) for _, request in ordered
    ]
    if not input_lengths or min(input_lengths + output_lengths) <= 0:
        raise ValueError("trace request lengths must be positive")
    return input_lengths, output_lengths


def request_tbt_slos(
    args: argparse.Namespace,
    input_lengths: list[int] | None = None,
    output_lengths: list[int] | None = None,
) -> list[float]:
    if args.slo_profile_a is not None:
        if input_lengths is None or output_lengths is None:
            raise ValueError("profile-derived SLOs require request lengths")
        values = [
            1000
            * args.slo_scale
            * (args.slo_profile_a * (input_length + output_length) + args.slo_profile_b)
            for input_length, output_length in zip(input_lengths, output_lengths)
        ]
    else:
        values = (
            [float(value) for value in args.request_tbt_slos.split(",")]
            if args.request_tbt_slos
            else [args.tbt_slo_ms]
        )
    if not values or min(values) <= 0:
        raise ValueError("request TBT SLOs must be positive")
    return values


def load_slo_profile(args: argparse.Namespace) -> None:
    """Resolve a versioned resident profile before validation/provenance."""
    if args.slo_profile_file is None:
        return
    if args.slo_profile_a is not None or args.slo_profile_b is not None:
        raise ValueError(
            "--slo-profile-file is mutually exclusive with inline SLO coefficients"
        )
    profile = json.loads(args.slo_profile_file.read_text())
    try:
        args.slo_profile_a = float(profile["a_seconds_per_token"])
        args.slo_profile_b = float(profile["b_seconds"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "SLO profile must contain numeric a_seconds_per_token and b_seconds"
        ) from error
    expected = {
        "model": args.model,
        "model_revision": args.revision,
        "tensor_parallel_size": args.tensor_parallel_size,
        "vllm_kv_cache_gb": args.vllm_kv_cache_gb,
    }
    mismatches = {
        key: {"profile": profile.get(key), "run": value}
        for key, value in expected.items()
        if profile.get(key) != value
    }
    if mismatches:
        raise ValueError(f"SLO profile does not match run configuration: {mismatches}")


def experiment_manifest(args: argparse.Namespace) -> dict[str, Any]:
    def git_output(*arguments: str) -> str | None:
        result = subprocess.run(
            ["git", *arguments],
            cwd=Path(__file__).resolve().parents[2],
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    try:
        gpu_names = [
            current_platform.get_device_name(index)
            for index in range(current_platform.device_count())
        ]
    except Exception:
        gpu_names = []
    dirty = git_output("status", "--porcelain", "--untracked-files=no")
    untracked = git_output("ls-files", "--others", "--exclude-standard")
    trace_sha256 = None
    if args.trace_file is not None:
        trace_sha256 = hashlib.sha256(args.trace_file.read_bytes()).hexdigest()
    slo_profile_sha256 = None
    if args.slo_profile_file is not None:
        slo_profile_sha256 = hashlib.sha256(
            args.slo_profile_file.read_bytes()
        ).hexdigest()
    return {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "command": [sys.executable, *sys.argv],
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_dirty": None if dirty is None else bool(dirty),
        "git_untracked_count": (
            None if untracked is None else len(untracked.splitlines())
        ),
        "vllm_version": vllm.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "gpu_names": gpu_names,
        "model": args.model,
        "model_revision": args.revision,
        "seed": args.seed,
        "warmup_requests": 0,
        "trace_sha256": trace_sha256,
        "slo_profile_sha256": slo_profile_sha256,
    }


def planning_policy_for_mode(mode: str) -> str | None:
    return {
        "baseline": None,
        "native-offload": None,
        "request-wise": "orbitflow",
        "uniform": "orbitflow",
        "deepspeed": "deepspeed",
        "flexgen": "flexgen",
        "flexgen-plus": "flexgen_plus",
        "slo-aware": "slo_aware",
        "dynamic-heuristic": "dynamic_heuristic",
    }[mode]


def serialized_config(args: argparse.Namespace) -> dict[str, Any]:
    policy = planning_policy_for_mode(args.mode)
    return vars(args) | {
        "output": str(args.output),
        "nvme_path": str(args.nvme_path) if args.nvme_path else None,
        "planner_trace": str(args.planner_trace) if args.planner_trace else None,
        "trace_file": str(args.trace_file) if args.trace_file else None,
        "slo_profile_file": (
            str(args.slo_profile_file) if args.slo_profile_file else None
        ),
        "effective_planning_policy": policy,
        "effective_pause_resume": args.pause_resume if policy == "orbitflow" else False,
    }


def connector_config(args: argparse.Namespace) -> KVTransferConfig | None:
    if args.mode == "baseline":
        return None
    if args.mode == "native-offload":
        return KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": "CPUOffloadingSpec",
                "cpu_bytes_to_use": int(args.cpu_cache_gb * (1 << 30)),
                # Default true, which skips every decode block. OrbitFlow moves
                # decode KV, so the control has to as well or the comparison is
                # prefill-only on one side.
                "offload_prompt_only": args.native_offload_prompt_only,
            },
        )
    planning_policy = planning_policy_for_mode(args.mode)
    assert planning_policy is not None
    extra: dict[str, Any] = {
        "cpu_cache_bytes": int(args.cpu_cache_gb * (1 << 30)),
        "num_resident_layers": args.num_resident_layers,
        "prefetch_distance": args.prefetch_distance,
        "tbt_slo_ms": args.tbt_slo_ms,
        "max_slo_violations": args.max_slo_violations,
        "enable_token_deposit": args.enable_token_deposit,
        "token_deposit_slo_ratio": args.token_deposit_slo_ratio,
        "solver_backend": args.solver_backend,
        "solver_timeout_ms": args.solver_timeout_ms,
        "min_replan_interval_steps": args.min_replan_interval_steps,
        "min_migration_remaining_tokens": (args.min_migration_remaining_tokens),
        "uniform_prefetch_distance": args.mode in ("uniform", "slo-aware"),
        "validate_transfers": args.validate_transfers,
        "coalesce_transfers": not args.disable_transfer_coalescing,
        "planning_policy": planning_policy,
        "fixed_prefetch_distance": args.fixed_prefetch_distance,
        "enable_pause_resume": (
            args.pause_resume if planning_policy == "orbitflow" else False
        ),
    }
    if args.planner_trace is not None:
        extra["planner_trace_path"] = str(args.planner_trace)
    if args.gpu_capacity_gb is not None:
        extra["gpu_capacity_bytes"] = int(args.gpu_capacity_gb * (1 << 30))
    if args.nvme_path is not None:
        if args.nvme_gb <= 0:
            raise ValueError("--nvme-gb must be positive with --nvme-path")
        extra["nvme_path"] = str(args.nvme_path)
        extra["nvme_bytes"] = int(args.nvme_gb * (1 << 30))
    elif args.nvme_gb:
        raise ValueError("--nvme-path is required with --nvme-gb")
    if args.num_staging_blocks is not None:
        extra["num_staging_blocks"] = args.num_staging_blocks
    return KVTransferConfig(
        kv_connector="OrbitFlowConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
    )


def vllm_kv_cache_memory_bytes(args: argparse.Namespace) -> int | None:
    if args.vllm_kv_cache_gb is None:
        return None
    return int(args.vllm_kv_cache_gb * (1 << 30))


def build_prompts(
    tokenizer: Any,
    lengths: list[int],
    num_prompts: int,
    seed: int,
    pattern: str,
) -> list[TokensPrompt]:
    bos = tokenizer.bos_token_id
    repeated_token = tokenizer.encode(" context", add_special_tokens=False)[0]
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
        prompts.append(TokensPrompt(prompt_token_ids=prefix + body))
    return prompts


def summarize(
    args: argparse.Namespace,
    outputs: list[Any],
    elapsed: float,
    manifest: dict[str, Any],
    request_slos: list[float],
) -> dict:
    requests = []
    all_ttft = []
    all_tbt = []
    all_e2e = []
    generated = 0
    prompt_tokens = 0
    for output in outputs:
        stats = output.metrics
        token_ids = output.outputs[0].token_ids
        num_output = len(token_ids)
        generated += num_output
        prompt_tokens += len(output.prompt_token_ids)
        ttft_ms = float(stats.first_token_latency * 1000)
        tbt_ms = float((stats.last_token_ts - stats.first_token_ts) * 1000) / max(
            num_output - 1, 1
        )
        # queued_ts can be updated when a request is re-queued. Arrival-based
        # TTFT plus decode time remains valid across preemption/rescheduling.
        e2e_ms = ttft_ms + float((stats.last_token_ts - stats.first_token_ts) * 1000)
        request_slo = request_slos[int(output.request_id) % len(request_slos)]
        if args.mode != "baseline" and args.enable_token_deposit:
            request_slo *= args.token_deposit_slo_ratio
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
    config = serialized_config(args)
    return {
        "schema_version": 1,
        "manifest": manifest,
        "mode": args.mode,
        "model": args.model,
        "config": config,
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
        "tbt_slo_violations": sum(request["violates_tbt_slo"] for request in requests),
        "requests": requests,
    }


async def run_streaming_trace(
    args: argparse.Namespace,
    lengths: list[int],
    manifest: dict[str, Any],
) -> None:
    if args.trace_file is not None:
        lengths, output_lengths = load_trace_lengths(
            args.trace_file, args.num_prompts, args.trace_length_scale
        )
        num_requests = len(lengths)
    else:
        output_lengths = [args.output_len] * args.num_prompts
        num_requests = args.num_prompts
        lengths = [lengths[index % len(lengths)] for index in range(num_requests)]
    if any(
        input_length + output_length > args.max_model_len
        for input_length, output_length in zip(lengths, output_lengths)
    ):
        raise ValueError("trace prompt plus output exceeds max-model-len")
    request_slos = request_tbt_slos(args, lengths, output_lengths)
    arrival_offsets = generate_arrival_offsets(
        num_requests,
        args.arrival_rate_rpm,
        args.arrival_cv,
        args.seed,
        args.arrival_distribution,
    )
    engine_args = AsyncEngineArgs(
        model=args.model,
        revision=args.revision,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_memory_bytes=vllm_kv_cache_memory_bytes(args),
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_prefix_caching=False,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
        disable_log_stats=False,
        kv_transfer_config=connector_config(args),
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    prompts = build_prompts(
        engine.get_tokenizer(),
        lengths,
        num_requests,
        args.seed,
        args.prompt_pattern,
    )

    async def collect(index: int) -> dict[str, Any]:
        requested_slo_ms = request_slos[index % len(request_slos)]
        effective_slo_ms = requested_slo_ms
        if args.mode != "baseline" and args.enable_token_deposit:
            effective_slo_ms *= args.token_deposit_slo_ratio
        kv_transfer_params = {"orbitflow_tbt_slo_ms": requested_slo_ms}
        if args.request_resident_layers is not None:
            kv_transfer_params["orbitflow_resident_layers"] = [
                int(layer) for layer in args.request_resident_layers.split(",")
            ]
        sampling = SamplingParams(
            temperature=0,
            ignore_eos=True,
            max_tokens=output_lengths[index],
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
            extra_args=(
                {"kv_transfer_params": kv_transfer_params}
                if args.mode not in ("baseline", "native-offload")
                else None
            ),
        )
        target_arrival_s = arrival_offsets[index]
        delay_s = target_arrival_s - (time.perf_counter() - workload_start)
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        request_start = time.perf_counter()
        submit_offset_s = request_start - workload_start
        arrivals: list[float] = []
        token_ids: list[int] = []
        async for output in engine.generate(
            request_id=str(index),
            prompt=prompts[index],
            sampling_params=sampling,
        ):
            received_at = time.perf_counter()
            for completion in output.outputs:
                for token_id in completion.token_ids:
                    token_ids.append(token_id)
                    arrivals.append(received_at)

        if len(token_ids) != output_lengths[index]:
            raise RuntimeError(
                f"request {index} returned {len(token_ids)} tokens; "
                f"expected {output_lengths[index]}"
            )
        offsets_ms = [(timestamp - request_start) * 1000 for timestamp in arrivals]
        itl_ms = [
            (current - previous) * 1000
            for previous, current in zip(arrivals, arrivals[1:])
        ]
        strict_violations = sum(interval > effective_slo_ms for interval in itl_ms)
        mean_itl_ms = statistics.mean(itl_ms) if itl_ms else 0.0
        return {
            "request_id": str(index),
            "planned_arrival_offset_s": target_arrival_s,
            "submit_offset_s": submit_offset_s,
            "prompt_tokens": len(prompts[index]["prompt_token_ids"]),
            "output_tokens": len(token_ids),
            "requested_tbt_slo_ms": requested_slo_ms,
            "effective_tbt_slo_ms": effective_slo_ms,
            "ttft_ms": offsets_ms[0],
            "e2e_ms": offsets_ms[-1],
            "token_arrival_offsets_ms": offsets_ms,
            "inter_token_ms": itl_ms,
            "mean_itl_ms": mean_itl_ms,
            "tpot_ms": mean_itl_ms,
            "p95_itl_ms": percentile(itl_ms, 0.95),
            "p99_itl_ms": percentile(itl_ms, 0.99),
            "max_itl_ms": max(itl_ms, default=0.0),
            "strict_itl_violations": strict_violations,
            "meets_strict_tbt_slo": strict_violations == 0,
            "meets_tpot_slo": mean_itl_ms <= effective_slo_ms,
            "output_sha256": hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),
            "output_token_ids": token_ids,
        }

    workload_start = time.perf_counter()
    try:
        requests = await asyncio.gather(
            *(collect(index) for index in range(num_requests))
        )
    finally:
        engine.shutdown()
    elapsed = time.perf_counter() - workload_start
    all_itl = [
        interval for request in requests for interval in request["inter_token_ms"]
    ]
    all_ttft = [request["ttft_ms"] for request in requests]
    all_e2e = [request["e2e_ms"] for request in requests]
    prompt_tokens = sum(request["prompt_tokens"] for request in requests)
    generated_tokens = sum(request["output_tokens"] for request in requests)
    config = serialized_config(args)
    result = {
        "schema_version": 2,
        "manifest": manifest,
        "mode": args.mode,
        "model": args.model,
        "stream_token_trace": True,
        "arrival_process": {
            "rate_rpm": args.arrival_rate_rpm,
            "cv": args.arrival_cv,
            "distribution": args.arrival_distribution,
            "seed": args.seed,
            "offsets_s": arrival_offsets,
        },
        "config": config,
        "elapsed_s": elapsed,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "total_token_throughput": (prompt_tokens + generated_tokens) / elapsed,
        "output_token_throughput": generated_tokens / elapsed,
        "ttft_ms": {
            "median": statistics.median(all_ttft),
            "p95": percentile(all_ttft, 0.95),
        },
        "e2e_ms": {
            "median": statistics.median(all_e2e),
            "p95": percentile(all_e2e, 0.95),
        },
        "mean_itl_ms": statistics.mean(all_itl) if all_itl else 0.0,
        "p95_itl_ms": percentile(all_itl, 0.95),
        "p99_itl_ms": percentile(all_itl, 0.99),
        "max_itl_ms": max(all_itl, default=0.0),
        "strict_itl_violations": sum(
            request["strict_itl_violations"] for request in requests
        ),
        "token_interval_slo_attainment": (
            sum(
                interval <= request["effective_tbt_slo_ms"]
                for request in requests
                for interval in request["inter_token_ms"]
            )
            / max(1, len(all_itl))
        ),
        "request_tbt_slo_attainment": sum(
            request["meets_strict_tbt_slo"] for request in requests
        )
        / max(1, len(requests)),
        "request_tpot_slo_attainment": sum(
            request["meets_tpot_slo"] for request in requests
        )
        / max(1, len(requests)),
        "requests": requests,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("[ORBITFLOW-TOKEN-TRACE] " + json.dumps(result, sort_keys=True))


def main() -> None:
    args = parse_args()
    load_slo_profile(args)
    lengths = [int(value) for value in args.prompt_lengths.split(",")]
    if not lengths or min(lengths) <= 0:
        raise ValueError("prompt lengths must be positive")
    if args.trace_file is None and max(lengths) + args.output_len > args.max_model_len:
        raise ValueError("prompt plus output exceeds max-model-len")
    if args.reuse_rounds <= 0:
        raise ValueError("--reuse-rounds must be positive")
    if args.arrival_rate_rpm is not None and not args.stream_token_trace:
        raise ValueError("dynamic arrivals require --stream-token-trace")
    if args.trace_file is not None and not args.stream_token_trace:
        raise ValueError("--trace-file requires --stream-token-trace")
    if args.trace_length_scale <= 0 or not math.isfinite(args.trace_length_scale):
        raise ValueError("--trace-length-scale must be finite and positive")
    profile_values = (args.slo_profile_a, args.slo_profile_b)
    if (profile_values[0] is None) != (profile_values[1] is None):
        raise ValueError(
            "--slo-profile-a and --slo-profile-b must be specified together"
        )
    if args.slo_profile_a is not None and (
        args.slo_profile_a < 0
        or args.slo_profile_b <= 0
        or not math.isfinite(args.slo_profile_a)
        or not math.isfinite(args.slo_profile_b)
    ):
        raise ValueError("SLO profile coefficients must be finite, A >= 0, and B > 0")
    if args.slo_scale <= 0 or not math.isfinite(args.slo_scale):
        raise ValueError("--slo-scale must be finite and positive")
    if args.vllm_kv_cache_gb is not None and args.vllm_kv_cache_gb <= 0:
        raise ValueError("--vllm-kv-cache-gb must be positive")
    if args.slo_profile_a is not None and args.request_tbt_slos is not None:
        raise ValueError(
            "profile-derived and explicit request SLOs are mutually exclusive"
        )
    if args.arrival_cv <= 0:
        raise ValueError("--arrival-cv must be positive")
    if args.stream_token_trace and args.reuse_rounds != 1:
        raise ValueError("--reuse-rounds is not supported with --stream-token-trace")
    if args.mode == "native-offload" and args.validate_transfers:
        raise ValueError("native-offload does not expose OrbitFlow byte validation")
    if args.mode == "native-offload" and args.enable_token_deposit:
        raise ValueError("Token Deposit is only supported by OrbitFlow modes")
    manifest = experiment_manifest(args)

    if args.stream_token_trace:
        asyncio.run(run_streaming_trace(args, lengths, manifest))
        return

    expanded_lengths = [
        lengths[index % len(lengths)] for index in range(args.num_prompts)
    ]
    request_slos = request_tbt_slos(
        args, expanded_lengths, [args.output_len] * args.num_prompts
    )

    llm = LLM(
        model=args.model,
        revision=args.revision,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_memory_bytes=vllm_kv_cache_memory_bytes(args),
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
                        "orbitflow_tbt_slo_ms": request_slos[index % len(request_slos)],
                        **(
                            {
                                "orbitflow_resident_layers": [
                                    int(layer)
                                    for layer in args.request_resident_layers.split(",")
                                ]
                            }
                            if args.request_resident_layers is not None
                            else {}
                        ),
                    }
                }
                if args.mode in ("request-wise", "uniform")
                else None
            ),
        )
        for index in range(args.num_prompts)
    ]
    start = time.perf_counter()
    outputs = []
    for _ in range(args.reuse_rounds):
        outputs.extend(llm.generate(prompts, sampling, use_tqdm=False))
    elapsed = time.perf_counter() - start
    result = summarize(args, outputs, elapsed, manifest, request_slos)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("[ORBITFLOW-BENCHMARK] " + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
