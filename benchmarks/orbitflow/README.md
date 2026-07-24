# OrbitFlow V1 long-context evaluation

Run each mode in a fresh process so model initialization and KV state cannot
leak between treatments. The NVIDIA wrapper is required on hosts whose loaded
kernel module differs from the system user-space driver.

```bash
COMMON="--model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --prompt-pattern varied --prompt-lengths 8192,16384,32768 \
  --num-prompts 6 --output-len 128 \
  --max-model-len 65536 --num-resident-layers 20 \
  --num-staging-banks 4 --prefetch-distance 3 \
  --gpu-capacity-gb 18 --cpu-cache-gb 128"

tools/orbitflow/run_with_nvidia_userspace.sh .venv/bin/python \
  benchmarks/orbitflow/benchmark_long_context.py $COMMON \
  --mode baseline --output results/orbitflow/baseline.json
tools/orbitflow/run_with_nvidia_userspace.sh .venv/bin/python \
  benchmarks/orbitflow/benchmark_long_context.py $COMMON \
  --mode uniform --output results/orbitflow/uniform.json
tools/orbitflow/run_with_nvidia_userspace.sh .venv/bin/python \
  benchmarks/orbitflow/benchmark_long_context.py $COMMON \
  --mode request-wise --output results/orbitflow/request-wise.json

.venv/bin/python benchmarks/orbitflow/compare_results.py \
  results/orbitflow/{baseline,uniform,request-wise}.json
```

The comparator accepts repeated files for each mode and reports medians, so a
completed campaign can also be summarized with
`results/orbitflow/seq-{baseline,uniform,request-wise}-r*.json`.

Use at least three independent repetitions per mode, rotate treatment order,
and report medians plus the raw JSON. The default `varied` prompt pattern uses
request-specific, seed-controlled token IDs; `repeated` exists only for legacy
stress runs and is too weak for correctness testing.

`--validate-transfers` is a correctness gate and intentionally synchronizes
every completed-prefix H2D and layer-local D2H save; do not use it for
performance measurements. Compare `output_sha256` as an additional signal,
but do not treat a greedy-token mismatch alone as proof of KV corruption:
different batch shapes can select different attention kernels and cross a
near-tie even for a fully resident request. A valid run must pass transfer
validation, contain no NaNs/errors, and use the same model, seed, prompts,
sampling parameters, and eager/compiled mode across treatments.

Pass `--request-tbt-slos 300,400,600` to cycle heterogeneous per-request SLOs;
the values are forwarded in each request's KV-transfer metadata and are also
used to score measured violations. Baseline mode records the same SLOs without
forwarding connector metadata.

The isolated July 2026 RTX PRO 6000 Blackwell checkpoint is recorded in
[RESULTS.md](RESULTS.md). Request-wise distance selection improved output
throughput by 15.1% and median TBT by 25.6% over the uniform-distance ablation,
but remained 27.5% below stock vLLM throughput. Treat this as evidence for the
policy ablation, not as an absolute offloading performance win.
