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

The July 2026 RTX PRO 6000 Blackwell checkpoint is not a positive performance
result yet. On six mixed 8K/16K/32K prompts with 24 output tokens and 30% GPU
memory utilization, baseline reached 18.96 output tok/s while the current
request-wise implementation reached roughly 7.2--8.5 output tok/s and had
higher TBT. These numbers are retained as a regression target; they must not
be presented as evidence for the paper's performance claim. The main measured
bottlenecks are full-context D2H saves and placement churn as requests finish.
