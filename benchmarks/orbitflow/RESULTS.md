# OrbitFlow V1 long-context results

This checkpoint evaluates commit `a341c37e5` on 24 July 2026. It is a
positive **policy ablation** for request-wise distance selection, but it is
not an absolute performance win over stock vLLM.

## Setup

- GPU: one NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB;
- driver user space/kernel: 580.159.03, selected with the repository wrapper;
- model: `NousResearch/Meta-Llama-3.1-8B-Instruct`, BF16, TP=1;
- workload: six deterministic varied-token prompts, cycling through
  8,192/16,384/32,768 input tokens, with 24 greedy output tokens;
- request TBT SLOs: 300/400/600 ms, cycled with the prompt lengths;
- OrbitFlow: 8 GiB planner GPU budget, 64 GiB CPU budget, 16 initial resident
  layers, four staging banks, maximum prefetch distance three;
- vLLM GPU memory utilization: 0.3; maximum batched tokens: 16,384;
- each treatment ran in a fresh process on GPU 0, with no concurrent GPU
  benchmark. Treatment order was baseline/uniform/request-wise for repetition
  1, request-wise/uniform/baseline for repetition 2, and
  uniform/baseline/request-wise for repetition 3.

The raw JSON files are `results/orbitflow/seq-{mode}-r{1,2,3}.json`. The
corresponding logs retain placement epochs and startup configuration. The
reported p95 TBT is the p95 across the six requests' mean TBT values, not a
token-level percentile.

## Three isolated repetitions

| Mode | Output tok/s (r1, r2, r3; median) | Median TBT ms (r1, r2, r3; median) | p95 TBT ms (median) | Median TTFT ms | Median E2E ms | Total SLO violations |
|---|---:|---:|---:|---:|---:|---:|
| Stock baseline | 18.997, 18.925, 18.905; **18.925** | 112.498, 112.999, 94.583; **112.498** | 176.439 | 4,194.495 | 5,844.625 | 0 |
| Uniform distance | 11.949, 11.925, 11.690; **11.925** | 235.465, 225.044, 243.226; **235.465** | 328.714 | 5,163.573 | 10,124.486 | 0 |
| Request-wise distance | 12.757, 13.776, 13.722; **13.722** | 227.975, 175.255, 175.058; **175.255** | 259.247 | 5,077.870 | 8,488.241 | 0 |

Relative to the uniform-distance ablation, request-wise selection delivered:

- 15.1% higher output-token throughput;
- 25.6% lower median TBT and 21.1% lower request-level p95 TBT;
- 1.7% lower median TTFT and 16.2% lower median end-to-end latency;
- zero measured SLO violations in both policies.

This is direct end-to-end evidence that independently selecting offload
distance per request can improve a heterogeneous long-context batch over the
same mechanism constrained to one distance. It also validates the planner
candidate correction in this checkpoint: no log contains the unsupported
`zero resident layers / distance zero` placement.

## Absolute baseline and limitations

Request-wise OrbitFlow remained 27.5% below stock vLLM in output-token
throughput, with 55.8% higher median TBT and 21.1% higher median TTFT. Stock
vLLM therefore remains the performance target on this workload. The current
result isolates the paper's policy contribution; it does not show that CPU KV
offload should be enabled when the baseline can schedule the workload well.

The sample contains only three repetitions, six requests, one model, one GPU,
and a short 24-token decode. Longer decodes, additional models, confidence
intervals, token-level latency traces, and memory-pressure regimes that force
baseline recomputation are still required for a publication-quality result.

Correctness is gated separately because byte validation deliberately inserts
CUDA synchronizations. The varied 8K/16K/32K validation run in
`llama8b-varied-dirty-layervalidated-r2.json` completed with both completed-
prefix H2D and layer-local D2H comparisons enabled. Exact greedy outputs are
an additional signal, not the byte-correctness oracle: a fully resident
control reproduced occasional near-tie token divergence when batch shapes
selected different attention kernels.
