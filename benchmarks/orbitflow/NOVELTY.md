# OrbitFlow contribution and novelty boundary

This note separates research claims from implementation evidence. A working
port or a favorable ablation cannot, by itself, prove research priority.

## Claims that should not be made

- Layer-wise KV-cache offloading is not new by itself. LayerKV (2024) already
  describes layer-wise KV allocation/offloading and SLO-aware scheduling.
- Layer-wise pre-loading, asynchronous saving, and a DRAM/SSD hierarchy also
  predate OrbitFlow in CachedAttention (USENIX ATC 2024).
- Runtime request migration and paused-request KV preservation have close prior
  analogues in Llumnix and INFERCEPT (2024), although their placement units and
  workloads differ from OrbitFlow's request-layer reconfiguration.
- CPU KV offload and asynchronous layer hooks are not OrbitFlow inventions in
  vLLM V1. vLLM has an independent connector/offload architecture.
- The exact-v0.25.1 results do not show a universal performance win. On the
  tested workload that fits in HBM, request-wise OrbitFlow delivered 60.46%
  less output throughput than stock vLLM.

Primary references: [LayerKV](https://arxiv.org/abs/2410.00428),
[CachedAttention](https://www.usenix.org/conference/atc24/presentation/gao-bin-cost),
[Llumnix](https://arxiv.org/abs/2406.03243),
[INFERCEPT](https://arxiv.org/abs/2402.01869),
[vLLM V1 KV offload API](https://docs.vllm.ai/en/stable/api/vllm/v1/kv_offload/index.html),
and the [vLLM KV-offload RFC](https://github.com/vllm-project/vllm/issues/16144).

| Mechanism | Clear pre-OrbitFlow analogue | Remaining distinction to test |
|---|---|---|
| Layer-wise load/save overlap | CachedAttention | Request-specific decode-time layer residence and distance |
| Layer-wise allocation + SLO scheduling | LayerKV | Closed-loop distance/reconfiguration policy |
| Live request rescheduling/migration | Llumnix | Within-instance, layer-granular KV placement |
| Pause with KV preservation | INFERCEPT | Memory-pressure admission rather than API interception |
| Output delay/buffering | Known metric phenomenon | Whether backlog-aware planning raises defensible smooth-goodput |

## Defensible OrbitFlow research contribution

The OrbitFlow paper's differentiating claim is the closed-loop combination of:

1. request-wise layer residence and prefetch-distance selection under a shared
   GPU KV budget;
2. runtime-profile feedback and re-planning;
3. in-flight PAUSE/RESUME that frees a victim's GPU KV while preserving its
   CPU-backed state for recomputation-free recovery; and
4. Token Deposit, whose real backlog supplies per-request SLO slack.

The paper's own ablation adds these components incrementally
(Batch-Uniform → Request-Wise → Pause-Resume → Token Deposit), so the claim is
about the integrated policy rather than the existence of layer-wise copying.
See the [OrbitFlow paper](https://arxiv.org/abs/2601.10729).

The V1 port includes the paper-equivalent in-flight victim deposit, physical
GPU-block release, recomputation-free restore, and Token Deposit final-burst
completion semantics. The integrated contribution claim is conditioned on the
declared TP=1/2/4 correctness gates and final campaign passing together on one
clean freeze commit.

This integrated combination is a defensible *candidate* contribution, not a
proof that every component is novel. In particular, *Revisiting SLO and
Goodput Metrics in LLM Serving* (2024) explicitly warns that delaying token
delivery can make tail TBT look smoother. Token Deposit must therefore be
evaluated with TTFT, E2E latency, raw token-arrival traces, and smooth-goodput,
not only request-level mean TBT. See the
[metrics paper](https://arxiv.org/abs/2410.14257).

Systems published after OrbitFlow's January 2026 submission, including
[ScoutAttention](https://arxiv.org/abs/2603.27138),
[KVDrive](https://arxiv.org/abs/2605.18071),
[DirectKV](https://www.usenix.org/conference/osdi26/presentation/luo), and
[ECHO](https://www.usenix.org/conference/osdi26/presentation/liu-guangda), are
not prior art for that filing date but are relevant current baselines. They
further prevent a broad claim that OrbitFlow is uniquely capable of
long-context KV offload or multi-tier orchestration.

## What this port contributes

The exact-vLLM-v0.25.1 port is an engineering/system realization, not evidence
of prior research priority. Its port-specific contributions are:

- per-layer HMA cache groups with request-disjoint assignments in one shared
  staging pool;
- a pre-KV-update load barrier and deposit-safe live residence migration;
- vLLM `swap_blocks_batch` reuse, issuing the contiguous request runs for each
  layer in one `cuMemcpyBatchAsync`-capable submission with pooled pinned
  descriptors;
- tensor-parallel completion acknowledgement;
- bounded pinned-CPU storage plus a real NVMe spill/reload tier;
- a production EngineCore Token Deposit shared by sync and async frontends,
  with real backlog feedback to the planner;
- fail-fast capacity checks and PAUSE liveness protection.

## Evidence map and remaining bar

`RESULTS.md` records exact-tag provenance, 8K/16K/32K long-context runs,
uniform-vs-request-wise repetitions, pressure/liveness tests, TP=2 byte
validation, NVMe spill/reload, Token Deposit pacing, a byte-validated
Qwen2.5-7B cross-model run, and output-hash controls. This establishes
feasibility and tested correctness on two decoder architectures.

The matched vLLM V1 `OffloadingConnector` baseline is an important negative
result: it retained 99.40% of stock throughput and was 151.35% faster than
request-wise OrbitFlow on the heterogeneous run. Its metrics recorded stores
but no loads, so it measures connector/store overhead rather than recovery and
cannot substitute for a matched LayerKV or save-and-restore comparison.

A three-repetition, two-round repeated-prefix control exercised 2.15–3.22 GB
of native CPU-to-GPU loads per run. Median native offload throughput was 63.47%
above stock recomputation and 92.54% above request-wise OrbitFlow. This
demonstrates the value of vLLM's cross-request completed-prefix reuse, but it
does not refute or validate OrbitFlow's distinct within-request active-KV
placement policy. A publication comparison must align those semantics.

The AsyncLLM trace records every frontend token arrival. For a 50 ms target,
Token Deposit achieved 49.80 ms mean ITL but 52.28 ms p95 and 54.21 ms maximum;
8/15 intervals exceeded the strict threshold. This is evidence against calling
the present implementation a hard SLO guarantee, even though its request-level
mean passed.

A publication-grade novelty claim still needs a systematic literature search
and direct experiments against LayerKV and contemporary vLLM offload policies
on matched hardware/workloads. Additional model families, multiple hardware
generations, more repetitions with confidence intervals, and token-level
latency traces are also required before claiming general superiority.

This audit did not identify an official public LayerKV implementation that can
be run as a matched baseline. The repository's uniform-distance treatment is
an OrbitFlow ablation, not a LayerKV result, and must not be labeled as one.
