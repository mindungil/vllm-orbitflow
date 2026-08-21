# OrbitFlow paper-to-vLLM-v0.25.1 audit

This audit maps the implementable mechanisms in
`/data/mjgil/papers/OrbitFlow-vLLM.md` to the exact-vLLM-v0.25.1 port. It
distinguishes semantic completion from a literal copy of the paper prototype,
and separates tested behavior from unsupported combinations.

## Mechanism completion matrix

| Paper mechanism | vLLM V1 realization | Verification | Status |
| --- | --- | --- | --- |
| Per-request layer residence | One HMA KV group per attention layer, request-specific resident sets, and request-disjoint assignments in one shared staging pool in `OrbitFlowKVCacheCoordinator` and `OrbitFlowStagingBlockManager` | planner, block-manager, scheduler tests; forced-offload GPU runs | Complete |
| Request-wise prefetch distance | `OrbitFlowPlanner` chooses a candidate distance per request; `OrbitFlowLayerPipeline` triggers each load at `target_layer - distance` | request-wise runtime tests and 8K/16K/32K ablation | Complete |
| Batch-uniform ablation | `uniform_prefetch_distance` constrains all offloaded requests to one distance in the Gurobi, HiGHS, and search backends | planner tests and three repeated long-context runs | Complete |
| SLO-aware placement constraints | Candidate transfer/compute timing, Token Deposit slack, lower/upper flow bounds, GPU budget, and TBT feasibility are encoded in `planner.py` | planner unit tests and heterogeneous-SLO runs | Complete |
| Future decode/KV growth window | Per-request KV bytes per step constrain the placement validity window; scheduler replans on expiry/topology/profile changes | planner window tests and multi-epoch GPU logs | Complete |
| Runtime feedback and re-planning | Worker timing profiles are aggregated by `OrbitFlowRuntimeProfiler`, returned through connector output, and consumed in later planning epochs | profiler/runtime/controller tests and observed placement epochs | Complete |
| One-step-ahead solver execution | Steady-state replans run on a dedicated CPU thread for the next decode step; profiles add one token of KV growth, incompatible arrivals are held until a compatible plan is consumed, and initial/safety plans remain synchronous | controller tests and machine-readable planner trace | Implemented; GPU transition evidence pending |
| PAUSE/RESUME without recomputation | A running victim's full KV is deposited at once on every TP rank (see the eviction-granularity note below), all permanent/staging GPU blocks are released, Request state remains intact, and fresh blocks are restored before decode resumes | transaction/liveness tests; TP=1/2/4 forced-pause traces with positive freed-block counts, byte validation, and batch-shape-matched output controls; 70B TP=4 pressure runs completing with 43-86 pauses per run | Complete. Reaching that state required six liveness fixes recorded in the commit log; before them a 6-request pressure run logged 45,500 scheduler steps without generating a token |
| Live layer migration | Demoted layers are deposited before block-table rebinding; promoted layers are force-loaded before compute; scheduler applies the rebalance atomically | migration tests, hash controls, transfer validation | Complete |
| Token Deposit | EngineCore FIFO paces sync/async frontend output, feeds its actual per-request backlog into planner slack, and flushes the remaining FIFO deposit when generation completes | final-burst/FIFO/routing tests, token traces, forced-offload validation | Complete, cadence rather than hard per-token guarantee |
| Layer load barrier | A transfer-stream event is awaited by the compute stream before the corresponding KV update; D2H waits for layer compute | runtime/layer-store tests and byte validation | Complete |
| Pinned CPU backing | Request/layer arenas and DMA descriptors use pinned host memory with bounded CPU accounting | layer-store tests, CPU and NVMe runs | Complete |
| Batched DMA backend | All contiguous request runs for a layer are submitted once through vLLM `swap_blocks_batch`, which uses `cuMemcpyBatchAsync` on CUDA 12.8+; descriptor buffers are pooled geometrically | unit test asserts one submission; 8 MiB and 32 MiB-class H2D/D2H GPU byte-validation runs | Complete |
| Tensor parallel completion | Every TP rank reports migration/deposit completion before scheduler state advances | TP-specific metadata behavior plus TP=2 and TP=4 byte-validated GPU runs | Complete for paper TP=2/4 scope |
| DRAM/SSD hierarchy | Bounded pinned DRAM spills least-recently-used request/layer arenas to preallocated NVMe files and reloads on demand | NVMe spill/reload unit and GPU validation | Complete; extension beyond the minimum paper sketch |
| Five paper baselines | Explicit DeepSpeed, offline-fixed FlexGen, batch-boundary FlexGen+, batch-boundary SLO-aware uniform, and iteration-level Dynamic Heuristic policies share the V1 transfer path and disable Pause-Resume | policy/replan unit tests; full GPU matrix pending | Implemented; experimental parity pending |

## Semantic mappings that are not literal prototype copies

- The paper describes four solver variants. This port exposes the meaningful
  policy axes directly: request-wise versus batch-uniform distance. It supports
  Gurobi, a SciPy/HiGHS formulation cross-validated against Gurobi and exhaustive
  search on small problems, and a bounded-search portability backend. Stage 1
  pins Gurobi with a 1,500 ms shared planner deadline and requires an optimal
  result or proven infeasibility in the artifact audit. Its flow-window,
  KV-growth, SLO, and capacity
  constraints are semantic equivalents, not class-for-class copies of prototype
  solver names.
- `get_num_new_matched_tokens()` deliberately returns zero. OrbitFlow keeps an
  active request's KV under connector ownership and uses PAUSE/RESUME plus
  per-layer CPU backing to preserve it; a CPU-paused request has no physical GPU
  pages. The connector does not advertise that backing as vLLM external-prefix
  cache hits. Reporting the full prefix there would double-count active KV and
  would imply cross-request completed-prefix reuse that this mechanism does not
  provide.
- A resident layer occupies request-owned blocks from the shared HMA block
  pool, while offloaded layers reuse one request's shared staging assignment. Consequently an
  all-resident OrbitFlow layout has a different physical-capacity envelope
  from stock vLLM's all-layers-per-block layout. This is a layout tradeoff, not
  evidence that full-resident OrbitFlow equals stock capacity.
- The paper's `removable cache` evicts a paused request's GPU blocks lazily,
  layer by layer, only when the space is actually needed, and the V0 prototype
  implements that in its own cache engine. This port deposits the victim's
  resident layers in one transaction instead. Three V1 properties make lazy
  eviction infeasible without adding OrbitFlow-specific state to vLLM core:
  KV movement is only reachable from a forward pass and a paused request has
  none, so its deposit must ride another request's pass; V1's
  `KVCacheManager` has no partially-allocated non-running ownership state;
  and detachment is a TP-wide transaction that must complete on every rank
  before blocks return to the pool, so per-layer eviction would need one such
  transaction per layer while contending with the block pool. Resume remains
  recomputation-free, but resume cost is not comparable with the paper's
  incremental-eviction figures.

- Batched DMA is one driver submission containing all contiguous request runs
  **for one layer**. Layer dependencies still require separate per-layer
  submissions; claiming one transfer call for an entire model pass would be
  incorrect.
- Baseline naming follows the paper's prose and the plotting-script mapping,
  not the misleading legacy implementation names in isolation. The precise
  mapping and two artifact discrepancies are recorded in `BASELINES.md`.

## Explicit support boundary

The tested port supports TP (validated at TP=2 and TP=4), compiled V1 execution,
Llama-3.1-8B and Qwen2.5-7B geometries, CPU offload, and the optional NVMe tier.
The connector also accepts eager execution, although this campaign does not
use a separate eager performance treatment.
The connector rejects pipeline parallelism and vLLM prefix caching. Token
Deposit additionally rejects data parallel size greater than one. Speculative
decoding is limited to the target-KV-only `ngram` and `ngram_gpu` proposers;
model-based proposers remain disabled. Heterogeneous per-layer KV page sizes
and vLLM async scheduling are supported; `docs/features/orbitflow_v1.md` is
the authoritative statement of the current boundary. These are explicit compatibility limits, not missing mechanisms from
the paper's evaluated single-pipeline active-request design.

## Prefix caching is the binding deployment constraint

`OrbitFlowConnector.validate_config()` raises when `enable_prefix_caching` is
set, and that is structural rather than unimplemented: OrbitFlow keeps an active
request's KV under connector ownership with per-request, per-layer block
ownership, while vLLM's prefix cache shares blocks by content hash. The two
ownership models conflict, which is also why
`get_num_new_matched_tokens()` deliberately returns zero.

vLLM's own `OffloadingConnector` is the opposite: it extends the prefix cache by
offloading completed blocks, so it needs prefix caching enabled to do anything.
The two connectors therefore cannot be compared under one configuration, and any
deployment must choose between them.

A 70B TP=4 measurement on a prefix-sharing workload (65,536-token shared prefix,
512-token suffix, 18 requests, 740,128-token KV envelope) quantifies the cost:

| System | prefix caching | cache hit rate | median TTFT | median ITL | output tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| stock | on | 47.0% | 22.8 s | 47.5 ms | 24.4 |
| native offload | on | 43.9% | 23.0 s | 47.6 ms | 24.9 |
| OrbitFlow | off | 0.0% | 289 s | 114.5 ms | 1.40 |

OrbitFlow's wall-clock is identical whether the workload shares prefixes or not
(289 s versus 291 s), because it cannot use the reuse at all. On the same
workload without prefix sharing it wins the token-delivery metrics by a wide
margin (median ITL 114 ms versus 2,985 ms, p99 320 ms versus 3,638 ms), so the
mechanism is effective.

That synthetic workload uses random-token prefixes, which suppresses reuse for
stock while leaving OrbitFlow unaffected. Repeating the comparison on real
multi-turn document QA (BookSum documents, 60,000 tokens each, growing per-turn
context, 94.4% measured hit rate for stock) reverses the outcome: stock reaches
61-64 ms median inter-token latency and 76.7 ms p99, better than OrbitFlow's
103.9 ms median, while OrbitFlow's p99 rises to 29,252 ms. `RESULTS.md` records
both campaigns. The deployment conclusion should follow the real-document
numbers: on traffic that carries prefix reuse, the caching OrbitFlow forgoes
costs more than its active-KV placement gains.

## Evidence boundary

The implementation and experiments establish the request-wise placement,
layer-transfer, migration, runtime-feedback, and output-FIFO paths on the
tested vLLM V1 configurations. They do not yet establish paper-equivalent
in-flight Pause/Resume or final-burst Token Deposit completion, and they do not
prove research priority, universal hardware/model generality, or superiority
over resident stock vLLM. `RESULTS.md` therefore reports negative baselines,
byte-validation scope, greedy near-tie differences, and Token Deposit tail
jitter alongside the positive request-wise-policy ablation.

Two measurement caveats bound every comparison recorded here. Output-hash
equality is not a correctness criterion: stock vLLM alone produces different
greedy hashes when only `max_num_seqs` changes (5/6 matched), because batch
composition changes floating-point accumulation order and greedy near-ties then
resolve differently. Byte validation of the transfers is the correctness
evidence. And vLLM's `Preemptions:` log line cannot be used to count
preemptions: `LoggingStatLogger.log()` calls `_update_stats()`, which resets
`num_preemptions` to zero, before the line's `> 0` guard reads it, so the line
never prints. Preemption counts in this repository come from direct
instrumentation of `Scheduler._preempt_request`.
