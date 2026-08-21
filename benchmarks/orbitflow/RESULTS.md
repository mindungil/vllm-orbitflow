# OrbitFlow V1 results on exact vLLM v0.25.1

This checkpoint evaluates OrbitFlow on the official `v0.25.1` commit
`752a3a504485790a2e8491cacbb35c137339ad34`, not a later vLLM `main`
snapshot. The original campaign includes the OrbitFlow commits through
`39a061b1d`; the follow-up Token Deposit evidence includes the output-path
completion described below. The runtime reports a development version because
the tagged tree has local feature commits; its source base and loaded extension
binaries are from the official 0.25.1 release.

## 70B deployment evaluation (2026-08-21)

A later campaign evaluates the whole OrbitFlow system as a deployment choice
rather than decomposing it into the paper's component ablation. It runs
Llama-3.1-70B-Instruct at TP=4 with `--gpu-memory-utilization 0.95` and no
artificial KV cap: model weights alone leave a measured 740,128-token envelope,
so pressure comes from the workload rather than from a configured budget. The
harness is vLLM's own `vllm serve` plus `vllm bench serve`, which reports
per-token inter-token latency percentiles; the repository's own benchmark script
records only one mean inter-token interval per request and cannot see the
distribution that Token Deposit exists to shape.

Workload: `prefix_repetition`, 65,536-token shared prefix, 512-token suffix,
64 output tokens, 18 requests at 1 req/s, two repetitions. The reuse axis is
`--prefix-repetition-num-prefixes`: 18 gives every request its own prefix,
2 makes nine requests share one.

Without prefix reuse:

| System | median TTFT | median ITL | p99 ITL | median TPOT | output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| stock | 230 s | 2,985 ms | 3,638 ms | 3,118 ms | 1.92 |
| native offload | 185 s | 2,917 ms | 3,709 ms | 3,128 ms | 1.95 |
| OrbitFlow | 291 s | **114 ms** | **320 ms** | **112 ms** | 1.53 |

With prefix reuse:

| System | median TTFT | median ITL | median E2E | output tok/s | cache hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| stock | 22.8 s | 47.5 ms | 26 s | 24.4 | 47.0% |
| native offload | 23.0 s | 47.6 ms | 27 s | 24.9 | 43.9% |
| OrbitFlow | 289 s | 114.5 ms | 320 s | 1.40 | 0.0% |

Three conclusions follow. OrbitFlow improves token delivery by more than an
order of magnitude when prefix reuse is absent, which is the regime its active-KV
placement targets. It gains nothing from reuse, so on reuse-bearing traffic the
prefix-caching it must forgo costs more than its placement gains. And vLLM's
native offloading tracks stock in both regimes, so OrbitFlow's contribution does
not duplicate what vLLM already provides; the two operate on different objects
(completed prefix blocks versus an in-flight request's active KV).

Throughput is never OrbitFlow's axis: it loses on output tokens per second in
every condition measured.

### Pressure sweep

A follow-up campaign holds the same envelope and sweeps concurrency, three
repetitions per cell, resetting the prefix cache before every run through
`POST /reset_prefix_cache?reset_external=true` (`VLLM_SERVER_DEV_MODE=1`).
Without that reset the second and third repetitions inherit a cache warmed by
the first: an 8-request stock cell fell from 120 s to 22 s purely from
repetition order, so any campaign that repeats identical prompts against a live
server must reset between runs or report only the first repetition.

Requests each carry a distinct 65,536-token prefix, so no reuse exists within a
run either.

| Requests | Working set | System | median TTFT | median ITL | p99 ITL | median TPOT | tok/s |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 262,144 (35%) | stock | 62.2 s | 44.8 ms | 3,606 ms | 842 ms | 2.13 |
| | | native | 62.7 s | 44.3 ms | 3,628 ms | 849 ms | 2.12 |
| | | OrbitFlow | 78.6 s | 114.7 ms | **232 ms** | **112 ms** | 1.48 |
| 8 | 524,288 (70%) | stock | 112.3 s | 2,698 ms | 3,598 ms | 2,100 ms | 1.65 |
| | | native | 113.1 s | 1,056 ms | 3,618 ms | 2,006 ms | 1.49 |
| | | OrbitFlow | 137.0 s | **114.9 ms** | **234 ms** | **112 ms** | 1.61 |
| 12 | 786,432 (106%) | stock | 159.3 s | 2,881 ms | 3,593 ms | 2,809 ms | 1.88 |
| | | native | 160.5 s | 2,908 ms | 3,615 ms | 2,830 ms | 1.69 |
| | | OrbitFlow | 190.0 s | **115.2 ms** | **238 ms** | **113 ms** | 1.35 |
| 18 | 1,179,648 (159%) | stock | 230.0 s | 2,989 ms | 3,642 ms | 3,119 ms | 1.98 |
| | | native | 232.0 s | 2,981 ms | 3,661 ms | 3,128 ms | 1.98 |
| | | OrbitFlow | 331.3 s | **114.7 ms** | **305 ms** | **113 ms** | 1.63 |

OrbitFlow's inter-token latency is flat across the whole sweep: 114.7 ms at 35%
occupancy and 114.7 ms at 159%, with p99 between 232 ms and 305 ms. Stock and
native degrade from 45 ms to about 2,990 ms over the same range, so the two
curves cross between 4 and 8 concurrent requests. Repetition spread is 115-115 ms
for OrbitFlow and 2,952-3,007 ms for stock at 18 requests, so the gap is far
outside run-to-run noise.

The cost is TTFT, which OrbitFlow loses at every point and by a widening margin
(26% slower at 4 requests, 44% at 18), and throughput, which it loses
everywhere.

### Real documents

The sweeps above use `prefix_repetition`, whose prefixes are random tokens. A
separate campaign replaces them with real text: BookSum documents truncated to
60,000 tokens, turned into multi-turn document QA where turn *k*'s prompt is the
document plus every earlier question and answer placeholder plus a new question.
Eighteen requests, 64 output tokens, 1 req/s, two repetitions, prefix cache
reset before each run. Reuse is set by how the turns are distributed: six
documents with three turns each, or two documents with nine turns each.

Six documents, three turns each:

| System | median TTFT | median ITL | p99 ITL | median TPOT | median E2E | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock | 19.5 s | 64.3 ms | 2,923 ms | 199 ms | 26.6 s | 30.8 |
| native offload | 19.8 s | 64.3 ms | 2,951 ms | 200 ms | 26.9 s | 30.5 |
| OrbitFlow | 156.7 s | 103.6 ms | 3,559 ms | 119 ms | 222.1 s | 2.59 |

Two documents, nine turns each:

| System | median TTFT | median ITL | p99 ITL | median TPOT | median E2E | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock | 12.7 s | 61.4 ms | **76.7 ms** | 56.8 ms | 15.9 s | 39.4 |
| native offload | 12.9 s | 63.1 ms | 80.3 ms | 57.2 ms | 16.1 s | 39.3 |
| OrbitFlow | 254.2 s | 103.9 ms | **29,252 ms** | 620 ms | 311.5 s | 1.96 |

Measured prefix cache hit rate was 94.4% for stock and native and 0.0% for
OrbitFlow in both conditions.

This inverts the synthetic result and is the more important finding. Multi-turn
document QA gives stock a 94.4% hit rate, so its inter-token latency collapses
to 61-64 ms and its p99 to 76.7 ms — better than OrbitFlow's 103.9 ms median on
the same workload. OrbitFlow's p99 reaches 29,252 ms in the nine-turn condition,
where the growing per-turn context is exactly what its placement is supposed to
handle. The synthetic sweep's order-of-magnitude inter-token win therefore holds
only where prefix reuse is genuinely absent; on realistic multi-turn traffic
stock wins every latency metric as well as throughput.

The gap between the two campaigns is a workload-selection effect, not a
measurement artifact: `prefix_repetition` prefixes are random tokens, which
suppresses reuse for stock while leaving OrbitFlow unaffected, so it flatters
OrbitFlow. Any deployment claim should be based on the real-document numbers.

### Parameter sensitivity

`num_resident_layers` (20/40/60 of 80) and `prefetch_distance` (1/3/5) were
swept on a 12-request, 32,768-token-prefix workload. Median inter-token latency
stayed within 116.9-118.4 ms across all six configurations. The planner
re-derives per-request residence each epoch, so these values act as bounds
rather than operating points, and the campaign's choice of 40 layers with
distance 3 does not handicap the system. p99 ITL ranged from 232 ms to 4,395 ms
on single runs, which is repetition noise rather than a parameter effect.

## Original campaign

The results support six distinct conclusions:

1. the V1 port executes real layer-wise CPU and NVMe offload, live residence
   migration, and TP=2 correctly on vLLM 0.25.1. Its normal contiguous path
   now submits all request runs for a layer through vLLM's batched DMA backend;
2. request-wise prefetch-distance selection gives a small repeatable advantage
   over the uniform-distance ablation on the heterogeneous long-decode workload;
3. stock vLLM remains substantially faster whenever the workload already fits
   in GPU KV memory. OrbitFlow is not an absolute throughput win in this setup.
   The 70B campaign above extends this: stock is faster on output tokens per
   second even when the workload does *not* fit, so throughput is not an axis
   OrbitFlow competes on at any pressure measured here;
4. the completed EngineCore Token Deposit paces real outputs at their requested
   TBT and feeds the measured backlog into subsequent placement epochs.
5. vLLM's independent V1 CPU OffloadingConnector is nearly throughput-neutral
   on the no-reuse runs and substantially outperforms the current OrbitFlow
   data path. A separate repeated-prefix run confirms its real restore path and
   quantifies the benefit when its cross-request reuse semantics apply.
6. a byte-validated forced-offload run also succeeds on Qwen2.5-7B-Instruct,
   so the port is not tied to Llama's layer count or KV-head geometry.

## Setup and method

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB per GPU;
- NVIDIA kernel/user-space driver: 580.159.03, selected with the repository
  wrapper;
- model: `NousResearch/Meta-Llama-3.1-8B-Instruct`, BF16;
- prompts: deterministic request-specific varied token IDs, greedy decoding,
  prefix caching disabled;
- performance workload: six prompts cycling through 8K/16K/32K input tokens,
  128 output tokens, TP=1, 8 GiB planner capacity, 64 GiB CPU capacity;
- correctness runs use `--validate-transfers`, which synchronizes H2D/D2H and
  is therefore excluded from performance comparisons;
- each performance treatment ran in a fresh process. Three repetitions were
  run per mode and treatment order was rotated.

The stock and native raw performance files are
`results/orbitflow/v0251-long128-{baseline,native-offload}-r{1,2,3}.json`.
The final OrbitFlow files, measured after enabling batched DMA and reusable
pinned descriptor buffers, are
`results/orbitflow/v0251-batchdma-pooled-long128-{uniform,request-wise}-r{1,2,3}.json`.
The p95 TBT below is the p95 across the six requests' mean TBT values. Earlier
`v0251-long128-{uniform,request-wise}` results used one `Tensor.copy_` per
contiguous run and are superseded for performance reporting.

## Heterogeneous long-decode ablation

| Mode | Output tok/s (r1, r2, r3; median) | Median TBT ms | p95 TBT ms | Median TTFT ms | SLO violations |
|---|---:|---:|---:|---:|---:|
| Stock baseline | 68.265, 68.407, 68.284; **68.284** | **33.108** | **49.595** | **4,252.449** | 0 |
| vLLM native CPU offload | 67.959, 67.873, 67.539; **67.873** | **36.782** | **48.576** | **4,325.151** | 0 |
| Uniform distance | 26.794, 26.497, 26.509; **26.509** | **176.387** | **214.954** | **6,093.159** | 0 |
| Request-wise distance | 27.003, 26.951, 27.016; **27.003** | **170.663** | **214.064** | **6,467.732** | 0 |

Relative to the uniform-distance ablation, request-wise selection delivered
1.86% higher median output throughput, 3.25% lower median TBT, and 0.41% lower
request-level p95 TBT. Median TTFT was 6.15% higher, so the policy did not
improve every latency dimension. All 18 uniform outputs matched the original
stock hashes. Request-wise matched 15/18; the same transfer path passed full
byte validation, so the three greedy differences are reported as
batch-shape/near-tie differences rather than silently counted as corruption.

Relative to stock vLLM, request-wise OrbitFlow was 60.46% slower in output
throughput and had materially higher TBT. This is policy-ablation evidence,
not evidence that offloading should be enabled for a workload that fits.

The independent native offload connector was only 0.60% below stock and was
151.35% faster than request-wise OrbitFlow. All 18 native-offload outputs
matched the corresponding baseline hashes. Each native repetition reported
15,032,385,536 stored bytes, but no load counter. The benchmark does not reuse
those prefixes, so this isolates connector/store overhead and is not a matched
test of eviction recovery or of LayerKV.

## Correctness and pressure matrix

| Run | Configuration and purpose | Outcome |
|---|---|---|
| Batched-DMA forced offload | 2K prompt, 4 outputs, 16/32 nominal resident layers, 0.14 GiB planner cap, byte validation | vLLM `swap_blocks_batch` submitted 8,388,608 bytes per observed H2D/D2H layer call; output hash matched stock and no transfer error occurred |
| Batched-DMA mixed long context | 8K/16K/32K × 6, 8 outputs, full transfer validation | Completed all requests; observed 33,554,432-byte H2D/D2H layer submissions and no byte mismatch. Validation-induced SLO failures make latency unusable |
| Forced CPU offload | 2K prompt, 4 outputs, 0.125 GiB planner capacity, byte validation | Completed; output hash matched the resident control; no transfer error |
| Mixed long-context validation | 8K/16K/32K × 6, 8 outputs, completed-prefix H2D and layer-local D2H validation | Completed all requests; no transfer error. Latencies are invalid for performance because validation synchronizes every transfer |
| Severe 32K pressure | 32K × 6, 128 outputs, 3 GiB planner capacity, one runnable request at a time | Baseline, uniform, and request-wise completed; all 12 OrbitFlow output hashes matched baseline; zero 600 ms TBT-SLO violations |
| Native offload pressure control | Same 32K × 6 workload with vLLM CPUOffloadingSpec | 31.298 output tok/s versus stock 31.720 (1.33% lower); all six hashes matched; 12,884,901,888 bytes stored, but no load metric was emitted |
| Second model architecture | Qwen2.5-7B-Instruct, 4K × 2, 8 outputs, 14/28 nominal resident layers, 0.20 GiB planner cap, byte validation | Completed with PAUSE/RESUME and multiple placement epochs; both hashes matched stock; no transfer error; zero 1 s TBT-SLO violations |
| Tensor parallel | TP=2, 8K/12K × 4, 16 outputs, 1 GiB planner capacity, byte validation | Both ranks performed matching migration/force-load actions; all four hashes matched TP=2 baseline; no transfer error |
| NVMe tier | 8K × 1, 8 outputs, 0.04 GiB CPU cache, 2 GiB NVMe budget, byte validation | Spilled 8 arenas totaling 269,484,032 bytes, reloaded them, matched baseline hash, and met the 2 s TBT SLO |

Preemption counts in this section were read from vLLM's `Preemptions:` log
line, which never prints: `LoggingStatLogger.log()` resets `num_preemptions`
inside `_update_stats()` before the line's `> 0` guard reads it. Any statement
below that infers "no preemption occurred" from that line is unsupported.
Direct instrumentation of `Scheduler._preempt_request` on a 2.0 GiB envelope
with 4x5000-token prompts and 2048 output tokens recorded one preemption and
6,064 recomputed tokens, so V1 does preempt and recompute under pressure.

An exploratory 8K × 16 high-concurrency pair (`v0251-preemption8k-*`) did
not trigger native KV transfer counters: stock and native delivered 114.465
and 114.044 output tok/s, respectively. Thirteen of 16 greedy output hashes
matched; three changed with the connector-induced batch schedule. Because no
store/load event occurred and transfer validation was not enabled, this pair
is retained as a negative stress result and is not used as preemption,
restore-path, or correctness evidence.

## Native save-and-restore control

`--reuse-rounds 2` submits the identical 8K × 4 batch twice in one engine.
This is the native connector's intended completed-prefix reuse case; it is not
the same mechanism as OrbitFlow's within-request active-KV placement. Three
repetitions were run, with the three modes rotated across identical GPUs for
the two follow-up repetitions. These are therefore a systems control, not an
apples-to-apples policy ablation.

| Mode | Output tok/s (r1, r2, r3; median) | Median TTFT ms | Median TBT ms | Median E2E ms | SLO violations |
|---|---:|---:|---:|---:|---:|
| Stock baseline | 36.802, 36.686, 36.671; **36.686** | **1,322.570** | **26.635** | **1,722.606** | 0 |
| vLLM native CPU offload | 59.970, 59.656, 60.147; **59.970** | **464.517** | **13.884** | **1,047.820** | 0 |
| Request-wise OrbitFlow | 31.452, 31.146, 30.519; **31.146** | **1,386.135** | **40.670** | **2,025.300** | 0 |

Every native repetition records 4,294,967,296 stored bytes and a real load:
3,221,225,472 bytes in r1 and 2,147,483,648 bytes in r2/r3. Median native
throughput was 63.47% above stock recomputation and 92.54% above request-wise
OrbitFlow. Native matched 22/24 paired stock hashes and was internally stable
for all 12 prompt pairs between its first and restored rounds. Request-wise
OrbitFlow matched 23/24 paired stock hashes. The few cross-mode differences are
consistent with the documented greedy near-tie/batch-shape caveat; native
transfer byte validation is not exposed by this harness, so these runs are
restore-path and performance evidence rather than a byte-level correctness
proof.

This experiment also exposed a benchmark bug: `queued_ts` can be reset when a
request is re-queued. E2E is now computed as arrival-based TTFT plus decode
time, matching vLLM's metric definition; every recorded E2E is at least TTFT.

## Cross-model correctness

The raw files `v0251-qwen25-7b-{baseline,request-wise-validated}.json` use
Qwen2.5-7B-Instruct (`Qwen2ForCausalLM`), whose 28 layers, hidden size 3,584,
28 attention heads, and 4 KV heads differ from the 32-layer Llama setup. With
the planner capped at 0.20 GiB, OrbitFlow selected 19 then 14 resident layers,
paused the second request under pressure, resumed it, and completed both
outputs with hashes identical to stock. Transfer validation was enabled and
raised no byte mismatch. Its 4.938 output tok/s is not compared with the stock
36.891 output tok/s because validation deliberately synchronizes every copy;
this is architecture-generalization correctness evidence only.

## Token Deposit completion

July 24 follow-up runs isolate the previously missing paper component.
Their raw files are `v0251-token-deposit-{baseline,request-wise}.json` and
`v0251-token-deposit-offload-{baseline,validated}.json`. The token-level
AsyncLLM traces are `v0251-token-trace-{baseline,request-wise}.json`.

| Run | Configuration | Observed mean TBT | Outcome |
|---|---|---:|---|
| Resident control | 1K prompt, 16 outputs, stock vLLM | 11.50 ms | Reference output hash |
| Resident Token Deposit | Same request, 50 ms emission SLO, all 32 layers resident | 49.86 ms | Request-level mean passed; hash matched control; planner log observed backlog 0 → 1 → 4 → 7 → 11 tokens |
| Forced-offload control | 2K prompt, 4 outputs, stock vLLM | 11.55 ms | Reference output hash |
| Forced-offload Token Deposit | 16/32 layers resident, 0.14 GiB cap, byte validation, 500 ms emission SLO | 469.33 ms | 0 violations; hash matched control; no validation error |

The first emitted token is also deposited, matching the original
`DelaySimulator`; therefore TTFT increases by approximately one emission
interval. These are functional pacing/correctness checks, not throughput wins.
They establish that generation proceeds ahead of delivery and that the real
queue depth, rather than caller-supplied synthetic slack, reaches the planner.

The token-level trace prevents an overly strong interpretation of the mean:
baseline mean/p95/max ITL was 11.46/11.62/11.72 ms, while Token Deposit was
49.80/52.28/54.21 ms. Eight of 15 deposited intervals exceeded a strict 50 ms
threshold (several only by timer jitter). Thus the current result demonstrates
cadence control, not a hard per-token deadline guarantee. Reporting only the
49.86 ms request mean and zero request-level violations would hide this tail.

The pressure runs exposed and fixed two liveness defects:

- a newly selected waiting request could not allocate because a PAUSE victim
  retained its physical KV blocks; admitted requests are now protected from
  logical eviction until they make progress and release those blocks;
- when even one request could not fit the configured planner capacity, the
  planner returned an all-paused placement and replanned forever; it now fails
  immediately with a capacity error.

## Stage 1 asynchronous-planner smoke

The Stage 1 split adds the paper's one-decode-step-ahead CPU planner. The raw
files are `stage1-async-dynamic-smoke.json`, its stock control
`stage1-async-dynamic-smoke-baseline.json`, and
`stage1-async-dynamic-smoke-planner.json`.

Four requests with alternating 2K/3K prompts and 16 output tokens arrived at
fixed Poisson offsets 0, 18.61, 32.79, and 38.25 ms. The OrbitFlow run used a
0.5 GiB planner budget and transfer validation. Three requests were held while
their compatible placement was computed, one completed plan became stale and
was discarded, and all four requests subsequently completed. All four output
hashes matched the stock V1 control and no transfer-validation error occurred.

After the synchronous 0.58 ms initial plan, seven solves ran on the
`orbitflow-planner_0` thread. Non-empty background solves took 0.77--5.48 ms;
five consumed plans waited only 0.0017--0.0031 ms on the scheduler thread. This
is functional transition evidence, not a performance comparison: transfer
validation synchronizes the OrbitFlow path and the 1,000 ms SLO was selected
as a correctness margin. A profile-mismatch transition and repeated overhead
distribution remain Stage 1 acceptance items.

## Stage 1 Dynamic Heuristic baseline smoke

`stage1-dynamic-heuristic-smoke.json` and its planner trace exercise the
paper's `DistNSingle`/Dynamic Heuristic mapping on the same four-request
Poisson schedule. The greedy uniform policy replanned every decode iteration,
never paused an active request, and admission-deferred the fourth request
until capacity became available. All four requests completed with transfer
validation enabled. Their four output hashes exactly match
`stage1-async-dynamic-smoke-baseline.json`.

The trace identifies `planning_policy=dynamic_heuristic` and
`enable_pause_resume=false`. It contains 38 solves, 37 submissions, 29
consumptions, seven discarded stale plans, and zero scheduler waits classified
as blocked. Successful solve time ranged from 0.031 to 1.821 ms (median 0.787
ms, trace-index p95 1.353 ms). This is correctness and policy-boundary evidence,
not a headline baseline result; the 1,000 ms SLO and transfer validation were
chosen for a smoke test.

## Stage 1 TP=4 correctness gate

The paired raw files `stage1-tp4-baseline.json` and
`stage1-tp4-validated.json` use the pinned Llama-3.1-8B revision, four RTX PRO
6000 Blackwell GPUs, alternating 8K/12K prompts, four requests, and eight
output tokens. Both manifests report a clean tracked tree and zero untracked
files. All four OrbitFlow output hashes exactly match the TP=4 stock control.

The OrbitFlow run used a 1 GiB planner budget, the legacy four-bank staging
implementation, transfer validation, and live residence migration. H2D and D2H were executed on TP
ranks 0--3; all four ranks completed demotion deposits and later force-loaded
promoted layers before the scheduler advanced migration state. No rank raised
a validation error. This closes the paper's TP=4 correctness gate; validation
synchronization means the 2.17 output tok/s result is not a performance point.

Both stock and OrbitFlow TP=4 processes emitted the same V1 multiprocessing
shutdown warning about workers exceeding the grace period and leaked
resource-tracker objects after the result had been written. It is recorded as
a shared V1/TP integration limitation, not attributed to OrbitFlow.

## Stage 1 campaign calibration and dynamic correctness

The declarative Stage 1 campaign now has 36 clean resident-profile runs:
1K/8K/32K/65K prompts, 1,024 generated tokens, seeds 101/202/303, and TP=1/2/4.
Every rank receives exactly 12 GiB of physical V1 KV cache. Fits are separated
by TP rather than pooling measurements across hardware configurations:

| TP | A (seconds/token) | B (seconds) | R² | observations |
|---:|---:|---:|---:|---:|
| 1 | 8.7165477e-8 | 0.01144770 | 0.99718 | 12,276 |
| 2 | 4.3140666e-8 | 0.00689523 | 0.98771 | 12,276 |
| 4 | 2.6149004e-8 | 0.00511454 | 0.92686 | 12,276 |

The coefficients, model revision, TP, KV budget, generating commit, and all 12
source-result SHA-256 values are committed in one profile JSON per TP. The
benchmark rejects a profile whose model, revision, TP, or KV budget differs
from the run and records the selected profile's SHA-256 in its manifest.

A separate six-run dynamic correctness suite submits eight requests on a
seeded Poisson schedule and compares eager stock V1 with the then-configured,
byte-validated request-wise treatment at TP=1/2/4. That treatment enabled the
Pause-Resume and Token Deposit switches, but it did not exercise the paper's
in-flight victim block-release path or final-burst completion semantics. It is
therefore transfer/integration evidence rather than final complete-OrbitFlow
evidence. Physical and planner KV budgets are both 12 GiB per rank. Eager mode
is gate-only and prevents a hidden stock FULL CUDA-graph versus OrbitFlow
PIECEWISE-graph comparison. Publication runs retain the real PIECEWISE
connector path.

All 678 requested output tokens completed in every treatment, every per-run
idle-GPU/environment manifest passed, and no transfer validator raised an
error. Paired greedy hashes matched 7/8, 7/8, and 6/8 at TP=1, TP=2, and TP=4.
An additional identical stock-eager TP=1 repeat matched the first stock run
8/8, so the cross-policy differences are not dismissed as generic run-to-run
nondeterminism. The first differing token occurred at positions 35/61,
57/80, and (for TP=4) 30/61 and 1/39. Exact transfer bytes and output lengths
therefore pass, while bit-identical generated trajectories do not; batch-shape
and recomputation numerical effects are a plausible explanation, not a proven
one.

The gate requests a 40 ms TBT and uses the pinned 2.5 deposit ratio, producing
a 100 ms release cadence. Timer/IPC jitter around that boundary caused
312/331/318 strict interval violations and token-level attainment
0.534/0.506/0.525 at TP=1/2/4. This deliberately exposes that Token Deposit is
cadence control rather than a hard deadline guarantee; headline SLO results use
calibrated profiles and report the same strict tails.

TP=1/2/4 planner traces contain 28/26/31 solves, 4/5/3 stale-plan discards,
and zero solver errors. Solve median/p95/max was
8.73/101.44/101.47 ms, 5.22/100.93/101.12 ms, and
5.11/100.80/101.21 ms respectively. Submit-to-terminal median was
60.18/38.28/34.32 ms; blocked consumes were 0/8/7. These runs deliberately
synchronize transfer validation and pace outputs, so the distributions are
correctness-path evidence rather than publication performance.

The artifact's `arrival_time` values are scheduler-step indices in the legacy
engine, not seconds. Stage 1 therefore preserves artifact request order and
lengths but regenerates seeded wall-clock arrivals. Treating legacy step counts
as seconds on Blackwell/V1 would make offered load depend on the prototype's
engine speed and would not be a defensible cross-architecture replay.

## LLaMA 3.1 70B model-family gate

The paper's larger model family is covered by the pinned
`NousResearch/Meta-Llama-3.1-70B-Instruct` revision
`d50656ee28e2c2906d317cbbb6fcb55eb4055a84`. Four dynamic correctness runs
exercise stock and byte-validated OrbitFlow at TP=2/4. Every treatment
completed all 187 generated tokens with no strict ITL violation and full
request-level TBT attainment. Paired greedy hashes matched 1/4 requests at
TP=2 and 3/4 at TP=4; as with the 8B gate, the mismatches are disclosed as
cross-policy scheduling/kernel near-ties rather than transfer corruption.

The validated TP=2 planner trace contains 13 successful solves, 12 submits,
10 consumes, one correctly discarded stale plan, and no solver error. Its
solve median/p95/max was 42.67/102.27/102.29 ms, scheduler-wait
median/p95/max was 0.0051/38.66/38.82 ms, and submit-to-terminal
median/p95/max was 69.70/103.05/103.10 ms. The TP=4 result was written before
the shared V1 multiprocessing teardown path prevented the planner trace from
flushing, matching the already disclosed TP=4 limitation.

Separate resident calibration uses 1K/8K/32K/65K prompts, 512 generated
tokens, seeds 101/202/303, and 12 GiB of physical KV cache per rank:

| TP | A (seconds/token) | B (seconds) | R² | observations |
|---:|---:|---:|---:|---:|
| 2 | 1.0687453e-7 | 0.05152894 | 0.98868 | 6,132 |
| 4 | 6.8948345e-8 | 0.03019453 | 0.98579 | 6,132 |

All 24 calibration runs completed 512 tokens with no strict ITL violation.
The two committed profile JSON files bind these coefficients to the model
revision, TP, per-rank KV budget, GPU architecture, generating commit, and the
SHA-256 of every source result. This is a model-family correctness and
calibration gate, not a claim that every 8B headline sweep was duplicated at
70B.

## Test evidence

- OrbitFlow unit/regression suite after the Stage 1 split: 93 passed;
- vLLM core scheduler/KV regression selection: 192 passed after fixing generic
  connector hook detection, after the EngineCore output-path change, and after
  the batched-DMA change;
- Ruff checks passed for all Python files changed in the final audit.

Failure injection covers a Gurobi timeout with no incumbent and capacity-only
liveness fallback, an asynchronous solver exception, a batched-DMA exception,
abort with deposited output still queued, and shutdown while a background plan
is outstanding. Exceptions are propagated rather than converted into a
successful placement or transfer, and shutdown waits for the in-flight plan
before flushing its trace.

## What this does and does not establish

The mechanism-by-mechanism mapping and intentional V1 semantic differences are
recorded in [PAPER_AUDIT.md](PAPER_AUDIT.md).

The experiments establish implementation feasibility and correctness on the
tested v0.25.1 configurations, including TP and a real NVMe spill/reload path.
They also isolate a positive request-wise policy effect over a uniform policy.
They do not by themselves establish research priority or universal novelty,
and they do not show an absolute performance advantage over resident stock
vLLM or its native CPU-offload connector. Publication-quality superiority
claims still require repeated matched save-and-restore trials with confidence
intervals and clearly aligned cache semantics, broader model and hardware coverage,
and direct runnable comparisons against contemporary KV-offload systems.
