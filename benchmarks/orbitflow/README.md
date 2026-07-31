# OrbitFlow V1 long-context evaluation

포팅 구조, 논문 메커니즘 대응, 수정 이력, 모든 실험·테스트와 한계를 합친
한국어 단일 보고서는 [V1_PORTING_REPORT_KO.md](V1_PORTING_REPORT_KO.md)에
정리되어 있다.

Run each mode in a fresh process so model initialization and KV state cannot
leak between treatments. The NVIDIA wrapper is required on hosts whose loaded
kernel module differs from the system user-space driver.

```bash
COMMON="--model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --prompt-pattern varied --prompt-lengths 8192,16384,32768 \
  --num-prompts 6 --output-len 128 \
  --max-model-len 65536 --num-resident-layers 16 \
  --num-staging-banks 4 --prefetch-distance 3 \
  --gpu-capacity-gb 8 --cpu-cache-gb 64"

tools/orbitflow/run_with_nvidia_userspace.sh .venv/bin/python \
  benchmarks/orbitflow/benchmark_long_context.py $COMMON \
  --mode baseline --output results/orbitflow/baseline.json
tools/orbitflow/run_with_nvidia_userspace.sh .venv/bin/python \
  benchmarks/orbitflow/benchmark_long_context.py $COMMON \
  --mode native-offload --output results/orbitflow/native-offload.json
tools/orbitflow/run_with_nvidia_userspace.sh .venv/bin/python \
  benchmarks/orbitflow/benchmark_long_context.py $COMMON \
  --mode uniform --output results/orbitflow/uniform.json
tools/orbitflow/run_with_nvidia_userspace.sh .venv/bin/python \
  benchmarks/orbitflow/benchmark_long_context.py $COMMON \
  --mode request-wise --output results/orbitflow/request-wise.json

.venv/bin/python benchmarks/orbitflow/compare_results.py \
  results/orbitflow/{baseline,native-offload,uniform,request-wise}.json
```

The paper's five offload baselines are first-class modes: `deepspeed`,
`flexgen`, `flexgen-plus`, `slo-aware`, and `dynamic-heuristic`. They share the
OrbitFlow V1 transfer path but preserve the paper's static, batch-boundary, or
iteration-boundary reconfiguration rules. See [BASELINES.md](BASELINES.md) for
the source-artifact mapping, the required offline FlexGen choice, and exact
component-ablation switches.

`native-offload` selects vLLM's independent `OffloadingConnector` with
`CPUOffloadingSpec` and uses `--cpu-cache-gb` for its pinned-host budget. It is
a systems baseline, not a LayerKV implementation.

Pass `--reuse-rounds 2` (or more) to submit the identical batch sequentially
within one engine process. For native offload this exercises completed-prefix
store and subsequent CPU-to-GPU restore; use the emitted `kv_offload_load_bytes`
metric to prove the read path actually ran. The default is one round.

The comparator accepts repeated files for each mode and reports medians, so a
completed campaign can also be summarized with the stock/native
`v0251-long128-*-r*.json` files and the final OrbitFlow
`v0251-batchdma-pooled-long128-*-r*.json` files.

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

OrbitFlow's normal contiguous transfer path groups every request run for the
current layer into one vLLM `swap_blocks_batch` submission. On CUDA 12.8+ the
backend uses `cuMemcpyBatchAsync`; reusable pinned descriptor buffers avoid
allocating pointer lists on every layer. `--disable-transfer-coalescing`
splits runs into block-sized descriptors but still submits those descriptors
as one batch per layer.

Pass `--request-tbt-slos 300,400,600` to cycle heterogeneous per-request SLOs;
the values are forwarded in each request's KV-transfer metadata and are also
used to score measured violations. Baseline mode records the same SLOs without
forwarding connector metadata.

Pass `--enable-token-deposit` to exercise the real EngineCore output FIFO.
Produced tokens continue to accumulate while the frontend receives them at
the configured per-request TBT SLO. `--token-deposit-slo-ratio` scales that
interval and defaults to `1.0`; the original OrbitFlow experiment harness used
`2.5`. This treatment intentionally changes TTFT/E2E latency and should not be
mixed into the uniform-vs-request-wise throughput ablation unless all compared
OrbitFlow modes enable it.

Add `--stream-token-trace` to use AsyncLLM DELTA streaming and record each
token's frontend receipt time. This is the required measurement for strict ITL
claims: the default final-output benchmark only derives a request-level mean
from first/last timestamps and can hide individual late intervals.

Stage 1 dynamic-arrival runs use the same streaming path. The default gamma
renewal with `CV=1` is a continuous-time Poisson process. The
`--arrival-distribution lognormal` option reproduces the original artifact's
CV sensitivity family; both families preserve the requested mean rate. For
example:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 \
.venv/bin/python benchmarks/orbitflow/benchmark_long_context.py \
  --model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --revision <pinned-model-commit> \
  --mode request-wise --stream-token-trace \
  --trace-file benchmarks/orbitflow/traces/trace_mix4_all.json \
  --trace-length-scale 6 \
  --num-prompts 32 --arrival-rate-rpm 2 --arrival-cv 1 \
  --slo-profile-a <seconds-per-token-slope> \
  --slo-profile-b <seconds-intercept> --slo-scale 1.5 \
  --enable-token-deposit \
  --planner-trace results/orbitflow/stage1-planner.json \
  --output results/orbitflow/stage1-dynamic.json
```

The vendored trace supplies the original artifact's ShareGPT-derived
input/output lengths. The source artifact SHA-256 is
`c3a7abd21e7273ee195901a397df5cde9f10cbef7bb45add04a6258c75b7a4e5`;
the whitespace-normalized vendored JSON SHA-256 is
`4ce13ff431d8c491d21a5ae413079b0b9e9e8fcd8416dc5129077bd32af69876`.
`--trace-length-scale 6` applies the paper's 6x scaling to both dimensions;
the exact multiplier and trace hash are recorded in every result. The harness
creates a fresh deterministic arrival schedule from `--seed`, submits each
request at its wall-clock deadline, and records planned and actual submission
offsets.

Artifact `arrival_time` values are legacy engine decode-step indices, not
seconds: the prototype increments `cumulative_steps` once per `engine.step()`.
Replaying those values as wall-clock time on V1 and a different GPU would make
offered load depend on the old engine's speed. Stage 1 therefore preserves
request order and lengths while regenerating wall-clock arrivals from a seeded
renewal process.

For paper-parity runs, `--slo-profile-a` and `--slo-profile-b` must come from
a stock-resident V1 profile on the same model, TP, and GPU architecture. The
harness computes each request's SLO as
`1000 * slo_scale * (A * (input + output) + B)` milliseconds, matching the
artifact's per-request self-normalization without reusing Ampere coefficients.
The result manifest includes the command, git commit/dirty state, pinned model
revision, Python/vLLM/PyTorch/CUDA versions, GPU names, seed, and warmup policy.
Planner traces contain machine-readable submit, solve, consume/wait, stale-plan,
and error events.

See `STAGES.md` for branch separation and `STAGE1_ACCEPTANCE.md` for the
publication gate. A dynamic harness being present is not evidence that a sweep
has been completed; only committed raw results count toward that gate.

Before a publication run, validate the exact branch, upstream ancestry, clean
tree, pinned trace/model snapshot, four Blackwell GPUs, memory, kernel/userspace
driver alignment, and sampler setting. A userspace wrapper is only needed while
the host has an unavoidable driver mismatch; an aligned system driver should be
used directly:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 \
.venv/bin/python tools/orbitflow/validate_stage1_environment.py \
  --output results/orbitflow/stage1-environment.json
```

The complete, reviewable matrix is declared in `stage1_campaign.json`. Inspect
expanded commands without starting GPUs, or execute one suite after the clean
preflight passes:

```bash
.venv/bin/python tools/orbitflow/run_stage1_campaign.py --suite correctness
.venv/bin/python tools/orbitflow/run_stage1_campaign.py \
  --suite correctness --execute
```

The paper's 70B evaluation has a separate `stage1_70b_campaign.json`. It pins
its own model snapshot and keeps TP=2/4 correctness and resident calibration
separate from the 8B headline campaign. It also declares a TP=4 comparative
8K/32K/128K context sweep over FlexGen+, Dynamic Heuristic, and complete
OrbitFlow at both calibrated tight and loose SLO scales.
The preflight derives the requested snapshot's complete safetensor shard list
from its pinned index and fails on any missing shard.
TP=4 is deliberately ordered last because this vLLM/driver combination can
lose CUDA visibility during TP=4 multiprocessing teardown after the result is
already written; placing TP=4 in the middle would contaminate later runs.

Publication suites use a versioned `--slo-profile-file` produced from the
resident calibration. Its coefficients are loaded before validation, its
SHA-256 is recorded in every result manifest, and inline coefficient overrides
are rejected. The runner refuses unresolved placeholders and raw-result
overwrites, and writes a campaign index with every command and exit status.
The suite-level preflight is retained as
`environment__<suite>__preflight.json`, an ignored run artifact, so refreshing
environment evidence cannot modify a historical tracked environment file before
the benchmark records source-tree cleanliness. The campaign index records this
path, while every result still requires its own audited `__environment.json`.
It also requires an empty NVIDIA compute-process list both at suite start and
immediately before every individual run, recording a per-run environment
manifest. This fails closed if another user's job starts between repetitions.
Each benchmark's combined stdout/stderr is retained in a sibling
`__console.log`; on failure the runner also prints its final 120 lines so a
late EngineCore traceback cannot be lost to terminal truncation.

Independent correctness runs may use all four GPUs without weakening the preflight.
Set one numeric physical GPU in `CUDA_VISIBLE_DEVICES` for each process and
split the expanded run list with `--shard-count 4 --shard-index 0..3`. The
validator still qualifies all four physical GPUs and the driver stack, but its
idle check is scoped to the GPU assigned to that shard. TP=2 uses two shards
with disjoint pairs; TP=4 remains a single unsharded process. Every shard has a
separate environment manifest and campaign index, and `--skip-existing` makes
the same command restartable without overwriting raw evidence.

Sharding is not permission to co-run publication performance measurements.
CPU-offload workloads can contend for PCIe host bridges and NUMA memory even
when their CUDA devices are disjoint. Publication runs remain serial unless a
separate interference study establishes equivalent throughput and latency. On
the qualified four-GPU server all devices report NUMA node 0, so Stage 1
performance runs are intentionally serial; shards are limited to non-timing
correctness work and operational pilots whose outputs are not reported.
The runner enforces this by default. `--allow-performance-sharding` exists only
for a server on which a separate interference study has qualified concurrent
CPU-offload measurements; using it becomes part of the campaign index.

The publication matrix declares 384 8B runs and 82 70B runs. It treats
OrbitFlow as the complete request-wise policy with Pause-Resume and Token
Deposit enabled. Its component sequence is
Batch-Uniform without Pause-Resume, Request-Wise without Pause-Resume,
Request-Wise with Pause-Resume, and finally Request-Wise with both
Pause-Resume and Token Deposit. That sequence is repeated at the tight and
loose campaign SLO scales. Headline and context/batch/burstiness/TP sensitivity
runs use the final treatment; the partial request-wise policy is not mislabeled
as the complete system.

The implementation now deposits an in-flight victim on every TP rank, releases
its resident/staging GPU blocks, restores fresh blocks without recomputation,
and flushes the remaining Token Deposit FIFO when generation finishes. The
correctness suite contains explicit TP=1/2/4 physical-pause transactions and
batch-shape-matched stock controls. The full matrix is rerun from one clean
freeze commit; pre-freeze results are not mixed into the final tables.

The sensitivity figures are comparative rather than OrbitFlow-only. Context,
batch-size, and burstiness pair complete OrbitFlow with FlexGen+ and Dynamic
Heuristic. TP=2/4 additionally includes SLO-aware uniform placement. The
pre-existing OrbitFlow-only suite names are retained so completed raw results
remain immutable; the `*-comparative` suites add only the missing treatments.

The short correctness gate uses a 40 ms requested TBT SLO. With the pinned
2.5 Token-Deposit ratio this becomes a 100 ms output-release interval: long
enough to exercise a real deposited-token backlog and deferred finish, but
without turning the semantic gate into a multi-hour pacing run. Publication
SLO sweeps continue to use the calibrated resident profiles rather than this
gate-only value.
Both correctness controls use eager execution so stock and OrbitFlow do not
silently compare FULL CUDA graphs against the connector's required PIECEWISE
graph mode. Publication runs retain the real PIECEWISE OrbitFlow path.

The headline/component matrix uses the 3x trace. Its 147,027 aggregate output
tokens require about 9.0 GiB even at the planner's minimum 50% resident
placement, leaving bounded prompt/headroom inside the equal 12 GiB
physical/planner KV budgets. The earlier 6x draft required about 18.0 GiB at
that same mathematical minimum and therefore made every no-Pause treatment
incapable of completing; it was not a valid ablation or baseline comparison.
The declared `--max-model-len 98304` remains common across treatments and does
not truncate any request. The 8x context endpoint reaches 126,576 tokens and
uses matched 16 GiB physical/planner budgets plus a separately calibrated
16 GiB SLO profile; it is the explicit 128K sensitivity condition.

`--vllm-kv-cache-gb` fixes the engine's physical KV allocation in bytes for
stock, native, baseline-policy, and OrbitFlow modes. Paper comparisons use this
alongside OrbitFlow's equal `--gpu-capacity-gb` planner budget so the 96 GiB
Blackwell cards do not silently give controls a larger KV capacity. Context
sensitivity raises both budgets together when a single sequence requires it.

Raw result validation, resident-profile fitting, repetition distributions, and
deterministic bootstrap median intervals are produced from one command:

```bash
.venv/bin/python tools/orbitflow/summarize_stage1_results.py \
  --input results/orbitflow/stage1-campaign \
  --output results/orbitflow/stage1-campaign/summary.json
```

Versioned SLO profiles are generated directly from clean calibration results;
the builder checks exact prompt/seed coverage, completed token counts,
model/revision/commit/TP/KV/GPU agreement, fit quality, and source hashes. For
the 16 GiB TP=1 context profile:

```bash
.venv/bin/python tools/orbitflow/run_stage1_campaign.py \
  --suite calibration-tp1-kv16 --execute --skip-existing
.venv/bin/python tools/orbitflow/build_slo_profile.py \
  --input results/orbitflow/stage1-campaign \
  --result-prefix calibration-tp1-kv16__resident-v1__ \
  --output benchmarks/orbitflow/profiles/blackwell-v1-llama31-8b-tp1-kv16.json \
  --profile-id blackwell-v1-llama31-8b-tp1-kv16g-20260728 \
  --expected-count 12 \
  --expected-prompt-lengths 1024,8192,32768,65536 \
  --expected-seeds 101,202,303
```

The builder refuses to overwrite an existing profile, so a changed calibration
must receive a new versioned path or be reviewed explicitly.

Calibration and publication use two adjacent provenance commits. The first
commit freezes the engine code used by every resident calibration. Each profile
records that calibration commit and the SHA-256 of all twelve source results.
The next commit adds only the generated profiles and becomes the publication
freeze used by correctness and performance runs. This avoids the impossible
self-reference that would result from asking a profile to name the commit that
already contains that profile.

The default minimum fit quality is R-squared 0.90. The 8B TP=4 profile on this
server uses a declared 0.85 minimum and records its observed value because the
four prompt-length groups are individually repeatable but mildly nonlinear over
the full 1K--64K range. This exception is not selected by rerunning until a
threshold passes; all three seeds are retained, the observed fit is reported,
and the tight publication SLO remains 1.5 times the resident estimate.

Final campaign completeness is proven against both declarative specs rather
than inferred from a file count:

```bash
.venv/bin/python tools/orbitflow/audit_stage1_results.py \
  --output results/orbitflow/stage1-audit.json
```

The audit fails on any missing or invalid declared run. It checks the exact
manifest command, clean commit provenance, request/token-trace consistency,
current trace/profile hashes, and planner errors. `--allow-incomplete` may be
used for an in-progress inventory, but it still fails on invalid artifacts and
cannot serve as Stage 1 completion evidence.

After the audit is complete, one command regenerates every declared result
family as Markdown tables with repetition counts, bootstrap 95% intervals,
TTFT/E2E, SLO attainment, and planner overhead. It also runs the same raw
artifact checks and fails closed on missing or invalid evidence:

```bash
.venv/bin/python tools/orbitflow/render_stage1_tables.py \
  --output benchmarks/orbitflow/STAGE1_FINAL_TABLES.md
```

Raw token traces and console logs are too large for normal Git history. After
the final audit reports 466 valid, zero invalid, and zero missing runs, package
them into deterministic release-sized parts with an archive-level and per-part
SHA-256 manifest. Commit the final audit, generated tables, and freeze report
first so the packager can enforce a clean, immutable evidence commit:

```bash
.venv/bin/python tools/orbitflow/package_stage1_evidence.py \
  --audit results/orbitflow/stage1-audit.json \
  --output-dir /data/mjgil/orbitflow-stage1-release
gh release create orbitflow-v1-stage1-freeze-<commit> \
  /data/mjgil/orbitflow-stage1-release/* \
  --repo mindungil/vllm-orbitflow \
  --title "OrbitFlow V1 Stage 1 evidence"
```

The packager refuses a dirty worktree, an incomplete audit, paths outside the
repository, or existing output files. Parts default to 1,800 MiB so they remain
below the GitHub release-asset limit and can be reassembled using the command
recorded in the generated manifest.

Use `--nvme-path /path/to/tier --nvme-gb N` with a deliberately smaller
`--cpu-cache-gb` value to exercise the NVMe spill tier. The result JSON records
both settings, and the worker logs aggregate the number and size of NVMe
backing files when each request is released.

The isolated exact-vLLM-v0.25.1 July 2026 checkpoint is recorded in
[RESULTS.md](RESULTS.md), with the paper mechanism audit in
[PAPER_AUDIT.md](PAPER_AUDIT.md). Request-wise distance selection improved median
output throughput by 1.86% and median TBT by 3.25% over the uniform-distance
ablation, but median TTFT increased by 6.15%. It remained 60.46% below stock
and 60.22% below vLLM's native CPU offload connector. Treat this as evidence
for the policy ablation, not as an
absolute offloading performance win. The native runs logged stores but no
loads, so they are an overhead baseline rather than a restore-path comparison.
The results also include a byte-validated Qwen2.5-7B-Instruct forced-offload
run; it establishes a second decoder architecture, not a performance result.
