# Stage 1 acceptance criteria

Stage 1 answers one question: is this a technically reasonable and
research-auditable port of OrbitFlow to the vLLM V1 engine on a different GPU
architecture?

It does not need to reproduce the paper's absolute numbers. It must preserve
the paper's mechanisms, align comparison semantics, and explain hardware- and
engine-induced differences.

## 1. Provenance and reproducibility

- [x] Pin the exact upstream vLLM base and record the OrbitFlow commits.
- [x] Keep raw result files and deterministic benchmark configuration.
- [x] Record GPU, driver, model revision, dtype, TP, memory budgets, and
  transfer-validation mode.
- [ ] Add a machine-readable manifest for every publication result, including
  command line, environment, warmup policy, seed, and git commit.
- [ ] Provide one command that validates the environment and one command that
  reproduces each figure/table from raw results.

## 2. Paper mechanism fidelity

- [x] Request-wise layer residence and prefetch distance under a shared GPU
  budget.
- [x] Runtime profiling, profile-mismatch trigger, batch-change trigger, and
  solver-determined validity window.
- [ ] Match the paper's in-flight Pause/Resume: deposit a running victim's
  valid KV to CPU, return its resident GPU blocks, and later resume without
  recomputation. Admission deferral and migration-only holds do not satisfy
  this gate.
- [x] Real output-path Token Deposit with backlog feedback to the planner.
- [ ] Match the paper's completion behavior by releasing the remaining
  deposited outputs when generation finishes while preserving output/finish
  ordering.
- [x] Layer-wise H2D/D2H overlap, pinned CPU backing, and TP completion
  acknowledgement.
- [x] Submit steady-state replanning on a separate CPU thread one decode step
  ahead, including one-token KV-growth adjustment.
- [ ] Record GPU evidence that asynchronous planning neither applies stale
  batch plans nor changes output bytes during arrival, completion, and profile
  mismatch transitions.
- [ ] Report planner submit, wait, stale-plan, and end-to-end overhead
  distributions, not only solver-internal time.
- [x] Pin the publication solver to SciPy/HiGHS with one 1,500 ms shared
  deadline, record resolved backend/status/version in every planner trace, and
  reject non-optimal time-limit incumbents in the result auditor. This is not a
  100 ms hard-deadline claim.

The initial plan and safety recovery may execute synchronously because no
compatible prior placement exists. Every synchronous fallback must be counted
in the overhead report.

## 3. Correctness gates

- [x] Unit tests cover planner constraints, staging reuse, migration ordering,
  capacity failure, Token Deposit FIFO behavior, and TP metadata aggregation.
- [x] Byte validation covers forced H2D/D2H and live migration.
- [x] Output hashes are compared with stock controls, with batch-shape near-tie
  differences reported rather than hidden.
- [x] A second decoder architecture is byte-validated.
- [x] Validate TP=4 transfers and migration on all ranks.
- [x] Run dynamic-arrival byte/hash controls, including arrivals during an
  outstanding asynchronous plan.
- [x] Add failure-injection tests for solver timeout/error, transfer failure,
  abort while deposited, and shutdown with an outstanding plan.

## 4. Experimental parity with the paper

The paper evaluates LLaMA3-8B and LLaMA3-70B, Poisson ShareGPT-derived
arrivals, 2-way and 4-way TP, 8K/32K/128K context sensitivity, burstiness,
batch size, five offload baselines, component ablations, and solver overhead.

- [x] Use the paper's model family and pin exact model revisions. If a model
  revision differs, establish tokenizer/config equivalence or label it as a
  portability variant.
- [x] Implement the vendored ShareGPT-derived trace loader, paper 6x length
  scaling, and Poisson/gamma-renewal arrival process with published seeds.
- [x] Calibrate and hash-pin separate resident SLO profiles for TP=1/2/4 on
  Blackwell; reject model/revision/TP/KV-budget mismatches before execution.
- [ ] Sweep arrival rate and SLO scale; report TBT and TPOT attainment, TTFT,
  E2E, throughput, and p95/p99 token-level tails.
- [ ] Reproduce comparative context, batch-size, and burstiness sensitivities
  against FlexGen+ and Dynamic Heuristic; include SLO-aware uniform in the
  TP=2/4 sensitivity and cover the paper's 70B 128K endpoint at TP=4.
- [ ] Run Batch-Uniform, Request-Wise, Pause-Resume, and Token-Deposit
  component ablations.
- [ ] Compare DeepSpeed-style, FlexGen-style, FlexGen+, SLO-aware uniform, and
  Dynamic Heuristic policies on the same V1 data path where possible.
- [x] Report stock V1 and native V1 offload as additional V1 controls.
- [ ] Use at least three repetitions for all headline treatments and report
  confidence intervals or distribution summaries.

Native V1 completed-prefix reuse is not a replacement for an active-request
offload baseline. A baseline with different cache semantics must be labeled as
an additional systems control.

## 5. Interpretation and disclosure

- [x] Disclose that resident stock V1 and native offload outperform the current
  OrbitFlow path on the tested HBM-fitting workload.
- [x] Report Token Deposit TTFT and strict per-token tails; do not present mean
  pacing as a hard deadline guarantee.
- [x] Document disabled prefix caching, pipeline parallelism, speculative
  decoding, async scheduling, and Token Deposit with DP greater than one.
- [ ] Separate paper-scope limitations from additional V1 integration
  limitations in every final table.
- [ ] State the final claim as a V1 port/reproduction on different hardware,
  not an exact numerical replication or universal performance improvement.

## Stage 1 completion rule

Stage 1 is frozen only when all unchecked items above either pass or are moved
to an explicit, reviewer-defensible exclusion with evidence that the exclusion
does not invalidate the claimed reproduction scope. The freeze commit and all
result manifests become the immutable baseline for Stage 2.
