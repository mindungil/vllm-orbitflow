# OrbitFlow on the V1 engine

OrbitFlow is available as a V1 KV connector. It computes request-wise layer
residence under a GPU KV budget, reuses one shared pool of physical GPU staging
blocks across offloaded layers, and fences asynchronous CPU-to-GPU transfers
at attention-layer boundaries.

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --no-enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector":"OrbitFlowConnector",
    "kv_role":"kv_both",
    "kv_connector_extra_config":{
      "cpu_cache_bytes":8589934592,
      "num_resident_layers":8,
      "prefetch_distance":2,
      "solver_backend":"auto",
      "solver_timeout_ms":20,
      "profile_ewma_alpha":0.2,
      "tbt_slo_ms":100.0,
      "enable_token_deposit":true,
      "token_deposit_slo_ratio":1.0,
      "layer_compute_ms":0.1,
      "transfer_bandwidth_gbps":24.0
    }
  }'
```

The V1 port reuses HMA KV cache layouts, the shared V1 block pool, and the
connector lifecycle. Full-attention layers are split into separate HMA cache
groups so that each request can have a different resident layer set. Resident
groups own normal block-pool pages. Offloaded groups map to request-disjoint
pages in one shared staging pool, with pinned CPU tensors as the durable backing
store. OrbitFlow owns these layer transfers directly: the generic V1
offloading job tracker cannot be used because it assumes block IDs are unique
across groups, while OrbitFlow deliberately reuses staging IDs across layers.

Loads are started ahead of the consuming attention layer and synchronized
immediately before its KV update. Stores run on a separate CUDA stream.
Normal decode stores copy only the logical KV blocks intersecting the tokens
scheduled in that forward; unchanged context pages remain in their durable
CPU backing. A residence demotion still deposits the complete layer arena
before its GPU pages are reassigned.

V1 speculative decoding is supported for the `ngram` and `ngram_gpu`
proposers. These methods add no draft-model KV layers, so V1 remains the sole
owner of speculative slot reservation, accept/reject reconciliation, and KV
block lifetime. OrbitFlow copies every block touched by the optimistic V1
frontier; bytes for rejected token positions may remain in the final partial
block, but V1's corrected sequence length makes them unreachable and later
token writes overwrite them. With async `ngram_gpu`, the outstanding V1 output
placeholder count widens the dirty range to include positions where reject
reconciliation can move a subsequent write. The same in-flight fence used for
ordinary async scheduling prevents migration, detach, or block reuse until V1
has reconciled the speculative result.
Residence changes use a two-step protocol: demoted layers are deposited and
synchronized first, every tensor-parallel worker acknowledges completion,
then the scheduler atomically rewrites block ownership and the worker loads
promoted layers into their new pages.

With asynchronous scheduling, a completed deposit may be reported while a
newer batch for the same request is still executing against the old block
table. OrbitFlow uses V1's existing per-request scheduling fence to hold that
request for one scheduling turn, drains its in-flight GPU work, and only then
rewrites or releases its blocks.

The planner models the paper's per-request offload-distance candidates,
per-layer communication flow and stalls, GPU capacity, Token-Deposit latency
margin, SLO violation budget, and placement decode window. When
`enable_token_deposit` is true, the engine core holds produced decode outputs
in a per-request FIFO and releases them at that request's TBT SLO while model
execution continues. The core reports the real queued-token count back to the
connector scheduler; the planner converts that backlog to latency slack as
`queued_tokens * tbt_slo_ms`. The old `orbitflow_deposit_ms` request field is
only a compatibility fallback when the real output-path mechanism is disabled.

Token Deposit deliberately trades TTFT/E2E latency and observed output
throughput for regular token delivery. It is opt-in because silently pacing an
existing vLLM deployment would change its API latency semantics. The original
OrbitFlow repository implemented this behavior in its experiment harness's
`DelaySimulator`; this port places it in EngineCore so synchronous and
asynchronous frontends share the same behavior.

`solver_backend` may be `gurobi`, `highs`, `search`, or `auto`. Gurobi is
optional; `auto` preserves the original Gurobi-then-bounded-search behavior.
`highs` uses SciPy's open-source MILP backend and must be selected explicitly
(install the `orbitflow` extra). All backends share one end-to-end
`solver_timeout_ms` budget. When a batch does not fit, waiting
requests can be admission-deferred, while an already running victim is fully
deposited to CPU and releases its physical GPU blocks. The Request and its
computed-token position stay intact; after fresh blocks are allocated, the
saved KV is restored and decode continues without recomputation. The last
runnable request falls back to the lowest-latency capacity-feasible placement;
if no placement can fit even that request, the planner fails immediately
instead of entering an all-paused replan loop.

CUDA events measure attention-layer compute and H2D/D2H transfers. Worker
measurements are aggregated across tensor-parallel ranks and returned through
`KVConnectorWorkerMetadata`; the scheduler feeds their EWMA back into the
next optimization epoch.

Pinned backing is allocated as a contiguous request-layer arena. Consecutive
physical pages are transferred as one DMA run instead of one Python call per
block. An optional NVMe tier spills least-recently-used arenas when the pinned
CPU budget is exceeded:

```json
{
  "cpu_cache_bytes": 8589934592,
  "nvme_path": "/mnt/nvme/orbitflow",
  "nvme_bytes": 137438953472
}
```

NVMe promotion synchronizes a pending DMA before evicting its pinned arena.
This preserves correctness but makes NVMe a capacity tier, not a latency
equivalent replacement for pinned CPU memory.

Useful connector settings:

- `num_resident_layers`: physical layers with dedicated KV pages;
- `num_staging_blocks`: total pages in the shared staging pool;
- `prefetch_distance`: number of layers to prefetch ahead;
- `uniform_prefetch_distance`: force one distance across offloaded requests
  for the paper's uniform-distance ablation;
- `gpu_capacity_bytes`: planner admission/residence budget;
- `enable_token_deposit`: pace user-visible output at the request TBT SLO and
  feed the real backlog into planning (default `false`);
- `token_deposit_slo_ratio`: multiplier applied to the requested emission
  interval (default `1.0`; use `2.5` to reproduce the original harness);
- `validate_transfers`: debug-only byte-for-byte validation of the completed
  H2D prefix and each layer-local D2H save before its shared staging space is
  reused; it synchronizes and scales with the number of blocks;
- `coalesce_transfers`: merge adjacent pages into DMA runs (default `true`);
- `solver_backend`: `auto`, `gurobi`, `highs`, or bounded-search fallback;
- `profile_ewma_alpha`: runtime-profile feedback smoothing;
- `min_migration_remaining_tokens`: suppress residence migrations that cannot
  amortize before a nearly finished decode completes (default `32`);
- `cpu_cache_bytes`, `nvme_path`, `nvme_bytes`: CPU/NVMe tier budgets;
- `layer_backend`: qualified name of the `OrbitFlowLayerBackend` that
  performs the layer transfers. Defaults to OrbitFlow's own pinned-CPU and
  NVMe data plane, `vllm.v1.orbitflow.layer_store.OrbitFlowLayerStore`.
  The planner addresses this interface with request IDs and layer names
  only, so an alternative data plane can be measured against the default
  without changing placement policy.

`cpu_bytes_to_use` and `cpu_bytes_to_use_per_rank` remain accepted as
compatibility aliases for `cpu_cache_bytes`.

Current constraints are enforced at startup:

- tensor parallelism is supported; pipeline parallelism is not;
- Token Deposit currently requires data parallel size 1;
- full/dense attention layers (different per-layer KV page sizes are packed
  into a shared physical block stride);
- speculative decoding is limited to the target-KV-only `ngram` and
  `ngram_gpu` proposers; model-based proposers such as EAGLE, MTP, and
  `draft_model` remain disabled until their draft KV layers have explicit
  OrbitFlow placement semantics;
- prefix caching disabled. This is structural, not a missing feature: OrbitFlow
  keeps an active request's KV under connector ownership with per-request,
  per-layer block ownership, while vLLM's prefix cache shares blocks by content
  hash. Deployments that rely on prefix reuse should measure the trade-off,
  since vLLM's own `OffloadingConnector` requires prefix caching and therefore
  cannot run alongside OrbitFlow.

`validate_transfers` deliberately excludes the blocks written by the current
forward from its pre-update H2D comparison. Compiled and eager attention may
materialize those writes around the Python callback; the same pages are
validated after the layer-local D2H save instead.

The port does not require a custom attention kernel, but it does require V1
core changes: per-layer HMA groups, allocator-level staging pages, a
pre-KV-update connector hook, and full block-table replacement after live
migration. Consequently it cannot be implemented as an out-of-tree connector
alone.

## Isolated NVIDIA user-space driver

The loaded NVIDIA kernel module and the user-space driver libraries must have
matching versions. A mismatch can make NVML fail and can surface later as an
NCCL initialization error even when a single-GPU CUDA operation succeeds.
For experiments on Debian or Ubuntu, matching compute libraries can be
extracted without installing a package or changing the system driver:

```bash
tools/orbitflow/prepare_nvidia_userspace.sh \
  580.159.03-1ubuntu1 /data/$USER/nvidia-userspace-580.159.03

NVIDIA_USERSPACE_ROOT=/data/$USER/nvidia-userspace-580.159.03 \
NVIDIA_DRIVER_VERSION=580.159.03 \
tools/orbitflow/run_with_nvidia_userspace.sh nvidia-smi
```

Use the same wrapper for vLLM, `torchrun`, and tests so child worker processes
inherit the selected `libnvidia-ml`, `libcuda`, and PTX JIT libraries. This
changes only `LD_LIBRARY_PATH` for the wrapped process tree; it does not load a
kernel module, install a package, or modify `/usr/lib`.
