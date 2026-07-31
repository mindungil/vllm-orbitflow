# Paper baseline contract

Stage 1 runs the five paper baselines through the same V1 layer-transfer data
path as OrbitFlow. This avoids comparing a V0 executor with a V1 executor and
makes placement policy the independent variable. Stock V1 and V1 native CPU
offload remain additional systems controls; neither is relabeled as a paper
baseline.

The names below are grounded in both Section 5.1 of the paper and the released
artifact's plotting labels:

| CLI mode | Paper method | V0 artifact label | Placement | Replan boundary | SLO-aware | Pause-Resume |
| --- | --- | --- | --- | --- | --- | --- |
| `deepspeed` | DeepSpeed-Inference | `NextLayer` | no permanent GPU KV; current layer plus one-layer lookahead use staging | static | no | no |
| `flexgen` | FlexGen | `Static1` (`Flexgen_orig` appears in older plots) | one offline-fixed uniform distance | static | no | no |
| `flexgen-plus` | FlexGen+ | `Flexgen` | capacity-greedy uniform distance | request join/leave | no | no |
| `slo-aware` | SLO-aware Offloading | `SelectN` | profiled, SLO-constrained uniform distance | request join/leave | yes | no |
| `dynamic-heuristic` | Dynamic Heuristic | `DistNSingle` | greedily minimizes uniformly offloaded layers | every decode iteration | no | no |
| `request-wise` | OrbitFlow | `Ours` | solver-selected request-wise distance | iteration/profile/window triggers | yes | configurable |

For adaptive baselines, a new request that does not fit is marked admission
deferred and remains in V1's waiting queue. It is not counted as an OrbitFlow
Pause-Resume event. Requests that already own KV blocks are protected from
baseline admission decisions.

`flexgen` requires `--fixed-prefetch-distance`. Its default is one, matching
the paper artifact's `Static1` treatment. A publication run must record the
offline profiling sweep that selected this value for its declared peak batch;
the runtime raises instead of silently changing a fixed placement when it
exceeds the configured GPU KV budget.

The released V0 code and plotting scripts are not fully self-describing. In
particular, one legacy `flexgen` implementation recomputes capacity from the
live contexts even though the paper calls FlexGen static, and the checked-in
`SelectN` path does not visibly consume its asserted SLO value at the final
distance calculation. Stage 1 therefore follows the paper's stated semantics
for the canonical modes above and retains these artifact discrepancies in the
audit trail. Raw results must name the CLI mode, not only a presentation label.

## Component ablation contract

Use the following independent switches. Do not infer a component from a
result directory name.

| Treatment | Mode | Pause-Resume | Token Deposit |
| --- | --- | --- | --- |
| Batch-Uniform | `uniform` | `--no-pause-resume` | disabled |
| +Request-Wise | `request-wise` | `--no-pause-resume` | disabled |
| +Pause-Resume | `request-wise` | `--pause-resume` | disabled |
| OrbitFlow | `request-wise` | `--pause-resume` | `--enable-token-deposit` |

The `--pause-resume` switch deposits and releases an admitted in-flight victim,
then restores fresh GPU blocks without recomputation. Token Deposit flushes its
remaining FIFO output as a final burst when generation completes. Publication
runs under the last two rows must additionally pass the declared physical-pause
trace audit and come from the final clean freeze commit.

Token Deposit can also be added to `flexgen-plus` and `dynamic-heuristic` for
the paper's generality experiment. The baseline placement/replan policy stays
unchanged; only output pacing and deposit feedback are enabled.
