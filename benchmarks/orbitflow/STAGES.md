# OrbitFlow V1 development stages

OrbitFlow's V1 work is split into two branches with different claims and
acceptance criteria.

| Stage | Branch | Purpose |
|---|---|---|
| Stage 1 | `orbitflow-v1` | Faithful, auditable V1 port of the paper mechanisms |
| Stage 2 | not yet created | V1-native redesigns and optimizations measured against frozen Stage 1 |

The Stage 1 work lives on `orbitflow-v1`; the `orbitflow-v1-stage1-faithful`
and `orbitflow-v1-stage2-native` names this file previously used were never
created in any remote or local clone.

The exact vLLM base for Stage 1 is tag `v0.25.1`, commit
`752a3a504485790a2e8491cacbb35c137339ad34`. Stage 2 must be rebased or
fast-forwarded to the final Stage 1 checkpoint before Stage 2 implementation
begins.

## Separation rule

Stage 1 may contain compatibility adaptations required by V1, but it must not
replace an OrbitFlow policy merely because a different policy performs better
on V1. Semantic differences from the paper must be documented and validated.

Stage 2 may change layout, data plane, planner implementation, admission
policy, or output pacing. Every such change must be evaluated against the
frozen Stage 1 branch under the same model, trace, SLO, and hardware settings.
Stage 2 results must not be reported as paper reproduction results.

Correctness fixes discovered in Stage 2 are first applied to Stage 1 when they
affect the faithful implementation. Performance-only changes remain in Stage 2.

