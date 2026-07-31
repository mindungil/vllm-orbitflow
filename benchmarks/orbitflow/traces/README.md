# OrbitFlow workload trace

`trace_mix4_all.json` contains the same JSON data as the original OrbitFlow
artifact's `samples/trace_mix4_all.json` with whitespace normalized, and is
used as the paper-derived request-length population.

- source SHA-256: `c3a7abd21e7273ee195901a397df5cde9f10cbef7bb45add04a6258c75b7a4e5`
- vendored SHA-256: `4ce13ff431d8c491d21a5ae413079b0b9e9e8fcd8416dc5129077bd32af69876`
- requests: 39
- publication scaling: 6x for both input and output length

Arrival timestamps in this file are not replayed. The V1 harness regenerates
a seeded continuous-time arrival process so arrival rate and burstiness can be
swept independently while keeping the request-length population fixed.
