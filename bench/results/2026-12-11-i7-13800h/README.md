# 2026-12-11: Intel i7-13800H / Windows x64

Actual pinned Rust TACHIOM versus the current managed port. CPU: 14 cores / 20
logical processors; **one numerical worker** used by each implementation. Managed
runtime .NET 10.0.16 (SDK 11.0 preview); Rust 1.100.0
`0ef1bc386`, native-CPU Release. All preparation, builds and both implementations'
warmups/repetitions were serialized under one shared OS mutex acquisition.

[Methodology and reproduction](../../README.md). Raw samples and hit lists are in
the six `*-managed.json` / `*-native.json` files; `summary.json` includes input
hashes, exact configuration, throughput, recall, sizes and allocation measurements.
`sources.json` fingerprints measured C# source, the local Hnsw.Net dependency,
the native harness, input generator and pinned Cargo lockfile. No binaries or
generated input data are tracked.

TACHIOM pin: `61e52e13a4545b003eed02886b38bf58bdfd422b`;
kANNolo pin: `8757ca3a0b9f739c993629f1c3849d15388144fa`.
Managed Tachiom.Net 0.1.0-dev uses the local Hnsw.Net 0.1.5-dev project.

## Build and retrieval

Build = median of 3; retrieval = median / p95 of 320 warmed calls. Build includes
encoding and routing construction; trained modes additionally include actual
global Lloyd and residual PQ training. No preprocessing or file I/O is timed.
Recall@10 is against exact MaxSim on the shared binary16-rounded corpus.

| Documents / dimension | Mode | Build ms, .NET / Rust | Query µs, .NET median / p95 | Query µs, Rust median / p95 | Recall@10, .NET / Rust |
|---|---|---:|---:|---:|---:|
| 128 / 16 | Supplied tables | 22.702 / 2.481 | 87.000 / 113.880 | 109.400 / 137.315 | 1.0000 / 1.0000 |
| 128 / 16 | Trained flat | 70.013 / 9.350 | 84.700 / 106.950 | 93.600 / 124.440 | .9547 / .9547 |
| 128 / 16 | Trained ANN | 131.453 / 20.031 | 84.050 / 100.645 | 86.500 / 135.875 | .9547 / .9547 |
| 512 / 32 | Supplied tables | 33.575 / 13.351 | 307.550 / 423.920 | 303.800 / 477.415 | 1.0000 / 1.0000 |
| 512 / 32 | Trained flat | 91.320 / 27.098 | 287.250 / 381.665 | 278.950 / 387.390 | .8359 / .8359 |
| 512 / 32 | Trained ANN | 202.774 / 103.489 | 253.000 / 344.940 | 213.900 / 247.915 | .8359 / .8359 |
| 2048 / 64 | Supplied tables | 113.079 / 55.956 | 563.000 / 699.120 | 340.150 / 446.675 | .9984 / .9984 |
| 2048 / 64 | Trained flat | 205.163 / 88.837 | 548.250 / 738.405 | 322.400 / 401.935 | .7297 / .7297 |
| 2048 / 64 | Trained ANN | 515.931 / 242.920 | 543.650 / 756.815 | 345.000 / 420.185 | .7297 / .7203 |

## Supplied-table diagnostics

Throughput uses the sum of all measured retrieval-call durations, so it need not
equal the reciprocal of the median. Allocations are actual managed current-thread
bytes per retrieval, not RSS. Native allocations and RSS were not measured.

| Documents | Calls/s, .NET / Rust | Managed allocation bytes/query | Saved bytes, .NET / Rust | Load median ms, .NET / Rust |
|---|---:|---:|---:|---:|
| 128 | 10,817.39 / 8,913.25 | 75,527 | 27,170 / 35,060 | .4603 / .0117 |
| 512 | 3,109.01 / 3,082.85 | 198,183.125 | 75,834 / 106,417 | 1.1059 / .0426 |
| 2048 | 1,717.35 / 2,818.22 | 516,018.375 | 237,578 / 298,207 | 23.6025 / .1241 |

**Load and size are not identical algorithms/formats:** managed load rebuilds its
graph, while Rust deserializes it; managed files omit the graph and store coarse
vectors as float32. Load medians include runtime effects after the query phase;
individual samples are preserved, including substantial managed variability.
Do not interpret the byte counts as comparable compression efficiency.

## Quality and interpretation

* Cross-runtime top-10 overlap is 1.0000 in all supplied-table and flat-trained
  cases and in the two smaller ANN cases. Large ANN overlap is .8546875; recall
  differs too. No equal-quality speedup ratio is claimed for that configuration.
* ANN is deliberately forced on below its automatic 4096-centroid threshold.
  Its build overhead here does not establish performance in the intended
  high-centroid regime. The two ports use different HNSW topology/RNG; equality
  observed on these inputs is not exhaustive upstream parity.
* These are synthetic retrieval-core workloads with 1,017 / 4,092 / 16,374 token
  rows, not encoder inference, production embeddings or paper-scale experiments.
  E-means/IVF runtime correctness is tested separately; its performance and TAC
  training performance were not measured in this run.
* Managed build and large-query performance and allocation rates leave room for
  improvement. Results include GC/scheduler/thermal noise on a shared laptop-class
  machine; no outliers were discarded, and the mutex cannot exclude unrelated
  foreground applications. See raw measurements rather than inferring tiny wins.
