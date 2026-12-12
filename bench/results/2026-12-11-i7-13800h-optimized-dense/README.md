# Profile-guided optimization: i7-13800H / Windows x64

Actual pinned Rust TACHIOM versus frozen before/optimized .NET assemblies, all
three tiers and all three modes. [Unchanged workload/methodology](../../README.md).
The entire comparison, including all warmups/builds/repetitions, used one shared
mutex acquisition. Inputs, thread counts, seeds, training epochs, query budgets,
upstream implementation and compiler flags were unchanged.

TACHIOM `61e52e13a4545b003eed02886b38bf58bdfd422b`, kANNolo
`8757ca3a0b9f739c993629f1c3849d15388144fa`; .NET 10.0.16, Rust 1.100.0 native-CPU
Release. One numerical worker. Vector<float> width 8, AVX2 available, AVX-512F
unavailable. Current source, dependency and DLL hashes are recorded in
`sources.json`, `managed-binaries.json` and `binaries.json`; frozen original hashes
are in `baseline-sources.json` / `baseline-binaries.json`.

## Retrieval

Median / p95 microseconds from all 320 warmed calls; no samples removed.
Before is rerun from preserved old binaries in this window, not copied from the
[original run](../2026-12-11-i7-13800h/README.md). Every before/after ranked id and
score is **exactly equal**, checked for all nine workloads. Recall@10 is unchanged.

| Documents | Mode | Before .NET | Rust | After .NET | Recall .NET / Rust |
|---|---|---:|---:|---:|---:|
| 128 | Supplied tables | 77.500 / 88.705 | 108.850 / 132.845 | 49.100 / 54.300 | 1 / 1 |
| 128 | Trained flat | 80.300 / 88.615 | 94.750 / 117.100 | 48.900 / 54.700 | .9547 / .9547 |
| 128 | Trained ANN | 77.600 / 90.110 | 83.600 / 114.435 | 48.700 / 56.505 | .9547 / .9547 |
| 512 | Supplied tables | 247.850 / 322.225 | 221.250 / 262.110 | 147.100 / 165.770 | 1 / 1 |
| 512 | Trained flat | 238.400 / 318.620 | 213.600 / 234.815 | 148.100 / 166.935 | .8359 / .8359 |
| 512 | Trained ANN | 262.400 / 337.715 | 202.650 / 257.830 | 150.100 / 172.395 | .8359 / .8359 |
| 2048 | Supplied tables | 545.100 / 673.040 | 317.200 / 425.815 | 278.850 / 327.125 | .9984 / .9984 |
| 2048 | Trained flat | 563.300 / 678.985 | 309.500 / 368.000 | 278.750 / 348.525 | .7297 / .7297 |
| 2048 | Trained ANN | 902.600 / 1143.480 | 305.700 / 382.005 | 469.850 / 678.470 | .7297 / .7203 |

Managed retrieval medians/p95 improved in all nine workloads versus the rerun
baseline; medians are below Rust in eight. **The large ANN case still loses and
has differing native quality**, with cross-runtime top-10 overlap .8546875.
Other workloads' cross-runtime overlap is 1. Do not claim universal dominance or
an equal-quality speedup for ANN. Equality on these inputs is not exhaustive parity.

## Build

Median of three builds, milliseconds. Supplied-table build includes encoding and
graph construction; trained modes additionally include real coarse/PQ training.

| Documents | Mode | Before .NET | Rust | After .NET |
|---|---|---:|---:|---:|
| 128 | Supplied tables | 21.112 | 2.498 | 19.643 |
| 128 | Trained flat | 66.070 | 8.597 | 54.323 |
| 128 | Trained ANN | 161.884 | 19.965 | 119.371 |
| 512 | Supplied tables | 29.926 | 13.569 | 24.884 |
| 512 | Trained flat | 77.027 | 21.738 | 64.591 |
| 512 | Trained ANN | 236.652 | 93.366 | 181.816 |
| 2048 | Supplied tables | 114.081 | 52.709 | 82.319 |
| 2048 | Trained flat | 194.233 | 79.136 | 138.809 |
| 2048 | Trained ANN | 918.511 | 224.879 | 533.958 |

All measured managed build medians improved versus this baseline, but **Rust
remains faster for every build**. Large ANN build/query results vary substantially
across windows: original .NET build was 515.9 ms and query 543.65 us; this rerun
baseline was 918.5 ms / 902.6 us. Do not interpret that entire difference as code
speedup. The [intermediate complete matrix](../2026-12-11-i7-13800h-optimized/summary.json)
is retained too, including losing tiers. No outliers were discarded; shared-machine
scheduling/GC/thermal effects remain despite serializing all port CPU work.

## Allocations, throughput and persistence

Supplied-table retrieval current-thread allocation bytes/call and calls/second:

| Documents | Allocation before / after | Throughput before / Rust / after |
|---|---:|---:|
| 128 | 75,527 / 2,147.875 | 12,403.34 / 8,742.09 / 20,062.32 |
| 512 | 198,183.125 / 4,829.125 | 3,895.01 / 4,408.75 / 6,656.76 |
| 2048 | 516,018.375 / 7,088 | 1,789.46 / 3,016.18 / 3,503.10 |

These are warmed per-call allocations, not RSS or retained scratch size. Per-index
scratch grows to observed peak concurrency/query size. Native allocations/RSS are
not measured. `summary.json` retains all modes' allocations, sizes and load samples.
No persistence format change: .NET still rebuilds its graph on load, whereas Rust
deserializes it. Do not compare these as the same load algorithm/compression format.

## Profile evidence and remaining costs

`profile-before.json` / `profile-after.json` summarize EventPipe SampleProfiler
Speedscope stacks over the full large-tier workload; profiler timing is **not**
included in the tables. Sampled-thread inclusive times include runtime/wait effects,
overlap across nested frames, and are not directly comparable isolated CPU counters.

* Before: PQ encoding accounted for 991.6 sampled ms; nearest-centroid scans 1035.0
  ms, with 903.6 ms inside SquaredDistance. Bounds-checked vector/span construction
  and per-centroid kernel dispatch were on the hot path. Common four-component and
  one/two-vector scans now reuse query registers, use contiguous vector loads and
  preserve reduction/tie order. General dimensions retain the vector/tail path.
* Before: MaxSim Score occupied 258.4 / 1002.7 search-inclusive sampled ms (25.8%).
  It repeated the same coarse dot for every token/document. Bounded lazy coarse-dot
  caching, hoisted spans and lookup indexing reduced its final share to
  76.4 / 705.4 ms (10.8%). Numerical dot reductions are unchanged.
* Pooled isolated dictionaries/tables/lambda state remove repeated allocation;
  bounded dense posting accumulation avoids hash lookups on these corpus sizes.
  Larger collections keep the sparse path. Partial selection avoids sorting all
  candidate documents; result insertion preserves score/document-id ordering.
* The shared Hnsw.Net update separately pools traversal snapshots/heaps/sort scratch.
  Its effect is included in before/after totals, not attributed solely to SIMD or
  this port. Final source hashes capture the frozen shared implementation.
* Remaining: HNSW policy traversal occupies 364.0 / 705.4 search-inclusive sampled
  ms (51.6%); query table construction 88.2 ms (12.5%). ANN assignment calls occupy
  1844.2 / 3763.1 build-inclusive sampled ms, with graph insertion also substantial.
  A next step is per-mode graph-expansion/distance counters and a bounded profile
  of classic HNSW assignment/insertion before a shared-library change. Do not lower
  ef/lambda/probes or change topology merely to close the timing gap. Query-table
  batching is another candidate, but must preserve numerical/encoding contracts.

## Reproduction and correctness

```powershell
.\bench\run.ps1 `
  -ValidationGate 'C:\Users\ericstj\.copilot\session-state\7b20ac74-ff98-4b3a-9f83-cc7ba6614bef\files\Invoke-PortValidation.ps1' `
  -HnswNetProject 'C:\src\ericstj\Hnsw.Net\src\Hnsw.Net\Hnsw.Net.csproj' `
  -ResultName rerun -BaselineDirectory 'C:\src\ericstj\Tachiom.Net\artifacts\perf-baseline' `
  -CaptureProfile
```

Release build, 32 tests (including unchanged pinned Rust numerical/routing oracles),
format verification and pack completed. The complete 32-test suite also passed with
`DOTNET_EnableHWIntrinsic=0`, exercising software/scalar fallbacks. New cases cover reused/concurrent scratch,
varying query lengths, dense/sparse candidate equivalence, distance tails and first
ties. Validation commands, run through the gate with HnswNetProject set:

```powershell
dotnet build Tachiom.Net.sln -c Release --no-restore
dotnet test Tachiom.Net.sln -c Release --no-build
dotnet format Tachiom.Net.sln --verify-no-changes --no-restore --include src tests examples bench
dotnet pack src\Tachiom.Net\Tachiom.Net.csproj -c Release --no-build -o artifacts
```
