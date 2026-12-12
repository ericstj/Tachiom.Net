# Final classic-search source-consumer matrix

Actual pinned Rust versus **original .NET**, **growth-only .NET** and **final .NET**
in one serialized comparison window. All prior windows remain intact.
[Workload/methodology](../../README.md);
[alternating-order L2 residual check and full graph hashes](../classic-residual-2026-12-11/README.md).
No Tachiom production code was changed after the earlier optimized matrix.
The latest shared update pools ordinary Search snapshots, avoids an unfiltered
closure, removes redundant construction sorting, and selects top1 by a minimum scan.
No numerical reductions, query budgets, topology policies or training counts changed.

CPU i7-13800H / Windows x64; .NET 10.0.16, SDK 11 preview; Rust 1.100.0 native-CPU
Release; one numerical worker, .NET tiered compilation disabled. Vector<float>
width8; AVX2 available, AVX-512F unavailable. TACHIOM
`61e52e13a4545b003eed02886b38bf58bdfd422b`, kANNolo
`8757ca3a0b9f739c993629f1c3849d15388144fa`.

Original DLLs are preserved from the pre-optimization port. Growth-only DLLs
contain all earlier Tachiom optimizations and the shared geometric allocation fix.
The full comparison runs original, growth-only, then final/Rust (Rust/final on
medium); all warmups and repetitions fit inside one named-mutex acquisition.
These are **new measurements**, not copied historical numbers. All samples retained.

## Build median milliseconds

Three builds/mode after a warm build. Supplied-table build includes encoding/graph
construction; trained modes additionally include real global Lloyd/PQ training.

| Documents | Mode | Original .NET | Growth-only .NET | Rust | Final .NET |
|---|---|---:|---:|---:|---:|
| 128 | Supplied tables | 20.998 | 2.184 | 2.276 | 2.510 |
| 128 | Trained flat | 60.733 | 6.735 | 8.035 | 6.598 |
| 128 | Trained ANN | 166.568 | 16.089 | 17.806 | 15.072 |
| 512 | Supplied tables | 30.395 | 7.264 | 10.648 | 7.405 |
| 512 | Trained flat | 79.857 | 15.685 | 19.965 | 16.596 |
| 512 | Trained ANN | 172.628 | 71.573 | 88.698 | 65.897 |
| 2048 | Supplied tables | 102.242 | 64.075 | 52.388 | 61.567 |
| 2048 | Trained flat | 199.933 | 91.313 | 77.038 | 91.174 |
| 2048 | Trained ANN | 472.361 | 354.450 | 217.054 | 344.912 |

All final builds improve over original; five are below Rust here. Small supplied,
medium supplied/flat regress versus growth-only, whereas medium/large ANN improve.
**Large ANN remains 344.9 ms versus Rust217.1 ms**, and large supplied/flat builds
still trail Rust. Previous windows show small-build wins reversing; this report
does not hide them or promise universal dominance.

## Query median / p95 microseconds

320 warmed calls/mode. Same queries, exact input bytes, budgets and timing boundaries.

| Documents | Mode | Original .NET | Growth-only .NET | Rust | Final .NET |
|---|---|---:|---:|---:|---:|
| 128 | Supplied tables | 78.150 / 92.485 | 49.200 / 52.005 | 95.200 / 103.920 | 46.500 / 50.300 |
| 128 | Trained flat | 75.600 / 84.625 | 46.800 / 51.805 | 91.000 / 104.805 | 46.700 / 50.920 |
| 128 | Trained ANN | 76.700 / 91.220 | 46.800 / 52.355 | 83.000 / 105.315 | 47.600 / 54.210 |
| 512 | Supplied tables | 230.700 / 300.235 | 143.200 / 190.600 | 195.550 / 218.055 | 140.300 / 160.690 |
| 512 | Trained flat | 231.050 / 310.085 | 142.600 / 161.515 | 198.150 / 218.905 | 140.650 / 163.390 |
| 512 | Trained ANN | 234.700 / 319.315 | 148.900 / 180.625 | 195.950 / 215.820 | 140.500 / 149.910 |
| 2048 | Supplied tables | 502.450 / 618.415 | 267.150 / 304.685 | 296.750 / 347.525 | 266.700 / 307.305 |
| 2048 | Trained flat | 514.950 / 677.720 | 269.650 / 305.255 | 293.700 / 350.560 | 267.350 / 300.945 |
| 2048 | Trained ANN | 507.250 / 581.295 | 267.400 / 304.235 | 294.100 / 369.745 | 267.900 / 311.420 |

Final retrieval medians/p95 beat original and Rust in these nine observed cases.
**Large ANN is not equivalent-quality native parity:** managed/Rust recall
.7296875/.7203125, cross-runtime overlap .8546875. Other mode/tier overlap is1.
Final versus original **and** growth-only has exactly identical ordered ids and
scores in every workload. Recall was not traded for performance.
Several query median/p95 values regress against growth-only; retain these small
changes rather than interpreting every measurement as an improvement.

Recall@10 .NET/Rust: supplied small/medium1/1; supplied large .9984375/.9984375;
trained small .9546875/.9546875; trained medium .8359375/.8359375; large flat
.7296875/.7296875. These are synthetic retrieval-core workloads, not encoder
inference or paper-scale claims. Topology/RNG differ between ports.

## Residual cost and limitations

The predeclared ABBA ABBA instrumented check finds 40,950 classic L2 assignment
searches/build allocating **14,414,400→1,639,120 bytes** (~352→40.03 bytes/call);
total build allocations **27,772,040→14,996,760 bytes**. Aggregate assignment
median213.27→204.76 ms; total build361.53→359.15 ms. One adjacent pair regresses.
Thus the reported standalone L2 microbenchmark regression is not a consistent
consumer regression here; neither is this strong evidence of a universal speedup.
The small supplied-table probe also slows slightly. See its complete raw samples.

Classic assignment search remains the dominant residual large ANN cost (~205 ms
per build in that separate instrumented window). A next investigation could count
distance evaluations/heap operations and locking costs in classic traversal, but
requires shared-library work and careful topology/quality preservation. No further
speculative code change was made. Allocation reductions alone do not guarantee
latency improvements, particularly for warm per-query measurements.

Final warmed retrieval allocations remain roughly2.15/4.83/7.09 KB for the three
tiers, versus original75.5/198.2/516.0 KB. This is current-thread allocation, not
retained scratch/RSS. All modes' throughput, allocation totals, load samples and
saved sizes remain in summary/raw JSON. The managed file omits its graph/rebuilds
it on load; Rust serializes/deserializes the graph. Those formats/load algorithms
must not be treated as identical compression or load efficiency.

## Evidence and reproduction

`sources.json` includes production/harness/graph/search source SHA256 fingerprints.
`managed-binaries.json`, `baseline-binaries.json` and `original-binaries.json`
identify final, growth-only and original frozen DLLs. `binaries.json` pins the
native/managed executables. `provenance.json` records predecessor source manifests.
The residual graph check compares every serialized assignment/routing graph
across both versions, not just returned hits.

Hnsw DLL SHA256:

* Original: `27043F219CF82BF10F94538DCC5B8DC94560DA191D857F88C241706F4364A73F`
* Growth-only: `32B1508C214F3F91F1AF8BBC0E51E8BCA9D14E864D6F635516CBC5EE846F9688`
* Final: `CEC2CFAB2BBC59D1D1C8EA2CF87A02770D51EE1190BD7AD20051E8408D595BE0`

```powershell
.\bench\run.ps1 -ValidationGate C:\path\Invoke-PortValidation.ps1 `
  -HnswNetProject C:\src\ericstj\Hnsw.Net\src\Hnsw.Net\Hnsw.Net.csproj `
  -ResultName new-final-rerun `
  -BaselineDirectory C:\src\ericstj\Tachiom.Net\artifacts\perf-growth `
  -OriginalDirectory C:\src\ericstj\Tachiom.Net\artifacts\perf-baseline
```

Result directories are never overwritten. All heavy work uses the shared gate;
no competing port benchmark executes inside this window. External foreground work
and hybrid-core scheduling/thermal effects remain possible; all samples are kept.

Final Release build, **32 normal tests and32 no-HW-intrinsic tests**, format verify,
pack succeeded. Existing numerical/routing oracle tolerances are unchanged.
No shared-source edits, production changes, commits or publishing were performed
in this final follow-up.
