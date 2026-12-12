# Classic HNSW build/assignment attribution

Two bounded call-site probes, before/after the shared Hnsw.Net geometric chunk
growth fix. Production Tachiom.Net and Hnsw.Net sources are not instrumented or
modified. `profile-build.ps1` generates ignored copies of two owned source files
with timing/allocation scopes around their existing Hnsw constructor/Add/Search
calls, then compiles a separate profiling executable against a chosen frozen DLL.
Algorithms, inputs, seeds, epochs, budgets and numerical reductions are unchanged.

Runtime .NET 10.0.16, one numerical worker, tiered compilation disabled, same
deterministic binary inputs as the [complete comparison](../2026-12-11-i7-13800h-growth/README.md).
One warm build and three measured builds per case; below are medians, with every
sample retained. Elapsed/current-thread allocation scopes are instrumentation,
not replacements for the uninstrumented full-matrix benchmark. Scope overhead is
not subtracted. Whole-graph scopes include Add/constructor scopes: do not sum both.

## Exact operation counts and matched upstream work

| Workload | Index shapes per build | Add calls | Classic Search calls |
|---|---|---:|---:|
| Small supplied tables | One 32-vector, dimension-16 routing graph | 32 | 0 |
| 2048-document trained ANN | Four 128-vector, dimension-64 assignment graphs; one 128-vector, dimension-64 routing graph | 512 assignment + 128 routing | 40,950 |

Large corpus: 16,374 token vectors; 8,192 training rows (64 points × 128
centroids). Three Lloyd epochs each search 8,192 rows; final assignment searches
all 16,374: `3*8192+16374 = 40950`. Each epoch rebuilds 128 centroids, as does
final assignment, then one routing graph: `5*128 = 640` inserted points.
Counters match these values in every measured before/after build.

`rust-settings-and-builds.log` comes from an example including the **same pinned
Rust benchmark build function**, not an alternative implementation. It prints
the configurations constructed identically to that function and actual input
dimensions/counts. Upstream's actual build log confirms 16,374 / 8,192 / 128.
The pinned vectorium Lloyd loop executes exactly three full assignment passes;
its default index-refresh policy rebuilds every pass. Native Search/Add totals
above are source-derived from these observed sizes and loops, not fabricated
native call counters.

Both implementations use M=32, construction ef=200; assignment k=1, ef=16,
lambda=0; routing query ef=64, k=10, probes=20, candidates=256, lambda=.1.
Coarse/PQ epochs=3, seed=42, PQ cap=1024, four 256-entry PQ subspaces,
no centering/residual normalization, one worker. Supplied-table mode does **not**
run training; the generic native probe's printed `train` field is unused there.
Graph topology/RNG and native binary16 versus managed binary16-rounded float32
storage still differ. The large ANN native quality difference remains disclosed.

Pins: TACHIOM `61e52e13a4545b003eed02886b38bf58bdfd422b`, vectorium
`1ac1b82e877369a2910b8e638e5b1884d8a3ef0e`, kANNolo
`8757ca3a0b9f739c993629f1c3849d15388144fa`. Relevant source:
TACHIOM `src/kmeans.rs` and `src/tachiom.rs`; vectorium
`src/clustering/{kmeans,lloyd,index_assign}.rs`; native benchmark `bench/native.rs`.

## Measured costs

| Case / scope | Before ms | After ms | Before allocated bytes | After allocated bytes |
|---|---:|---:|---:|---:|
| Small total build | 20.3841 | 2.0379 | 268,644,800 | 212,440 |
| Small routing graph | 18.1303 | .1052 | 268,457,992 | 25,632 |
| Large ANN total build | 523.5102 | 412.0233 | 1,369,642,000 | 27,772,128 |
| Large ANN all five graph builds | 232.7701 | 111.6393 | 1,343,141,304 | 1,271,584 |
| Large ANN 40,950 classic searches | 234.7346 | 245.2642 | 14,414,400 | 14,414,400 |

Small graph construction changes from 89.8% to 5.3% of elapsed build time and
99.93% to 12.07% of build allocations. Largest single Add allocation:
268,435,832 bytes before; 5,080 after (small) / 40,920 after (large).
This directly confirms the oversized first-chunk cost, not a workload-count mismatch.

After the fix, classic assignment Search remains **58.9% of large build elapsed
time and 51.9% of its allocations**, at exactly 352 bytes/call. All graph builds
are another 27.1% of elapsed time and 4.58% of allocations. Raw Add-only elapsed,
bytes, per-call maxima and process-wide totals are preserved in before/after JSON;
`summary.json` avoids double-counting nested scopes.

The separate uninstrumented Rust probes measured small builds
2.507 / 2.5228 / 2.7036 ms and large ANN builds
227.7037 / 227.381 / 222.7991 ms. These are configuration validation/profiling
windows, **not** the matched before/Rust/after performance results.

The next shared investigation should target classic top-1 Search traversal and
result materialization: 14.4 MB of result-path allocations are now exposed. A
caller-buffer/batched result API might remove these bytes without changing graph
semantics, but CPU benefit requires profiling the distance/heap/locking paths too.
No lower ef/probe budgets, topology changes, shared-source edits or speculative
query-table rewrite were made here.

## Reproduction and identities

```powershell
.\bench\profile-build.ps1 -ValidationGate C:\path\Invoke-PortValidation.ps1 `
  -HnswProfileDirectory C:\src\ericstj\Tachiom.Net\artifacts\perf-pre-growth -Label before-rerun
.\bench\profile-build.ps1 -ValidationGate C:\path\Invoke-PortValidation.ps1 `
  -HnswProfileDirectory C:\src\ericstj\Hnsw.Net\src\Hnsw.Net\bin\Release\net10.0 -Label after-rerun
```

The old DLL remains frozen in ignored artifacts. SHA256 identities:

* Before Hnsw.Net.dll: `AB4EC3282D9929AC7323CBE8AF641961D7056CF260440F6D604F2F82984E7ABD`
* After Hnsw.Net.dll: `32B1508C214F3F91F1AF8BBC0E51E8BCA9D14E864D6F635516CBC5EE846F9688`

`before-sources.json` / `after-sources.json` record original/copied sources and the
chosen frozen DLL. Full normal-build graph/search source hashes are in the linked
matrix's `sources.json`; baseline hashes remain in its predecessor directory.
All execution/build/aggregation runs used the shared gate; nothing was installed.
