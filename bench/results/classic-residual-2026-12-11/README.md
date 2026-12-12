# Fixed-order L2 assignment consumer check

Question: does the classic Hnsw.Net EuclideanL2 microbenchmark latency regression
persist in actual TACHIOM ANN training? This is a separate **instrumented consumer
probe**, not additional samples pooled into the [final full matrix](../2026-12-11-i7-13800h-classic-final/README.md).

Predeclared order: **growth, classic, classic, growth, growth, classic, classic,
growth** (ABBA ABBA). Every process warms both cases once, then records three
builds/case. Four processes and 12 build samples/implementation, all retained.
The entire eight-process comparison ran under one shared validation mutex.
No repeat-until-win, trimmed observations or post-hoc order changes.

Inputs/settings remain those of the full matrix: i7-13800H / Windows x64,
.NET 10.0.16, tiered compilation disabled, one numerical worker. Large case is
2048 documents, 16,374 token vectors, dimension 64, 128 centroids, three Lloyd
epochs over 8192 training vectors; M32, construction ef200, k1/search ef16.
Exactly **40,950 classic L2 searches** and 640 Adds/build were preserved.
The profiler compiles generated copies of owned call sites against each frozen
DLL; no production or Hnsw.Net source is instrumented/edited.

## All-sample medians

| Metric | Growth-only baseline | Final classic-search change |
|---|---:|---:|
| Large ANN build, ms | 361.5341 | 359.1543 |
| 40,950 assignment searches, ms | 213.27425 | 204.75665 |
| Search allocated bytes/build | 14,414,400 | 1,639,120 |
| Search allocated bytes/call | 352 | 40.02735 |
| Total build allocated bytes | 27,772,040 | 14,996,760 |
| Small supplied-table build, ms | 1.75045 | 1.85725 |
| Small supplied-table build allocated bytes | 212,440 | 212,440 |

Final search allocation includes 1,120 bytes of first-use index scratch across
the four newly constructed assignment graphs; the warmed result path is 40
bytes/call. Baseline samples also retain occasional first-use overhead rather
than imposing an artificially exact allocation constant on every run.

Per-process search-time medians in execution order:

| Process | Implementation | Assignment ms |
|---|---|---:|
| 0 | Growth | 250.2828 |
| 1 | Classic | 204.6946 |
| 2 | Classic | 204.8187 |
| 3 | Growth | 215.5865 |
| 4 | Growth | 211.0484 |
| 5 | Classic | 228.9731 |
| 6 | Classic | 199.2641 |
| 7 | Growth | 212.1083 |

The aggregate assignment median improves about 4%; the total build median is
nearly unchanged (0.7% lower). **The L2 microbenchmark regression is not reproduced
as a consistent consumer regression here.** One adjacent pair does regress
(211.05→228.97 ms); small supplied-table build median also rises. These mixed
samples do not disprove the microbenchmark or establish a universal speedup.
They show a repeatable large allocation reduction, with latency subject to
runtime/scheduler/thermal effects on this shared hybrid CPU.

## Graph and result preservation

Warm builds serialize every assignment graph and the routing graph outside
measured operations. SHA256 digests of the **entire serialized Hnsw indexes**
match across all eight processes: four assignment graphs plus the routing graph
for large ANN, and one routing graph for small supplied tables. This covers
graph adjacency, stored vectors and saved parameters, not just equal query hits.
Exact ordered ids and scores are checked separately in all nine full-matrix cases.
`summary.json` retains the graph digests and every measured observation.

Frozen Hnsw.Net DLL SHA256:

* Growth-only: `32B1508C214F3F91F1AF8BBC0E51E8BCA9D14E864D6F635516CBC5EE846F9688`
* Final: `CEC2CFAB2BBC59D1D1C8EA2CF87A02770D51EE1190BD7AD20051E8408D595BE0`

Final source hashes are in the full matrix's `sources.json`; generated profiler
sources and chosen DLLs are recorded in `growth-sources.json` / `classic-sources.json`
in the call-site results directory. `provenance.json` fingerprints frozen profile
assemblies/scripts. Raw binaries/generated sources remain ignored local artifacts.

## Reproduction

Prepare each instrumented executable using the shared gate (does not run it):

```powershell
.\bench\profile-build.ps1 -ValidationGate C:\path\Invoke-PortValidation.ps1 `
  -HnswProfileDirectory C:\src\ericstj\Tachiom.Net\artifacts\perf-growth -Label growth -PrepareOnly
.\bench\profile-build.ps1 -ValidationGate C:\path\Invoke-PortValidation.ps1 `
  -HnswProfileDirectory C:\src\ericstj\Hnsw.Net\src\Hnsw.Net\bin\Release\net10.0 -Label classic -PrepareOnly
.\bench\residual-classic.ps1 -ValidationGate C:\path\Invoke-PortValidation.ps1
```

Scripts refuse to overwrite existing frozen runs. On reproduction, choose new
artifact/result paths in the scripts first; preserve the recorded window.
To reaggregate existing samples only, run under the gate:
`python bench\summarize-classic.py bench\results\classic-residual-2026-12-11`.
