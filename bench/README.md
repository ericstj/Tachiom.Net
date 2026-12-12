# Matched managed / pinned Rust retrieval benchmarks

Latest: [final shared-search full matrix](results/2026-12-11-i7-13800h-classic-final/README.md)
and [fixed-order L2 consumer check](results/classic-residual-2026-12-11/README.md).
Earlier: [shared allocation-fix matrix](results/2026-12-11-i7-13800h-growth/README.md)
and [classic HNSW call-site attribution](results/build-callsite-2026-12-11/README.md).

`run.ps1` builds the current managed source and the actual TACHIOM Rust crate at
`61e52e13a4545b003eed02886b38bf58bdfd422b`, then runs both implementations serially
under one caller-supplied validation mutex acquisition. No benchmark implementation
is substituted for upstream. No encoder or checkpoint is involved.

```powershell
.\bench\run.ps1 -ValidationGate C:\path\Invoke-PortValidation.ps1 `
  -HnswNetProject C:\path\Hnsw.Net\src\Hnsw.Net\Hnsw.Net.csproj
```

The supplied gate must coordinate with other CPU work on the machine. Do not wrap
this command in another acquisition of the same gate. Rust 1.100.0, its existing
C++ build prerequisites, Python with NumPy, .NET 10 and the pinned `.upstream`
checkout must already exist. The script installs nothing and changes no machine
configuration. Bootstrap and thread/compiler settings are process-local. Rust is
built offline, locked, Release with `-C target-cpu=native` and process-local
`RUSTC_BOOTSTRAP=1`; managed code is Release with tiered compilation disabled.
Binary inputs, compiler output and native build files remain ignored in `artifacts`
and `.upstream`; text measurements are under `bench\results`.

## Workloads and measurement boundaries

* Seed 20261211 (+ tier ordinal); 128/512/2048 variable-length documents (4–12 tokens),
  dimensions 16/32/64, 32/64/128 coarse centroids, 64 queries with 3/4/6 token rows.
  Shared binary16-rounded float32 corpus/coarse values, supplied float32 PQ tables
  (four 256-way subspaces), assignments and query bytes are consumed by both runtimes.
  The summary records input SHA256 hashes. These are synthetic inputs, not learned
  model checkpoints or production document embeddings.
* Three modes: `pretrained` isolates provided-table encoding/graph build and query;
  `trained-flat` runs real global Lloyd/PQ training with ANN off; `trained-ann` runs
  the same training with ANN forced on. The latter is below the automatic 4096
  centroid threshold: it exercises the path, not an optimal acceleration regime.
* End-to-end training uses 3 coarse epochs and 3 PQ epochs, seed 42, 64 global
  sample rows/centroid, PQ sample cap 1024, no centering or residual normalization.
  HNSW M=32/construction ef=200. Query k=10, 20 probes, candidate cap min(256,docs),
  ef=64, lambda=0.1, alpha/beta disabled. HNSW topology/RNG differs between ports.
* One numerical worker: verified Rayon pool size 1; managed processor count 1 and
  PQ parallelism bound 1. Queries are sequential. NumPy exact truth uses non-BLAS
  `einsum(..., optimize=False)` outside timed regions. Numerical-library thread
  environment variables are also set to 1.
* Input file decoding and exact-truth generation are excluded. Build timing starts
  with decoded in-memory arrays and ends with a searchable index; native float32
  to binary16 conversion, encoding and all index construction are included.
  Training modes include coarse training, PQ sampling/training, encoding and routing.
* Each mode warms one complete build and three query sweeps; then measures three
  builds, retaining the last index. After another query sweep, five sweeps (320 calls)
  measure retrieval only. Hit export/aggregation is outside the per-call timer.
  Build medians and per-call query median/p95/throughput are reported. Three build
  samples do not establish reliable build p95 estimates. No timer-overhead subtraction.
* Load is measured three times from in-memory serialized bytes. **Managed load
  rebuilds its graph, Rust deserializes its saved graph**: load timings are not the
  same algorithm. Saved-index sizes are measured bytes of each runtime's own format;
  managed saves float32 coarse values without the graph, while native includes its
  graph. These are not a wire-format or compression-efficiency comparison.
* Recall@10 is against exact float32 MaxSim over the shared binary16-rounded corpus;
  cross-runtime top-10 overlap is also recorded. Differing trained codebooks,
  approximate assignments, graph topology and equal-score ordering can change quality.
  Timing ratios are not published as equivalent-quality speedups.
* Managed per-query allocations use the current-thread allocation counter around
  retrieval only. Native allocations and RSS are not measured; no cumulative process
  memory counter is presented as per-index memory. Small-tier ordering is managed
  then native, medium reversed, large managed then native; thermal/order effects remain.

Results are single-machine measurements, not pretrained inference validation,
large-corpus scaling claims or exhaustive upstream parity.

Recorded run: [2026-12-11, i7-13800H](results/2026-12-11-i7-13800h/README.md).

## Profile-guided optimization

[Before / Rust / optimized results](results/2026-12-11-i7-13800h-optimized-dense/README.md)
retain every tier/mode and the original measurements. Search reuses per-call
scratch, caches repeated coarse dot products, partially selects candidates before
sorting, and uses dense posting accumulation only for bounded document counts.
PQ encoding specializes the common one/two-vector dimensions without changing
lane reduction or nearest-centroid tie order. No dependency or query-budget change
is involved. The shared Hnsw.Net traversal implementation also pools its scratch.

To compare an already saved baseline Release output directory in the same window:

```powershell
.\bench\run.ps1 -ValidationGate C:\path\Invoke-PortValidation.ps1 `
  -HnswNetProject C:\path\Hnsw.Net\src\Hnsw.Net\Hnsw.Net.csproj `
  -ResultName comparison -BaselineDirectory C:\path\saved-baseline -CaptureProfile
```

The baseline directory must contain the old benchmark assembly and all its runtime
dependencies, not a freshly rebuilt optimized assembly. Aggregation requires exact
before/after ranked ids and scores in every mode. `-CaptureProfile` uses the existing
`dotnet-trace` tool after timing; it changes no benchmark samples. The command is:

```powershell
dotnet-trace collect --providers Microsoft-DotNETCore-SampleProfiler:0:5 `
  --format Speedscope --output artifacts\bench\profile-after.nettrace -- `
  dotnet bench\Tachiom.Benchmarks\bin\Release\net10.0\Tachiom.Benchmarks.dll `
    artifacts\bench\large.bin artifacts\bench\profile-large.json
python bench\profile.py artifacts\bench\profile-after.speedscope.json profile.json
```

Run profiling and aggregation under the same validation gate too. Profile summaries
are sampled-thread inclusive times (including runtime/waiting effects), not isolated
kernel benchmarks or additional end-to-end timing samples. Raw traces and frozen
baseline binaries remain ignored local artifacts; their hashes and compact results
are recorded. The runner restores its process environment and working directory.
