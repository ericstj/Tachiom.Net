# Tachiom.Net

Unofficial, managed `net10.0` port of the CPU retrieval core of
[TACHIOM](https://github.com/tusKANNy/tachiom), pinned to
`61e52e13a4545b003eed02886b38bf58bdfd422b` (MIT).
Namespace: `TachiomNet`. No encoder, Python service, ONNX or native runtime is required.

## Retrieval pipeline

* Token-Aware Clustering: group by vocabulary id, compute sum-of-variances spread,
  allocate by `sqrt(frequency) * spread` with upstream micro/small/active floors,
  caps and budget reconciliation, then run per-group Lloyd or e-means.
  Insufficient budgets fall back to global k-means, as upstream does.
  Explicit global clustering is also supported and needs no vocabulary ids.
* Binary16-rounded corpus/coarse centroids; optional dataset mean-centering.
* Hierarchical quantization: store each token's TAC coarse id plus one byte per
  residual PQ subspace (256 codewords each). Optional residual normalization stores
  the original binary16 norm. Original token vectors are not retained.
* Inner-product HNSW coarse routing, deduplicated document postings, per-query-token
  best coarse-score accumulation, candidate budget and optional alpha pruning,
  then ADC lookup-table MaxSim reranking and optional beta stall termination.
* Concurrent search; versioned, checksummed save/load. Loading rebuilds
  the routing graph. Package dependencies use the existing managed Hnsw.Net port.

## Use

```csharp
using TachiomNet;

// Flattened rows from your late-interaction encoder, in document order.
// vectors.Length == tokenIds.Length * dimension; docLengths.Sum() == tokenIds.Length.
// Build needs at least 256 total token rows for the upstream 256-way PQ codebooks.
using TachiomIndex index = TachiomIndex.Build(dimension, vectors, tokenIds, docLengths,
    new BuildOptions { CentroidCount = 256, Subspaces = 4 });
IReadOnlyList<SearchResult> hits = index.Search(queryTokenVectors, k: 10,
    new SearchOptions { CentroidProbes = 20, CandidateCount = 500 });
using (var output = File.Create("corpus.tachiom")) index.Save(output);
using var input = File.OpenRead("corpus.tachiom");
using TachiomIndex loaded = TachiomIndex.Load(input);
```

Document ids are zero-based ordinals. Input rows and supplied coarse centroids must
be finite and binary16-representable; they are rounded once to binary16. Query rows
and PQ codebooks are float32. Dimension must be divisible by the positive PQ
subspace count, itself a multiple of four. Document lengths must be nonnegative and
sum exactly to the number of token rows. Token ids are nonnegative `long` values,
need not be dense or sorted, and have one entry per corpus token in TAC mode; queries need no ids.
Empty documents produce no candidates. Empty queries and `k = 0` return no hits;
negative k, nonfinite values, partial rows and invalid options throw.

`FromPretrained` accepts coarse centroids, explicit token-to-coarse assignments and
PQ codebooks in `[subspace, 256, dimension/subspaces]` order. It does not apply mean
centering: supply all components in the same coordinate system. It also supports
small or empty corpora when pretrained codebooks are available. Caller buffers are
copied. Neither search nor scoring normalizes embeddings automatically. Centered
scores retain the upstream query-dependent shift; do not compare absolute scores
across centered and uncentered indexes.
Dispose indexes when finished; disposal must not overlap search or save.
Search scratch is isolated per concurrent call and reused by the index; its buffers
are retained up to observed query size/concurrency until disposal. Coarse-dot caching
is bounded, and large document collections use sparse candidate accumulation.

For a complete runnable **synthetic** build/search/persistence example:

```pwsh
dotnet run -c Release --project examples\Tachiom.Example
```

## Training and query options

At the pinned upstream, e-means (`KMeansSolver::Emeans`), training sample budgets
(`pq_sample_size`, TAC's `max_sample_size`) and query lambda are real selectable
functionality, not just experimental scripts. This port exposes:

```csharp
var build = new BuildOptions
{
    Clustering = ClusteringStrategy.TokenAware, // Or Global; pass [] for tokenIds.
    CoarseSolver = KMeansSolver.EMeans,
    ProductQuantizerSolver = KMeansSolver.EMeans,
    Epochs = 2.5,                         // Coarse epoch budget.
    ProductQuantizerEpochs = 2,            // Independent PQ epoch budget.
    MaximumTrainingVectorsPerToken = null, // Automatic TAC sampling.
    ProductQuantizerSampleSize = 100_000,
};
var search = new SearchOptions { RoutingEf = 100, CentroidProbes = 20, Lambda = 0.1f, Alpha = null };
```

Null epoch budgets use upstream defaults: 10 for Lloyd, 2 for e-means. Lloyd
requires whole epochs; e-means supports fractional epochs. E-means includes the
dimension-dependent fitted batch/step laws, cosine schedule, EMA mass decay,
Gumbel-top-k donor revival every five updates and final exact closing means.
`EMeansRecipe.Resolve(n, k, dimension, epochs)` exposes the actual training recipe.

TAC automatically samples groups above one million rows using
`min(10M, n, max(1M, 78*k, floor(n / max(1, 2*epochs))))`. An explicit
`MaximumTrainingVectorsPerToken` overrides this; `int.MaxValue` disables sampling.
`TokenAwareClustering.GetTrainingSampleSize(...)` evaluates the same rule without
allocating vectors. Every original row still receives a final assignment.
Global clustering trains on `min(n, max(k, GlobalTrainingPointsPerCentroid*k))`
uniformly sampled rows (64 points/centroid by default), then assigns the full corpus.

`GlobalAssignment` selects `Auto` (ANN from 4096 centroids), `On`, or `Off`.
As in the pinned source, this applies only to **global** clustering; TAC uses exact
assignment. Global Lloyd rebuilds an HNSW every epoch; both global solvers use an
HNSW for final full-corpus assignment (M=32, construction ef=200, search ef=16).
E-means training instead builds an IVF over its centroids: `4*sqrt(k)` lists rounded
up to a power of two and capped at k, ten-epoch Lloyd coarse training on at most
20 rows/list, 16 list probes, and re-filing moved centroids after every mini-batch
while retaining the coarse quantizer. These training-index parameters currently
use upstream defaults rather than exposing every upstream tuning knob.
The managed HNSW topology and floating-point reductions can change assignments;
ANN is not promised to produce exact-nearest assignments or identical Rust graphs.
`MaxDegreeOfParallelism` bounds parallel PQ-subspace training without changing
process-wide thread settings; set it to 1 for single-worker builds.

PQ sampling uses residual variance and `sqrt(frequency)` token-type quotas in TAC
mode, or a uniform sample in global mode. It is disabled when its budget covers
the corpus. The pinned upstream stratifier excludes singleton token types and can
underfill its requested budget after quota capping/reconciliation. This behavior
is retained; if fewer than 256 rows survive, build throws with instructions to
increase the budget. It does not silently substitute a different sampler.

`SearchOptions.RoutingEf` overrides `BuildOptions.RoutingEf` per search without
changing shared graph settings. The routing policy preserves kANNolo's independent
beam/result budgets, including `RoutingEf < CentroidProbes`, and forced expansion
until enough nodes have been scored (or no reachable nodes remain).

`Lambda` is a finite nonnegative relative expansion margin; null/zero disable
relaxation. Let `e = max(1, RoutingEf)`, `p = CentroidProbes` and `d_e` be the
e-th smallest negative-inner-product distance scored so far. The pool retains
the best `max(p,e)` nodes. Once at least e nodes are available, expansion eligibility
is `d <= d_e + abs(d_e)*Lambda`. Eligible unexpanded evictions/out-of-pool nodes
remain in a relaxed tail. Ineligible evictions are permanently canceled, even
when a later threshold loosens for `Lambda > 1`. Stopping is suppressed while
fewer than p nodes have been scored. This is traversal, not output post-filtering
or an ef multiplier. All adjacency traversal stays in Hnsw.Net; TACHIOM supplies
only a per-query stop condition. Equal-distance traversal uses managed stable
insertion order rather than promising Rust heap tie-order identity.

## Scope and compatibility

This is a source-derived implementation of TAC, two-level residual PQ and staged
candidate retrieval, **not an exact-search substitute**. Approximation can change
rankings; probing fewer centroids or pruning candidates can return fewer than k hits.
The upstream Rust/Python index file format is not supported.

Training uses a managed port of rand 0.8's ChaCha12/PCG seeding and sampling stream.
Floating-point kernels and deterministic token-id ordering can still differ from
upstream's reductions and randomly ordered HashMap groups; this is not exhaustive
or bitwise upstream parity. Hnsw.Net implements HNSW with inner product, not
kANNolo's exact graph construction/RNG. Equal-score results use ascending document
ids for deterministic ordering. Global training supports both flat and source-derived
ANN assignment paths. Sampling bounds
training work, but build still materializes full corpus/residual float buffers.
Do not assume the paper's billion-token build performance or recall measurements.

Routing uses the [pinned kANNolo beam semantics](https://github.com/TusKANNy/kannolo/blob/8757ca3a0b9f739c993629f1c3849d15388144fa/src/graph/graph.rs#L110-L250)
over Hnsw.Net's graph, not kANNolo's graph construction or upper-level topology.
Native and managed full-index rankings therefore need not agree on larger graphs.

TAC vocabulary groups assume token identity is a useful clustering signal. Reusing
ids from a different tokenizer/model, or applying vocabulary grouping to image
patches, is not validated. No checkpoint is bundled, and the MIT source license does
not grant rights to any encoder, checkpoint or dataset.

## Build and verification

Adaptive routing requires the locally unreleased **Hnsw.Net 0.1.5-dev**.
Tachiom.Net is correspondingly versioned **0.1.0-dev** while this dependency is
unreleased. The default dependency is a portable `PackageReference`, not a sibling checkout.
Standard restore/CI requires that package on a configured feed; it has not been
published by this work. For local development only, opt into the updated project:

```pwsh
$env:HnswNetProject = (Resolve-Path ..\Hnsw.Net\src\Hnsw.Net\Hnsw.Net.csproj).Path
```

Run the commands below in that shell, then remove `Env:\HnswNetProject` when done.
Packing with this override still emits a `Hnsw.Net >= 0.1.5-dev` package dependency,
not a project path or embedded graph implementation. Release requires making the
updated dependency available and choosing its release version; no publishing
operation is performed here.

```pwsh
dotnet build Tachiom.Net.sln -c Release
dotnet test Tachiom.Net.sln -c Release --no-build
dotnet format Tachiom.Net.sln --verify-no-changes --no-restore
dotnet pack src\Tachiom.Net\Tachiom.Net.csproj -c Release --no-build -o artifacts
```

`tools\generate-oracle.ps1` executes the pinned upstream Rust crate to regenerate
the committed pretrained-codebook oracle (requires upstream's Rust nightly and C++
build prerequisites). This checkout also generated it with the installed Rust
1.100.0 compiler using process-local nightly-feature bootstrap:

```pwsh
.\tools\generate-oracle.ps1 -Toolchain 1.100.0 -UseBootstrap
```

No Rust toolchain is installed by the script. The oracle covers normalized and unnormalized residual encoding,
variable query/document lengths, restricted routing/candidates, alpha/beta pruning
and damped-spread allocation. Four additional full upstream build/search cases use a 256-token
initialization-independent corpus, with centering and residual normalization both
on and off. Further native oracles check e-means recipes (including fractional
passes and dimension-dependent revival), full/capped two-cluster closing means,
and sampled TAC/global builds with both solvers. Sampled-build tests compare best
document identities and bound score differences to 0.1 for three-token unit-vector
queries; they do not assert identical stochastic codebooks. Tests also cover lossy
compressed search, persistence, concurrent per-query beams, invalid options and
lambda validation and persistence. 108 pretrained search cases include positive
lambda and independent ef/probe budgets. A further 140 actual native
`GraphTrait::beam_search` cases run on explicit identical ground graphs and compare
both returned ids/distances and expansion traces: relaxed-tail discovery,
`lambda > 1` cancellation, negative/zero/positive thresholds, `ef < k`, forced
expansion, disconnected nodes and stable equal-pool insertion. These do not assert
all Rust tail-heap tie orders. No pretrained inference or large-graph parity is tested.

For reproducible managed-versus-pinned-Rust build/query measurements, see
[bench/README.md](bench/README.md). These are deterministic synthetic retrieval
workloads, not encoder inference or paper-scale recall measurements.

See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) and [LICENSE](LICENSE).
