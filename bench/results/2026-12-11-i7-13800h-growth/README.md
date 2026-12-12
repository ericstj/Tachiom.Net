# Geometric HNSW allocation fix: complete rerun

[Prior optimized matrix](../2026-12-11-i7-13800h-optimized-dense/README.md),
[workload/methodology](../../README.md),
[call-site allocation attribution](../build-callsite-2026-12-11/README.md).
All nine before/Rust/after workloads were rerun in one shared mutex acquisition.
Before is the optimized port with pre-growth-fix Hnsw.Net DLLs frozen locally;
after differs only by the validated shared allocation fix. No Tachiom algorithm,
query budget, RNG, dtype, model/input or production dependency-version change.

TACHIOM `61e52e13a4545b003eed02886b38bf58bdfd422b`, kANNolo
`8757ca3a0b9f739c993629f1c3849d15388144fa`; .NET 10.0.16, Rust 1.100.0 native-CPU
Release; i7-13800H / Windows x64, one numerical worker, Vector<float> width 8,
AVX2 available / AVX-512F unavailable. Source/DLL/input hashes and all raw samples
are retained. Every before/after ranked id and score is exactly equal in every mode.

## Build median milliseconds (three samples)

| Documents | Mode | Before .NET | Rust | After .NET |
|---|---|---:|---:|---:|
| 128 | Supplied tables | 19.025 | 2.815 | 2.062 |
| 128 | Trained flat | 74.761 | 9.330 | 8.309 |
| 128 | Trained ANN | 135.915 | 18.799 | 17.567 |
| 512 | Supplied tables | 25.335 | 13.358 | 7.939 |
| 512 | Trained flat | 64.647 | 21.584 | 16.989 |
| 512 | Trained ANN | 200.145 | 98.541 | 74.466 |
| 2048 | Supplied tables | 79.299 | 54.725 | 64.775 |
| 2048 | Trained flat | 148.262 | 108.580 | 93.959 |
| 2048 | Trained ANN | 482.256 | 230.100 | 388.243 |

Managed build medians improved in all nine cases; seven are below Rust here.
Large supplied-table and ANN build still trail Rust. Previous windows show
substantial timing variation; do not treat these as universal guarantees or
interpret small differences as robust wins. The direct allocation probe confirms
the removed 256 MiB first-chunk cost independently of these timing samples.

## Query median / p95 microseconds (320 calls)

| Documents | Mode | Before .NET | Rust | After .NET |
|---|---|---:|---:|---:|
| 128 | Supplied tables | 50.200 / 57.970 | 113.400 / 159.130 | 56.000 / 62.085 |
| 128 | Trained flat | 54.550 / 65.115 | 99.700 / 135.010 | 55.850 / 61.405 |
| 128 | Trained ANN | 59.550 / 66.405 | 89.650 / 124.905 | 51.100 / 59.120 |
| 512 | Supplied tables | 144.900 / 173.000 | 236.000 / 284.120 | 155.100 / 196.155 |
| 512 | Trained flat | 157.350 / 190.050 | 209.900 / 255.535 | 150.050 / 184.260 |
| 512 | Trained ANN | 176.500 / 228.560 | 213.400 / 269.770 | 149.000 / 174.660 |
| 2048 | Supplied tables | 279.700 / 358.265 | 375.000 / 532.520 | 282.400 / 352.615 |
| 2048 | Trained flat | 280.250 / 370.190 | 374.950 / 419.850 | 278.800 / 376.960 |
| 2048 | Trained ANN | 288.750 / 337.175 | 344.700 / 454.840 | 287.500 / 377.980 |

Managed query medians are below Rust in all nine observed cases, **not an
equivalent-quality claim for large ANN**. Several query medians/p95 regress against
the pre-growth binary, despite no query-algorithm change. These samples include
scheduling/thermal/GC noise on a shared hybrid laptop CPU; none were discarded.

Recall .NET/Rust: supplied small/medium 1/1, supplied large .9984375/.9984375;
trained small .9546875/.9546875; trained medium .8359375/.8359375; large flat
.7296875/.7296875; large ANN .7296875/.7203125. Cross-runtime top-10 overlap is 1
except large ANN .8546875. Native/managed topology and RNG differences persist.
Saved formats and load algorithms still differ; see raw summary rather than
comparing their byte counts as identical compression formats. No RSS claims.

## Reproduction and verification

```powershell
.\bench\run.ps1 -ValidationGate C:\path\Invoke-PortValidation.ps1 `
  -HnswNetProject C:\src\ericstj\Hnsw.Net\src\Hnsw.Net\Hnsw.Net.csproj `
  -ResultName growth-rerun -BaselineDirectory C:\src\ericstj\Tachiom.Net\artifacts\perf-pre-growth
```

Release build, 32 normal tests, 32 tests with `DOTNET_EnableHWIntrinsic=0`, format
verification and pack completed against the newly frozen dependency. Existing
pinned upstream numerical/routing oracles and tolerances are unchanged. No
Hnsw.Net source edits were made by this port. Full prior matrices remain intact.
