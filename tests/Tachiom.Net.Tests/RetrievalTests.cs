using System.Text.Json;
using TachiomNet;
using Xunit;

namespace Tachiom.Net.Tests;

public sealed class RetrievalTests
{
    private static Oracle ReadOracle() => JsonSerializer.Deserialize<Oracle>(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")),
        new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;

    [Fact]
    public void ActualUpstreamPretrainedOracleMatchesScoresAndRanking()
    {
        Oracle oracle = ReadOracle();
        foreach (bool normalize in new[] { false, true })
        {
            TachiomIndex index = CreatePretrained(oracle, normalize);
            foreach (var test in oracle.Cases.Where(c => c.Normalize == normalize))
            {
                var hits = index.Search(test.Query, 2, new SearchOptions { CentroidProbes = test.Probes, CandidateCount = test.Candidates, Alpha = test.Alpha, Beta = test.Beta, RoutingEf = test.Ef, Lambda = test.Lambda });
                Assert.Equal(test.Ids, hits.Select(h => h.DocumentId));
                for (int i = 0; i < hits.Count; i++)
                {
                    Assert.InRange(MathF.Abs(hits[i].Score - test.Scores[i]), 0, 2e-6f);
                }
            }
        }
    }

    [Fact]
    public void ActualUpstreamDampedSpreadAllocationMatches()
    {
        List<float> data = [];
        List<long> ids = [];
        foreach (var (id, count, scale) in new[] { (10L, 3, 1f), (20L, 150, 1f), (30L, 300, 1f), (40L, 400, 2f) })
        {
            for (int i = 0; i < count; i++)
            {
                ids.Add(id);
                for (int d = 0; d < 8; d++)
                {
                    data.Add((i * 7 + d * 11) % 23 / 16f * scale);
                }
            }
        }

        var result = TokenAwareClustering.Allocate(data.ToArray(), 8, ids.ToArray(), 25);
        foreach (int[] pair in ReadOracle().Allocation)
        {
            Assert.Equal(pair[1], result[pair[0]]);
        }
    }

    [Fact]
    public void ActualUpstreamCompleteBuildMatchesForInitializationIndependentCorpus()
    {
        float[] vectors = Enumerable.Range(0, 256 * 8).Select(i => (float)(Half)(((i * 17 + i / 8 * 13) % 101) / 64f - 0.75f)).ToArray();
        long[] ids = Enumerable.Range(0, 256).Select(i => (long)(i % 4)).ToArray();
        foreach (var test in ReadOracle().Trained)
        {
            var index = TachiomIndex.Build(8, vectors, ids, Enumerable.Repeat(8, 32).ToArray(), new BuildOptions
            {
                CentroidCount = 4,
                Epochs = 3,
                CenterDataset = test.Center,
                NormalizeResiduals = test.Normalize
            });
            var hits = index.Search(test.Query, 5, new SearchOptions { CentroidProbes = 4, CandidateCount = 32, Alpha = null });
            Assert.Equal(test.Ids, hits.Select(h => h.DocumentId));
            for (int i = 0; i < hits.Count; i++)
            {
                Assert.InRange(MathF.Abs(hits[i].Score - test.Scores[i]), 0, 2e-6f);
            }
        }
    }

    [Fact]
    public void ActualUpstreamEMeansRecipesAndFractionalEpochScheduleMatch()
    {
        foreach (var test in ReadOracle().EMeans_Recipes)
        {
            var recipe = EMeansRecipe.Resolve(test.N, test.K, test.Dimension, test.Epochs);
            Assert.Equal(test.Batch_Size, recipe.BatchSize);
            Assert.Equal(test.Rows, recipe.EpochRows);
            Assert.Equal(test.Steps, recipe.TotalSteps);
            Assert.Equal(test.Tau, recipe.UnusedThreshold);
            Assert.InRange(Math.Abs(recipe.InitialStep - test.Alpha), 0, 1e-12);
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => EMeansRecipe.Resolve(2, 1, 4, 0.01));
    }

    [Fact]
    public void ActualUpstreamEMeansClusteringAndSampledAssignmentsAgreeOnSeparatedGroups()
    {
        float[] vectors = Enumerable.Range(0, 64).SelectMany(i =>
        {
            float sign = i % 2 == 0 ? -1 : 1;
            float noise = i % 8 / 128f;
            return new[] { sign * 3 + noise, sign + noise, 0.5f + noise, -0.5f + noise };
        }).ToArray();
        foreach (var test in ReadOracle().EMeans_Clustering)
        {
            var result = TokenAwareClustering.Train(vectors, 4, Enumerable.Repeat(7L, 64).ToArray(), 2,
                test.Epochs, 2, 128, KMeansSolver.EMeans, test.Cap);
            float[] canonical = result.Centroids.Chunk(4).OrderBy(row => row[0]).SelectMany(row => row).ToArray();
            for (int i = 0; i < canonical.Length; i++)
            {
                Assert.Equal(test.Centroids[i], canonical[i]);
            }
            Assert.Equal(test.Assignments, result.Assignments.Select(c => result.Centroids[c * 4] > 0 ? 1 : 0));
        }
    }

    [Fact]
    public void UpstreamSampledBuildsAndBothSolversRetrieveTheSameBestDocuments()
    {
        Oracle oracle = ReadOracle();
        foreach (var test in oracle.Sampled)
        {
            KMeansSolver solver = test.EMeans ? KMeansSolver.EMeans : KMeansSolver.Lloyd;
            using var index = TachiomIndex.Build(8, oracle.Sampled_Vectors,
                test.Global ? [] : new long[512], Enumerable.Repeat(8, 64).ToArray(), new BuildOptions
                {
                    CentroidCount = 8,
                    Clustering = test.Global ? ClusteringStrategy.Global : ClusteringStrategy.TokenAware,
                    GlobalTrainingPointsPerCentroid = 16,
                    GlobalAssignment = test.Ann ? AnnAssignment.On : AnnAssignment.Off,
                    CoarseSolver = solver,
                    ProductQuantizerSolver = solver,
                    Epochs = 3,
                    ProductQuantizerEpochs = 3,
                    ProductQuantizerSampleSize = 384,
                    CenterDataset = false
                });
            foreach (var query in test.Queries)
            {
                var hits = index.Search(query.Query, 5, new SearchOptions { CentroidProbes = 8, CandidateCount = 64, Alpha = null });
                Assert.Equal(query.Ids[0], hits[0].DocumentId);
                // Stochastic training is not bitwise parity. Bound the self-match score
                // disagreement to 0.1 over a three-token, unit-vector query (score ≈3).
                Assert.True(MathF.Abs(hits[0].Score - query.Scores[0]) <= 0.1f,
                    $"{solver}, global={test.Global}, doc={hits[0].DocumentId}: managed={hits[0].Score}, upstream={query.Scores[0]}");
            }
        }
    }

    [Fact]
    public void AutomaticAndExplicitTrainingBudgetsHaveSourceBounds()
    {
        Assert.Equal(900_000, TokenAwareClustering.GetTrainingSampleSize(900_000, 128, 2));
        Assert.Equal(1_000_000, TokenAwareClustering.GetTrainingSampleSize(2_000_000, 4096, 2));
        Assert.Equal(7_800_000, TokenAwareClustering.GetTrainingSampleSize(20_000_000, 100_000, 10));
        Assert.Equal(10_000_000, TokenAwareClustering.GetTrainingSampleSize(100_000_000, 1_000_000, 2));
        Assert.Equal(2_000_000, TokenAwareClustering.GetTrainingSampleSize(2_000_000, 4096, 2, int.MaxValue));
        Assert.Equal(128, TokenAwareClustering.GetTrainingSampleSize(2_000_000, 4096, 2, 128));
        Assert.Throws<ArgumentException>(() => TokenAwareClustering.Train(new float[64], 1, new long[64], 2,
            microThreshold: 2, smallThreshold: 128, maximumTrainingVectors: 1));
    }

    [Fact]
    public void ValidPqSamplingChangesCompressedScoresAndPersistsThem()
    {
        Oracle oracle = ReadOracle();
        int[] lengths = Enumerable.Repeat(8, 64).ToArray();
        BuildOptions options = new()
        {
            CentroidCount = 8,
            Epochs = 3,
            ProductQuantizerEpochs = 3,
            CenterDataset = false
        };
        using var all = TachiomIndex.Build(8, oracle.Sampled_Vectors, new long[512], lengths, options);
        using var sampled = TachiomIndex.Build(8, oracle.Sampled_Vectors, new long[512], lengths, options with
        {
            ProductQuantizerSampleSize = 384
        });
        float[] query = oracle.Sampled[0].Queries[0].Query;
        SearchOptions search = new()
        {
            CentroidProbes = 8,
            CandidateCount = 64,
            Alpha = null
        };
        var fullHits = all.Search(query, 5, search);
        var sampledHits = sampled.Search(query, 5, search);
        Assert.False(fullHits.SequenceEqual(sampledHits));
        using MemoryStream stream = new();
        sampled.Save(stream);
        stream.Position = 0;
        using var loaded = TachiomIndex.Load(stream);
        Assert.Equal(sampledHits, loaded.Search(query, 5, search));
    }

    [Fact]
    public void InvalidSolverSamplingAndLambdaAreRejected()
    {
        var (vectors, ids, lengths) = Corpus();
        Assert.Throws<ArgumentOutOfRangeException>(() => TachiomIndex.Build(8, vectors, ids, lengths, new BuildOptions { Epochs = 2.5 }));
        Assert.Throws<ArgumentException>(() => TachiomIndex.Build(8, vectors, ids, lengths, new BuildOptions { ProductQuantizerSampleSize = 128 }));
        // The pinned stratifier excludes singleton token ids, rather than backfilling them.
        Assert.Throws<ArgumentException>(() => TachiomIndex.Build(8, vectors, Enumerable.Range(0, ids.Length).Select(i => (long)i).ToArray(), lengths,
            new BuildOptions { ProductQuantizerSampleSize = 256 }));
        using var index = CreatePretrained(ReadOracle(), false);
        float[] query = ReadOracle().Cases[0].Query;
        Assert.Equal(index.Search(query, 2), index.Search(query, 2, new SearchOptions { Lambda = 0 }));
        Assert.NotEmpty(index.Search(query, 2, new SearchOptions { Lambda = 0.1f }));
        Assert.NotEmpty(index.Search(query, 2, new SearchOptions { Lambda = 2 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search(query, 2, new SearchOptions { Lambda = float.NaN }));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search(query, 2, new SearchOptions { Lambda = float.PositiveInfinity }));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search(query, 2, new SearchOptions { Lambda = -0.1f }));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search(query, 2, new SearchOptions { RoutingEf = 0 }));
    }

    [Fact]
    public void PerQueryRoutingBeamIsIsolatedAcrossConcurrentSearches()
    {
        Oracle oracle = ReadOracle();
        using var index = CreatePretrained(oracle, false);
        var narrow = new SearchOptions { RoutingEf = 1, CentroidProbes = 1, Alpha = null, Lambda = 0.25f };
        var broad = new SearchOptions { RoutingEf = 128, CentroidProbes = 3, Alpha = null, Lambda = 2 };
        var expectedNarrow = index.Search(oracle.Cases[0].Query, 4, narrow);
        var expectedBroad = index.Search(oracle.Cases[0].Query, 4, broad);
        Parallel.For(0, 100, i => Assert.Equal(i % 2 == 0 ? expectedNarrow : expectedBroad,
            index.Search(oracle.Cases[0].Query, 4, i % 2 == 0 ? narrow : broad)));
    }

    [Fact]
    public void ReusedSearchScratchDoesNotLeakAcrossQueryLengthsOrConcurrentCallers()
    {
        Oracle oracle = ReadOracle();
        float[] row = oracle.Cases[0].Query.AsSpan(0, oracle.Dimension).ToArray();
        float[][] queries = [row, row.Select(x => -x).Concat(row).ToArray(), row.Concat(row).Concat(row).ToArray()];
        var options = new SearchOptions { CentroidProbes = 3, CandidateCount = 4, Alpha = null, Lambda = 0.25f };
        SearchResult[][] expected = queries.Select(query =>
        {
            using var fresh = CreatePretrained(oracle, true);
            return fresh.Search(query, 4, options).ToArray();
        }).ToArray();
        using var shared = CreatePretrained(oracle, true);
        for (int i = 0; i < 12; i++)
        {
            Assert.Equal(expected[i % queries.Length], shared.Search(queries[i % queries.Length], 4, options));
        }
        Parallel.For(0, 100, i => Assert.Equal(expected[i % queries.Length],
            shared.Search(queries[i % queries.Length], 4, options)));
    }

    [Fact]
    public void EmptyDocumentPaddingPreservesSparseAndDenseCandidateSelection()
    {
        Oracle oracle = ReadOracle();
        int[] lengths = new int[65537];
        oracle.Lengths.CopyTo(lengths, 0);
        using var dense = CreatePretrained(oracle, false);
        using var sparse = TachiomIndex.FromPretrained(oracle.Dimension, oracle.Vectors, lengths,
            oracle.Coarse, oracle.Assignments, oracle.Pq);
        foreach (var test in oracle.Cases.Where(c => !c.Normalize))
        {
            foreach (int budget in new[] { 1, 2, 4 })
            {
                var options = new SearchOptions
                {
                    CentroidProbes = test.Probes,
                    CandidateCount = budget,
                    Alpha = test.Alpha,
                    Beta = test.Beta,
                    Lambda = test.Lambda,
                    RoutingEf = test.Ef
                };
                Assert.Equal(dense.Search(test.Query, 3, options), sparse.Search(test.Query, 3, options));
            }
        }
    }

    [Fact]
    public void TacUsesSparseVocabularyGroupsAndFallsBackBelowFloors()
    {
        float[] data = [1, 0, 3, 0, -1, 0, -3, 0];
        long[] ids = [9_000_000_000, 9_000_000_000, 7, 7];
        var clustered = TokenAwareClustering.Train(data, 2, ids, 4);
        Assert.False(clustered.UsedGlobalFallback);
        Assert.Equal(new float[] { -2, 0, 2, 0 }, clustered.Centroids);
        Assert.Equal(new[] { 1, 1, 0, 0 }, clustered.Assignments);
        var fallback = TokenAwareClustering.Train(data, 2, ids, 1);
        Assert.True(fallback.UsedGlobalFallback);
        Assert.Equal(new float[] { 0, 0 }, fallback.Centroids);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void TrainedCompressedIndexRanksVariableLengthDocumentsAndRoundTrips(bool normalize, bool center)
    {
        var (vectors, ids, lengths) = Corpus();
        var index = TachiomIndex.Build(8, vectors, ids, lengths,
            new BuildOptions { CentroidCount = 8, Epochs = 5, CenterDataset = center, NormalizeResiduals = normalize });
        using MemoryStream stream = new();
        index.Save(stream);
        Assert.True(stream.CanWrite);
        stream.Position = 0;
        var loaded = TachiomIndex.Load(stream);
        int[] starts = lengths.Select((_, i) => lengths.Take(i).Sum()).ToArray();
        foreach (int doc in new[] { 4, 17, 29, 44, 59 })
        {
            float[] query = vectors.AsSpan(starts[doc] * 8, Math.Min(3, lengths[doc]) * 8).ToArray();
            var options = new SearchOptions { CentroidProbes = 8, CandidateCount = 64, Alpha = null };
            var hits = index.Search(query, 5, options);
            Assert.Equal(doc, hits[0].DocumentId);
            Assert.Equal(hits, loaded.Search(query, 5, options));
            Assert.True(hits.Zip(hits.Skip(1)).All(pair => pair.First.Score >= pair.Second.Score));
        }
        Assert.True(stream.CanRead);
    }

    [Fact]
    public void RoutingBudgetsChangeCandidatesAndScoringIsActuallyLossy()
    {
        Oracle oracle = ReadOracle();
        var index = CreatePretrained(oracle, false);
        float[] query = oracle.Cases[0].Query;
        var full = index.Search(query, 4, new SearchOptions { CentroidProbes = 3, Alpha = null });
        var limited = index.Search(query, 4, new SearchOptions { CentroidProbes = 1, CandidateCount = 1, Alpha = null });
        Assert.Equal(4, full.Count);
        Assert.Single(limited);
        float exact = float.NegativeInfinity;
        for (int t = 0; t < 2; t++)
        {
            float dot = 0;
            for (int d = 0; d < 8; d++)
            {
                dot += query[d] * (float)(Half)oracle.Vectors[t * 8 + d];
            }

            exact = MathF.Max(exact, dot);
        }
        Assert.True(MathF.Abs(full.Single(h => h.DocumentId == 0).Score - exact) > 0.001f);
    }

    [Fact]
    public void EmptyInputsValidationAndCallerMutationHaveDefinedBehavior()
    {
        Oracle oracle = ReadOracle();
        var index = CreatePretrained(oracle, false);
        var expected = index.Search(oracle.Cases[0].Query, 4);
        Array.Fill(oracle.Vectors, 0);
        Array.Fill(oracle.Pq, 0);
        Array.Fill(oracle.Coarse, 0);
        Array.Fill(oracle.Assignments, 0);
        Assert.Equal(expected, index.Search(oracle.Cases[0].Query, 4));
        Assert.DoesNotContain(expected, h => h.DocumentId == 1);
        Assert.Empty(index.Search([], 3));
        Assert.Empty(index.Search(oracle.Cases[0].Query, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search([], -1));
        Assert.Throws<ArgumentException>(() => index.Search([1], 1));
        Assert.Throws<ArgumentException>(() => index.Search([float.NaN, 0, 0, 0, 0, 0, 0, 0], 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search(oracle.Cases[0].Query, 1, new SearchOptions { Alpha = float.NaN }));
        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search(oracle.Cases[0].Query, 1, new SearchOptions { CentroidProbes = 0 }));
        Assert.Throws<ArgumentException>(() => TachiomIndex.Build(8, [], [], []));
        Assert.Throws<ArgumentException>(() => TachiomIndex.Build(8, new float[8 * 256], new long[256], [255]));
        Assert.Throws<ArgumentException>(() => TachiomIndex.Build(6, [], [], []));
        Assert.Throws<ArgumentOutOfRangeException>(() => TokenAwareClustering.Train([1], 1, [-1], 1));
        Oracle fresh = ReadOracle();
        var empty = TachiomIndex.FromPretrained(8, [], [0], fresh.Coarse, [], fresh.Pq);
        Assert.Empty(empty.Search(fresh.Cases[0].Query, 10));
        Assert.Throws<ArgumentOutOfRangeException>(() => TachiomIndex.FromPretrained(8, fresh.Vectors, fresh.Lengths, fresh.Coarse, [-1, 0, 0, 0, 0, 0, 0], fresh.Pq));
    }

    [Fact]
    public void PersistenceRejectsDamageTruncationAndUntrustedLength()
    {
        var index = CreatePretrained(ReadOracle(), true);
        using MemoryStream stream = new();
        index.Save(stream);
        byte[] bytes = stream.ToArray();
        bytes[^1] ^= 0x80;
        Assert.Throws<InvalidDataException>(() => TachiomIndex.Load(new MemoryStream(bytes)));
        Assert.Throws<InvalidDataException>(() => TachiomIndex.Load(new MemoryStream(bytes[..20])));
        Assert.Throws<InvalidDataException>(() => TachiomIndex.Load(new MemoryStream(bytes), 10));
        bytes[0] = 0;
        Assert.Throws<InvalidDataException>(() => TachiomIndex.Load(new MemoryStream(bytes)));
    }

    [Fact]
    public void ImmutableSearchCanRunConcurrently()
    {
        Oracle oracle = ReadOracle();
        var index = CreatePretrained(oracle, true);
        var expected = index.Search(oracle.Cases[0].Query, 4);
        Parallel.For(0, 100, _ => Assert.Equal(expected, index.Search(oracle.Cases[0].Query, 4)));
    }

    [Fact]
    public void TiedFullScoresUseDocumentOrderWithoutBetaAndDisposeRejectsUse()
    {
        float[] coarse = [1, 0, 0, 0, -1, 0, 0, 0];
        float[] pq = new float[256 * 4];
        pq[1] = 2;
        using var index = TachiomIndex.FromPretrained(4, [1, 0, 0, 0, 1, 0, 0, 0], [1, 1], coarse, [1, 0], pq);
        // Distinct coarse scores visit document 1 first; both reconstructed vectors score 1.
        var result = index.Search([1, 0, 0, 0], 1, new SearchOptions { CentroidProbes = 2, Alpha = null });
        Assert.Equal(0, result[0].DocumentId);
        index.Dispose();
        Assert.Throws<ObjectDisposedException>(() => index.Search([], 0));
        Assert.Throws<ObjectDisposedException>(() => index.Save(new MemoryStream()));
    }

    private static TachiomIndex CreatePretrained(Oracle oracle, bool normalize) =>
        TachiomIndex.FromPretrained(oracle.Dimension, oracle.Vectors, oracle.Lengths, oracle.Coarse, oracle.Assignments, oracle.Pq,
            new BuildOptions { NormalizeResiduals = normalize });

    private static (float[] Vectors, long[] Ids, int[] Lengths) Corpus()
    {
        Random random = new(1234);
        List<float> data = [];
        List<long> ids = [];
        List<int> lengths = [];
        for (int doc = 0; doc < 64; doc++)
        {
            int count = 1 + doc % 15;
            lengths.Add(count);
            for (int t = 0; t < count; t++)
            {
                float[] row = Enumerable.Range(0, 8).Select(_ => random.NextSingle() * 2 - 1).ToArray();
                float norm = MathF.Sqrt(row.Sum(x => x * x));
                data.AddRange(row.Select(x => x / norm));
                ids.Add((doc + t) % 8);
            }
        }
        return (data.ToArray(), ids.ToArray(), lengths.ToArray());
    }

    public sealed class Oracle
    {
        public int Dimension
        {
            get; set;
        }
        public float[] Vectors { get; set; } = [];
        public float[] Coarse { get; set; } = [];
        public float[] Pq { get; set; } = [];
        public int[] Lengths { get; set; } = [];
        public int[] Assignments { get; set; } = [];
        public OracleCase[] Cases { get; set; } = [];
        public int[][] Allocation { get; set; } = [];
        public OracleCase[] Trained { get; set; } = [];
        public RecipeCase[] EMeans_Recipes { get; set; } = [];
        public ClusteringCase[] EMeans_Clustering { get; set; } = [];
        public SampledCase[] Sampled { get; set; } = [];
        public float[] Sampled_Vectors { get; set; } = [];
    }

    public sealed class OracleCase
    {
        public bool Normalize
        {
            get; set;
        }
        public bool Center
        {
            get; set;
        }
        public float[] Query { get; set; } = [];
        public int Probes
        {
            get; set;
        }
        public int Candidates
        {
            get; set;
        }
        public int Ef { get; set; } = 64;
        public float? Lambda
        {
            get; set;
        }
        public float? Alpha
        {
            get; set;
        }
        public int? Beta
        {
            get; set;
        }
        public int[] Ids { get; set; } = [];
        public float[] Scores { get; set; } = [];
    }

    public sealed class RecipeCase
    {
        public int N
        {
            get; set;
        }
        public int K
        {
            get; set;
        }
        public int Dimension
        {
            get; set;
        }
        public double Epochs
        {
            get; set;
        }
        public int Batch_Size
        {
            get; set;
        }
        public double Alpha
        {
            get; set;
        }
        public int[] Rows { get; set; } = [];
        public int Steps
        {
            get; set;
        }
        public float Tau
        {
            get; set;
        }
    }

    public sealed class ClusteringCase
    {
        public double Epochs
        {
            get; set;
        }
        public int? Cap
        {
            get; set;
        }
        public float[] Centroids { get; set; } = [];
        public int[] Assignments { get; set; } = [];
    }

    public sealed class SampledCase
    {
        public bool Ann
        {
            get; set;
        }
        public bool EMeans
        {
            get; set;
        }
        public bool Global
        {
            get; set;
        }
        public OracleCase[] Queries { get; set; } = [];
    }
}
