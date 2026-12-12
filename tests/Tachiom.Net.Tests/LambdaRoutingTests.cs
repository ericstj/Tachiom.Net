using System.Text.Json;
using HnswNet;
using TachiomNet;
using Xunit;

namespace Tachiom.Net.Tests;

public sealed class LambdaRoutingTests
{
    [Fact]
    public void PinnedNativeBeamSearchMatchesOnIdenticalGroundGraphs()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")));
        RoutingCase[] cases = document.RootElement.GetProperty("routing").Deserialize<RoutingCase[]>(
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        foreach (var test in cases)
        {
            using HnswIndex index = LoadGroundGraph(test);
            var condition = new TrackingCondition(test.K, test.Ef, test.Lambda);
            var hits = index.SearchStopConditionClosest([1, 0, 0, 0, 0, 0, 0, 0], condition);
            Assert.True(test.Ids.SequenceEqual(hits.Select(h => LocalId(h.Id))),
                $"{test.Name}, k={test.K}, ef={test.Ef}, lambda={test.Lambda}: result ids differ");
            Assert.True(test.Expanded.SequenceEqual(condition.Expanded.Select(LocalId)),
                $"{test.Name}, k={test.K}, ef={test.Ef}, lambda={test.Lambda}: expansion trace differs");
            Assert.All(hits, hit => Assert.Equal(test.Distances[LocalId(hit.Id)], hit.Distance));
        }
    }

    [Fact]
    public void PositiveLambdaSearchAndLowEfSurvivePersistence()
    {
        var oracle = JsonSerializer.Deserialize<RetrievalTests.Oracle>(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
        using var index = TachiomIndex.FromPretrained(oracle.Dimension, oracle.Vectors, oracle.Lengths,
            oracle.Coarse, oracle.Assignments, oracle.Pq);
        using MemoryStream stream = new();
        index.Save(stream);
        stream.Position = 0;
        using var loaded = TachiomIndex.Load(stream);
        foreach (float lambda in new[] { 0f, 0.5f, 1f, 2f, float.MaxValue })
        {
            var options = new SearchOptions { RoutingEf = 1, CentroidProbes = 3, Lambda = lambda, Alpha = null };
            var expected = index.Search(oracle.Cases[0].Query, 4, options);
            Assert.NotEmpty(expected);
            Assert.Equal(expected, loaded.Search(oracle.Cases[0].Query, 4, options));
        }
    }

    private static long ExternalId(int local) => 100 + local * 13;
    private static int LocalId(long external) => checked((int)((external - 100) / 13));

    // Import explicit directed ground graphs through Hnsw.Net's versioned managed format;
    // the Rust oracle runs GraphTrait::beam_search on these exact links and vector values.
    private static HnswIndex LoadGroundGraph(RoutingCase test)
    {
        using MemoryStream stream = new();
        using (BinaryWriter writer = new(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(0x31575348u);
            writer.Write(4);
            writer.Write(8);
            writer.Write((int)DistanceMetric.DotProduct);
            writer.Write(4);
            writer.Write(32);
            writer.Write(64);
            writer.Write(0);
            writer.Write(0);
            writer.Write(test.Distances.Length);
            writer.Write(false);
            foreach (float distance in test.Distances)
            {
                writer.Write(-distance);
                for (int d = 1; d < 8; d++)
                {
                    writer.Write(0f);
                }
            }

            for (int n = 0; n < test.Links.Length; n++)
            {
                writer.Write(ExternalId(n));
                writer.Write(0);
                writer.Write(false);
                writer.Write(1);
                writer.Write(test.Links[n].Length);
                foreach (int neighbor in test.Links[n])
                {
                    writer.Write(neighbor);
                }
            }
        }

        stream.Position = 0;
        return HnswIndex.Load(stream);
    }

    private sealed class TrackingCondition(int k, int ef, float lambda) : BaseSearchStopCondition
    {
        private readonly LambdaSearchStopCondition _inner = new(k, ef, lambda);
        private long _current;
        public List<long> Expanded { get; } = [];
        public override void AddPointToResult(long id, ReadOnlySpan<float> vector, float distance) => _inner.AddPointToResult(id, vector, distance);
        public override void RemovePointFromResult(long id, ReadOnlySpan<float> vector, float distance) => _inner.RemovePointFromResult(id, vector, distance);
        public override bool ShouldConsiderCandidate(float candidateDistance, float lowerBound) => _inner.ShouldConsiderCandidate(candidateDistance, lowerBound);
        public override bool ShouldRemoveExtra() => _inner.ShouldRemoveExtra();
        public override void FilterResults(List<(long Id, float Distance)> results) => _inner.FilterResults(results);
        public override bool ShouldExpandCandidate(long id, float distance)
        {
            _current = id;
            return _inner.ShouldExpandCandidate(id, distance);
        }
        public override bool ShouldStopSearch(float candidateDistance, float lowerBound)
        {
            bool stop = _inner.ShouldStopSearch(candidateDistance, lowerBound);
            if (!stop)
            {
                Expanded.Add(_current);
            }
            return stop;
        }
    }

    public sealed class RoutingCase
    {
        public string Name { get; set; } = "";
        public float[] Distances { get; set; } = [];
        public int[][] Links { get; set; } = [];
        public int K
        {
            get; set;
        }
        public int Ef
        {
            get; set;
        }
        public float Lambda
        {
            get; set;
        }
        public int[] Ids { get; set; } = [];
        public int[] Expanded { get; set; } = [];
    }
}
