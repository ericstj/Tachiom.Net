using System.Numerics;
using System.Text.Json;
using TachiomNet;
using Xunit;

namespace Tachiom.Net.Tests;

public sealed class AssignmentTests
{
    [Theory]
    [InlineData(4)]
    [InlineData(8)]
    [InlineData(16)]
    [InlineData(17)]
    public void DistanceKernelsRetainNearestAssignmentsAndFirstTie(int dimension)
    {
        float[] query = Enumerable.Range(0, dimension).Select(i => (i % 5 - 2) / 8f).ToArray();
        float[] centroids = Enumerable.Range(0, 257 * dimension).Select(i => ((i * 13 + i / dimension * 7) % 97 - 48) / 32f).ToArray();
        static float Distance(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
        {
            Vector<float> sum = Vector<float>.Zero;
            int i = 0;
            for (; i <= left.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                Vector<float> delta = new Vector<float>(left.Slice(i)) - new Vector<float>(right.Slice(i));
                sum += delta * delta;
            }
            float result = Vector.Sum(sum);
            for (; i < left.Length; i++)
            {
                float delta = left[i] - right[i];
                result += delta * delta;
            }
            return result;
        }
        int expected = Enumerable.Range(0, 257).MinBy(c => Distance(query, centroids.AsSpan(c * dimension, dimension)));
        Assert.Equal(expected, Numerics.Nearest(query, centroids, dimension));
        query.CopyTo(centroids, dimension);
        query.CopyTo(centroids, 2 * dimension);
        Assert.Equal(1, Numerics.Nearest(query, centroids, dimension));
        for (int c = 0; c < 257; c++)
        {
            var row = centroids.AsSpan(c * dimension, dimension);
            Assert.Equal(Distance(query, row), Numerics.SquaredDistance(query, row));
        }
    }

    [Theory]
    [InlineData(KMeansSolver.Lloyd)]
    [InlineData(KMeansSolver.EMeans)]
    public void IndexedTrainingPreservesSeparatedGroups(KMeansSolver solver)
    {
        float[] rows = Enumerable.Range(0, 64).SelectMany(i => new[]
        {
            (i % 2 == 0 ? -4f : 4f) + i % 8 / 128f, i % 8 / 128f, 0.5f, -0.5f
        }).ToArray();
        float[] exact = Numerics.Train(rows, 4, 2, 2, 42, true, solver);
        float[] indexed = Numerics.Train(rows, 4, 2, 2, 42, true, solver, true);
        Assert.Equal(exact, indexed);
    }

    [Fact]
    public void IvfRefilesMovedCentroidsWithoutReusingOldPositions()
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "oracle.json")));
        JsonElement oracle = document.RootElement.GetProperty("ivf_refile");
        float[] Floats(string name) => oracle.GetProperty(name).Deserialize<float[]>()!;
        using var assignment = CentroidAssignment.Ivf(4, 42, true);
        float[] queries = Floats("queries");
        foreach (var (values, ids) in new[] { ("original", "ids_initial"), ("moved", "ids_moved") })
        {
            assignment.Refresh(Floats(values));
            int[] expected = oracle.GetProperty(ids).Deserialize<int[]>()!;
            for (int q = 0; q < expected.Length; q++)
            {
                Assert.Equal(expected[q], assignment.Nearest(queries.AsSpan(q * 4, 4)));
            }
        }
    }

    [Fact]
    public void AssignmentOptionsAreValidated()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => TachiomIndex.Build(4, [], [], [], new BuildOptions { GlobalAssignment = (AnnAssignment)999 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => TachiomIndex.Build(4, [], [], [], new BuildOptions { MaxDegreeOfParallelism = 0 }));
    }
}
