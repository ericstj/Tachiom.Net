using System.Numerics.Tensors;
using HnswNet;

namespace TachiomNet;

// Global Lloyd rebuilds HNSW every epoch; e-means keeps an IVF coarse quantizer
// and re-files the moved centroids after every mini-batch (kANNolo ivf.rs).
internal sealed class CentroidAssignment : IDisposable
{
    private readonly int _dimension;
    private readonly int _seed;
    private readonly bool _half;
    private HnswIndex? _graph;
    private float[]? _coarse;
    private float[] _centroids = [];
    private float[] _norms = [];
    private int[][] _lists = [];

    private CentroidAssignment(int dimension, int seed = 42, bool half = true)
    {
        _dimension = dimension;
        _seed = seed;
        _half = half;
    }

    internal static CentroidAssignment Hnsw(float[] centroids, int dimension)
    {
        var result = new CentroidAssignment(dimension);
        try
        {
            result._graph = new HnswIndex(dimension, DistanceMetric.EuclideanL2, 32, 200, 42) { Ef = 16 };
            for (int c = 0; c < centroids.Length / dimension; c++)
            {
                result._graph.Add(c, centroids.AsSpan(c * dimension, dimension));
            }
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    internal static CentroidAssignment Ivf(int dimension, int seed, bool half) => new(dimension, seed, half);

    internal void Refresh(float[] centroids)
    {
        int count = centroids.Length / _dimension;
        if (_coarse is null)
        {
            int lists = Math.Min(count, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Ceiling(4 * Math.Sqrt(count))));
            int sampleCount = (int)Math.Min(count, 20L * lists);
            int[] rows = TrainingSampling.UniformRows(count, sampleCount, _seed, true);
            float[] sample = new float[checked(sampleCount * _dimension)];
            for (int i = 0; i < rows.Length; i++)
            {
                centroids.AsSpan(rows[i] * _dimension, _dimension).CopyTo(sample.AsSpan(i * _dimension));
            }
            _coarse = Numerics.Train(sample, _dimension, lists, 10, _seed, _half);
        }

        _centroids = centroids;
        _norms = new float[count];
        List<int>[] members = Enumerable.Range(0, _coarse.Length / _dimension).Select(_ => new List<int>()).ToArray();
        for (int c = 0; c < count; c++)
        {
            ReadOnlySpan<float> row = centroids.AsSpan(c * _dimension, _dimension);
            members[Numerics.Nearest(row, _coarse, _dimension)].Add(c);
            _norms[c] = TensorPrimitives.Dot(row, row);
        }
        _lists = members.Select(list => list.ToArray()).ToArray();
    }

    internal int Nearest(ReadOnlySpan<float> query)
    {
        if (_graph is not null)
        {
            return checked((int)_graph.Search(query, 1)[0].Id);
        }

        var probes = new (float Distance, int Id)[_lists.Length];
        for (int c = 0; c < probes.Length; c++)
        {
            probes[c] = (Numerics.SquaredDistance(query, _coarse!.AsSpan(c * _dimension, _dimension)), c);
        }
        Array.Sort(probes);
        float bestDistance = float.PositiveInfinity;
        int best = -1;
        for (int p = 0; p < Math.Min(16, probes.Length); p++)
        {
            foreach (int c in _lists[probes[p].Id])
            {
                float distance = _norms[c] - 2 * TensorPrimitives.Dot(query, _centroids.AsSpan(c * _dimension, _dimension));
                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    best = c;
                }
            }
        }
        if (best < 0)
        {
            throw new InvalidOperationException("The nearest 16 IVF lists contain no centroids.");
        }
        return best;
    }

    public void Dispose() => _graph?.Dispose();
}
