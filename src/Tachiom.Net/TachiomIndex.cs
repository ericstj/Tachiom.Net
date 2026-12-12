using System.Collections.Concurrent;
using System.Numerics.Tensors;
using HnswNet;

namespace TachiomNet;

/// <summary>Immutable CPU TAC/IVF index with two-level residual PQ and approximate MaxSim reranking.</summary>
public sealed partial class TachiomIndex : IDisposable
{
    private readonly float[] _coarse;
    private readonly float[] _pq;
    private readonly int[] _assignments;
    private readonly int[] _starts;
    private readonly byte[] _codes;
    private readonly Half[]? _norms;
    private readonly float[]? _mean;
    private readonly int[][] _inverted;
    private readonly HnswIndex _routing;
    private readonly BuildOptions _options;
    private readonly ConcurrentBag<SearchScratch> _searchScratch = [];
    private int _disposed;

    public int Dimension
    {
        get;
    }
    public int DocumentCount => _starts.Length - 1;
    public int TokenCount => _assignments.Length;
    public int CentroidCount => _coarse.Length / Dimension;
    public int Subspaces => _options.Subspaces;

    /// <summary>Releases routing resources. Disposal must not overlap an active search or save.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _routing.Dispose();
            _searchScratch.Clear();
        }
    }

    private TachiomIndex(int dimension, float[] coarse, float[] pq, int[] assignments, int[] starts,
        byte[] codes, Half[]? norms, float[]? mean, BuildOptions options)
    {
        Dimension = dimension;
        _coarse = coarse;
        _pq = pq;
        _assignments = assignments;
        _starts = starts;
        _codes = codes;
        _norms = norms;
        _mean = mean;
        _options = options;
        HashSet<int>[] lists = Enumerable.Range(0, CentroidCount).Select(_ => new HashSet<int>()).ToArray();
        for (int doc = 0; doc < DocumentCount; doc++)
        {
            for (int t = starts[doc]; t < starts[doc + 1]; t++)
            {
                lists[assignments[t]].Add(doc);
            }
        }

        _inverted = lists.Select(l => l.Order().ToArray()).ToArray();
        _routing = new HnswIndex(dimension, DistanceMetric.DotProduct, options.GraphNeighbors, options.GraphConstructionEf, options.Seed) { Ef = options.RoutingEf };
        for (int c = 0; c < CentroidCount; c++)
        {
            _routing.Add(c, coarse.AsSpan(c * dimension, dimension));
        }
    }

    /// <summary>Builds from document-concatenated token rows and nonnegative vocabulary ids (ignored in global mode). At least 256 sampled rows are required for upstream's 256-way PQ.</summary>
    public static TachiomIndex Build(int dimension, ReadOnlySpan<float> vectors, ReadOnlySpan<long> tokenIds,
        ReadOnlySpan<int> documentLengths, BuildOptions? options = null)
    {
        options ??= new();
        ValidateOptions(dimension, options);
        Numerics.ValidateVectors(vectors, dimension, true);
        int n = vectors.Length / dimension;
        int[] starts = DocumentStarts(documentLengths, n);
        if (n < 256)
        {
            throw new ArgumentException("Training requires at least 256 token vectors for the 256-entry PQ codebooks.", nameof(vectors));
        }

        if (options.Clustering == ClusteringStrategy.TokenAware && tokenIds.Length != n)
        {
            throw new ArgumentException("One nonnegative token id per vector is required.", nameof(tokenIds));
        }

        foreach (long id in options.Clustering == ClusteringStrategy.TokenAware ? tokenIds : [])
        {
            ArgumentOutOfRangeException.ThrowIfNegative(id);
        }

        float[] data = Numerics.HalfCopy(vectors);
        float[]? mean = null;
        if (options.CenterDataset)
        {
            mean = new float[dimension];
            for (int d = 0; d < dimension; d++)
            {
                double sum = 0;
                for (int i = 0; i < n; i++)
                {
                    sum += data[i * dimension + d];
                }

                mean[d] = (float)(sum / n);
            }
            for (int i = 0; i < data.Length; i++)
            {
                data[i] = (float)(Half)(data[i] - mean[i % dimension]);
            }

            Numerics.ValidateVectors(data, dimension, true);
        }
        var clusters = options.Clustering == ClusteringStrategy.TokenAware
            ? TokenAwareClustering.Train(data, dimension, tokenIds, options.CentroidCount, options.Epochs,
                options.MicroThreshold, options.SmallThreshold, options.CoarseSolver, options.MaximumTrainingVectorsPerToken)
            : TrainGlobal(data, dimension, options);
        float[] residuals = Residuals(data, dimension, clusters.Centroids, clusters.Assignments, options.NormalizeResiduals, out var norms);
        int[] sampleRows = TrainingSampling.ProductRows(residuals, dimension,
            options.Clustering == ClusteringStrategy.TokenAware ? tokenIds.ToArray() : [], Math.Min(n, options.ProductQuantizerSampleSize));
        if (sampleRows.Length < 256)
        {
            throw new ArgumentException("Upstream's residual-stratified PQ sampler selected fewer than 256 rows. Increase ProductQuantizerSampleSize (to the full corpus to disable sampling).", nameof(options));
        }
        int subDimension = dimension / options.Subspaces;
        float[] pq = new float[checked(256 * dimension)];
        Parallel.For(0, options.Subspaces, new ParallelOptions { MaxDegreeOfParallelism = options.MaxDegreeOfParallelism }, m =>
        {
            float[] sub = new float[checked(sampleRows.Length * subDimension)];
            for (int i = 0; i < sampleRows.Length; i++)
            {
                residuals.AsSpan(sampleRows[i] * dimension + m * subDimension, subDimension).CopyTo(sub.AsSpan(i * subDimension));
            }

            Numerics.Train(sub, subDimension, 256, Numerics.ResolveEpochs(options.ProductQuantizerSolver, options.ProductQuantizerEpochs), options.Seed, false, options.ProductQuantizerSolver).CopyTo(pq, m * 256 * subDimension);
        });
        return new(dimension, clusters.Centroids, pq, clusters.Assignments, starts,
            Encode(residuals, dimension, pq, options.Subspaces), norms, mean, options);
    }

    /// <summary>Builds from external coarse centroids, token assignments and PQ codebooks in [subspace,256,dimension/subspaces] order. No centering is applied.</summary>
    public static TachiomIndex FromPretrained(int dimension, ReadOnlySpan<float> vectors, ReadOnlySpan<int> documentLengths,
        ReadOnlySpan<float> coarseCentroids, ReadOnlySpan<int> assignments, ReadOnlySpan<float> productCentroids, BuildOptions? options = null)
    {
        options ??= new();
        ValidateOptions(dimension, options);
        Numerics.ValidateVectors(vectors, dimension, true);
        Numerics.ValidateVectors(coarseCentroids, dimension, true);
        Numerics.ValidateVectors(productCentroids, dimension / options.Subspaces);
        if (coarseCentroids.IsEmpty || productCentroids.Length != checked(256 * dimension))
        {
            throw new ArgumentException("Nonempty coarse centroids and 256 PQ centroids per subspace are required.");
        }

        int n = vectors.Length / dimension;
        int[] starts = DocumentStarts(documentLengths, n);
        if (assignments.Length != n)
        {
            throw new ArgumentException("One assignment per token is required.", nameof(assignments));
        }

        foreach (int c in assignments)
        {
            if ((uint)c >= (uint)(coarseCentroids.Length / dimension))
            {
                throw new ArgumentOutOfRangeException(nameof(assignments));
            }
        }

        float[] coarse = Numerics.HalfCopy(coarseCentroids), pq = productCentroids.ToArray();
        int[] ids = assignments.ToArray();
        float[] residuals = Residuals(Numerics.HalfCopy(vectors), dimension, coarse, ids, options.NormalizeResiduals, out var norms);
        return new(dimension, coarse, pq, ids, starts, Encode(residuals, dimension, pq, options.Subspaces), norms, null, options with
        {
            CenterDataset = false
        });
    }

    /// <summary>Searches variable-length queries. Empty queries and zero k return no hits; empty documents are never candidates.</summary>
    public IReadOnlyList<SearchResult> Search(ReadOnlySpan<float> query, int k, SearchOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        options ??= new();
        Numerics.ValidateVectors(query, Dimension);
        ArgumentOutOfRangeException.ThrowIfNegative(k);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.CentroidProbes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.CandidateCount);
        if (options.RoutingEf is <= 0 || options.Lambda is float lambda && (!float.IsFinite(lambda) || lambda < 0))
        {
            throw new ArgumentOutOfRangeException(nameof(options));
        }
        if (options.Alpha is float alpha && (!float.IsFinite(alpha) || alpha < 0))
        {
            throw new ArgumentOutOfRangeException(nameof(options));
        }

        if (options.Beta is <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options));
        }

        if (k == 0 || query.IsEmpty)
        {
            return [];
        }

        if (!_searchScratch.TryTake(out SearchScratch? scratch))
        {
            scratch = new();
        }
        try
        {
            return SearchCore(query, k, options, scratch);
        }
        finally
        {
            scratch.Scores.Clear();
            scratch.Best.Clear();
            scratch.Candidates.Clear();
            scratch.Documents.Clear();
            scratch.CurrentDocuments.Clear();
            _searchScratch.Add(scratch);
        }
    }

    private IReadOnlyList<SearchResult> SearchCore(ReadOnlySpan<float> query, int k, SearchOptions options, SearchScratch scratch)
    {
        if (DocumentCount <= 65536)
        {
            AccumulateDense(query, options, scratch);
        }
        else
        {
            AccumulateSparse(query, options, scratch);
        }
        List<KeyValuePair<int, float>> candidates = scratch.Candidates;
        return RankCandidates(query, k, options, scratch, candidates);
    }

    private void AccumulateDense(ReadOnlySpan<float> query, SearchOptions options, SearchScratch scratch)
    {
        if (scratch.LastToken.Length < DocumentCount)
        {
            scratch.LastToken = new int[DocumentCount];
            scratch.DocumentScores = new float[DocumentCount];
            scratch.BestScores = new float[DocumentCount];
        }
        Array.Clear(scratch.LastToken);
        Array.Clear(scratch.DocumentScores);
        for (int q = 0, stamp = 1; q < query.Length; q += Dimension, stamp++)
        {
            scratch.CurrentDocuments.Clear();
            foreach (var (id, distance) in Route(query.Slice(q, Dimension), Math.Min(options.CentroidProbes, CentroidCount), options.RoutingEf ?? _options.RoutingEf, options.Lambda ?? 0, scratch.Condition))
            {
                foreach (int doc in _inverted[(int)id])
                {
                    int previous = scratch.LastToken[doc];
                    if (previous != stamp)
                    {
                        if (previous == 0)
                        {
                            scratch.Documents.Add(doc);
                        }
                        scratch.LastToken[doc] = stamp;
                        scratch.BestScores[doc] = -distance;
                        scratch.CurrentDocuments.Add(doc);
                    }
                    else if (-distance > scratch.BestScores[doc])
                    {
                        scratch.BestScores[doc] = -distance;
                    }
                }
            }
            foreach (int doc in scratch.CurrentDocuments)
            {
                scratch.DocumentScores[doc] += scratch.BestScores[doc];
            }
        }
        foreach (int doc in scratch.Documents)
        {
            scratch.Candidates.Add(new(doc, scratch.DocumentScores[doc]));
        }
    }

    private void AccumulateSparse(ReadOnlySpan<float> query, SearchOptions options, SearchScratch scratch)
    {
        Dictionary<int, float> coarseScores = scratch.Scores;
        for (int q = 0; q < query.Length; q += Dimension)
        {
            Dictionary<int, float> best = scratch.Best;
            best.Clear();
            foreach (var (id, distance) in Route(query.Slice(q, Dimension), Math.Min(options.CentroidProbes, CentroidCount), options.RoutingEf ?? _options.RoutingEf, options.Lambda ?? 0, scratch.Condition))
            {
                foreach (int doc in _inverted[(int)id])
                {
                    if (!best.TryGetValue(doc, out float score) || -distance > score)
                    {
                        best[doc] = -distance;
                    }
                }
            }

            foreach (var (doc, score) in best)
            {
                coarseScores[doc] = coarseScores.GetValueOrDefault(doc) + score;
            }
        }
        scratch.Candidates.AddRange(coarseScores);
    }

    private IReadOnlyList<SearchResult> RankCandidates(ReadOnlySpan<float> query, int k, SearchOptions options, SearchScratch scratch, List<KeyValuePair<int, float>> candidates)
    {
        if (candidates.Count > options.CandidateCount)
        {
            SelectCandidates(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(candidates), options.CandidateCount);
            candidates.RemoveRange(options.CandidateCount, candidates.Count - options.CandidateCount);
        }
        candidates.Sort(CompareCandidates);
        if (options.Alpha is float a && candidates.Count > 0)
        {
            float kth = candidates[Math.Min(k, candidates.Count) - 1].Value;
            float threshold = kth - MathF.Abs(kth) * a;
            int kept = 0;
            foreach (var candidate in System.Runtime.InteropServices.CollectionsMarshal.AsSpan(candidates))
            {
                if (candidate.Value >= threshold)
                {
                    candidates[kept++] = candidate;
                }
            }
            candidates.RemoveRange(kept, candidates.Count - kept);
        }
        int tableSize = checked(query.Length / Dimension * Subspaces * 256);
        if (scratch.Table.Length < tableSize)
        {
            scratch.Table = new float[tableSize];
        }
        QueryTable(query, scratch.Table);
        long coarseSize = (long)(query.Length / Dimension) * CentroidCount;
        Span<float> coarseTable = [];
        // Bound optional caching for very large vocabularies or queries.
        if (coarseSize <= 262144)
        {
            if (scratch.CoarseTable.Length < coarseSize)
            {
                scratch.CoarseTable = new float[(int)coarseSize];
            }
            coarseTable = scratch.CoarseTable.AsSpan(0, (int)coarseSize);
            coarseTable.Fill(float.NaN);
        }
        List<SearchResult> hits = new(Math.Min(k, candidates.Count));
        int stalls = 0;
        foreach (var (doc, _) in candidates)
        {
            var hit = new SearchResult(doc, Score(query, scratch.Table, coarseTable, doc));
            if (hits.Count < k || hit.Score > hits[^1].Score ||
                (options.Beta is null && hit.Score == hits[^1].Score && hit.DocumentId < hits[^1].DocumentId))
            {
                int lo = 0, hi = hits.Count;
                while (lo < hi)
                {
                    int mid = lo + (hi - lo) / 2;
                    var previous = hits[mid];
                    int order = previous.Score.CompareTo(hit.Score);
                    if (order > 0 || order == 0 && previous.DocumentId < hit.DocumentId)
                    {
                        lo = mid + 1;
                    }
                    else
                    {
                        hi = mid;
                    }
                }
                hits.Insert(lo, hit);
                if (hits.Count > k)
                {
                    hits.RemoveAt(k);
                }

                stalls = 0;
            }
            else if (options.Beta is int beta && ++stalls >= beta)
            {
                break;
            }
        }
        return hits;
    }

    private static int CompareCandidates(KeyValuePair<int, float> left, KeyValuePair<int, float> right)
    {
        int order = right.Value.CompareTo(left.Value);
        return order != 0 ? order : left.Key.CompareTo(right.Key);
    }

    private static void SelectCandidates(Span<KeyValuePair<int, float>> values, int count)
    {
        int lo = 0, hi = values.Length - 1;
        while (lo < hi)
        {
            var pivot = values[lo + (hi - lo) / 2];
            int i = lo, j = hi;
            while (i <= j)
            {
                while (CompareCandidates(values[i], pivot) < 0)
                {
                    i++;
                }
                while (CompareCandidates(values[j], pivot) > 0)
                {
                    j--;
                }
                if (i <= j)
                {
                    (values[i], values[j]) = (values[j], values[i]);
                    i++;
                    j--;
                }
            }
            if (count - 1 <= j)
            {
                hi = j;
            }
            else if (count - 1 >= i)
            {
                lo = i;
            }
            else
            {
                break;
            }
        }
    }

    private IReadOnlyList<(long Id, float Distance)> Route(ReadOnlySpan<float> query, int count, int ef, float lambda, LambdaSearchStopCondition condition)
    {
        condition.Configure(count, ef, lambda);
        return _routing.SearchStopConditionClosest(query, condition);
    }

    private void QueryTable(ReadOnlySpan<float> query, Span<float> table)
    {
        int sub = Dimension / Subspaces, qCount = query.Length / Dimension;
        for (int q = 0; q < qCount; q++)
        {
            for (int m = 0; m < Subspaces; m++)
            {
                for (int c = 0; c < 256; c++)
                {
                    table[(q * Subspaces + m) * 256 + c] = TensorPrimitives.Dot(query.Slice(q * Dimension + m * sub, sub), _pq.AsSpan((m * 256 + c) * sub, sub));
                }
            }
        }
    }

    private float Score(ReadOnlySpan<float> query, ReadOnlySpan<float> table, Span<float> coarseTable, int doc)
    {
        int dimension = Dimension, subspaces = Subspaces, centroids = CentroidCount;
        int start = _starts[doc], end = _starts[doc + 1];
        float score = 0;
        for (int q = 0; q < query.Length / dimension; q++)
        {
            ReadOnlySpan<float> row = query.Slice(q * dimension, dimension);
            ReadOnlySpan<float> lookup = table.Slice(q * subspaces * 256, subspaces * 256);
            float max = float.NegativeInfinity;
            for (int t = start; t < end; t++)
            {
                ReadOnlySpan<byte> codes = _codes.AsSpan(t * subspaces, subspaces);
                float residual = 0;
                for (int m = 0; m < subspaces; m++)
                {
                    residual += lookup[m * 256 + codes[m]];
                }

                int centroid = _assignments[t];
                float similarity;
                if (coarseTable.IsEmpty)
                {
                    similarity = TensorPrimitives.Dot(row, _coarse.AsSpan(centroid * dimension, dimension));
                }
                else
                {
                    ref float cached = ref coarseTable[q * centroids + centroid];
                    if (float.IsNaN(cached))
                    {
                        cached = TensorPrimitives.Dot(row, _coarse.AsSpan(centroid * dimension, dimension));
                    }
                    similarity = cached;
                }
                similarity += residual * (_norms is null ? 1 : (float)_norms[t]);
                max = MathF.Max(max, similarity);
            }
            score += max;
        }
        return score;
    }

    private sealed class SearchScratch
    {
        internal readonly LambdaSearchStopCondition Condition = new(1, 1, 0);
        internal readonly Dictionary<int, float> Scores = [];
        internal readonly Dictionary<int, float> Best = [];
        internal readonly List<KeyValuePair<int, float>> Candidates = [];
        internal readonly List<int> Documents = [];
        internal readonly List<int> CurrentDocuments = [];
        internal int[] LastToken = [];
        internal float[] DocumentScores = [];
        internal float[] BestScores = [];
        internal float[] Table = [];
        internal float[] CoarseTable = [];
    }

    private static float[] Residuals(float[] data, int dimension, float[] coarse, int[] ids, bool normalize, out Half[]? norms)
    {
        float[] residuals = new float[data.Length];
        norms = normalize ? new Half[ids.Length] : null;
        for (int t = 0; t < ids.Length; t++)
        {
            var row = residuals.AsSpan(t * dimension, dimension);
            TensorPrimitives.Subtract(data.AsSpan(t * dimension, dimension), coarse.AsSpan(ids[t] * dimension, dimension), row);
            if (normalize)
            {
                float norm = MathF.Max(TensorPrimitives.Norm(row), 1e-12f);
                norms![t] = (Half)norm;
                if (!Half.IsFinite(norms[t]))
                {
                    throw new ArgumentException("Residual norm exceeds binary16 range.");
                }

                TensorPrimitives.Multiply(row, 1f / norm, row);
            }
        }
        return residuals;
    }

    private static byte[] Encode(float[] residuals, int dimension, float[] pq, int subspaces)
    {
        int sub = dimension / subspaces;
        byte[] codes = new byte[checked(residuals.Length / dimension * subspaces)];
        for (int t = 0; t < residuals.Length / dimension; t++)
        {
            for (int m = 0; m < subspaces; m++)
            {
                codes[t * subspaces + m] = (byte)Numerics.Nearest(residuals.AsSpan(t * dimension + m * sub, sub), pq.AsSpan(m * 256 * sub, 256 * sub), sub);
            }
        }

        return codes;
    }

    private static int[] DocumentStarts(ReadOnlySpan<int> lengths, int tokens)
    {
        int[] starts = new int[checked(lengths.Length + 1)];
        for (int d = 0; d < lengths.Length; d++)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(lengths[d]);
            starts[d + 1] = checked(starts[d] + lengths[d]);
        }
        if (starts[^1] != tokens)
        {
            throw new ArgumentException("Document lengths must sum to the token count.", nameof(lengths));
        }

        return starts;
    }

    private static ClusteringResult TrainGlobal(float[] data, int dimension, BuildOptions options)
    {
        int n = data.Length / dimension;
        int count = Math.Min(options.CentroidCount, n);
        int sampleCount = (int)Math.Min(n, Math.Max(count, (long)options.GlobalTrainingPointsPerCentroid * count));
        float[] sample = data;
        if (sampleCount < n)
        {
            int[] rows = TrainingSampling.UniformRows(n, sampleCount, options.Seed, true);
            sample = new float[checked(sampleCount * dimension)];
            for (int i = 0; i < sampleCount; i++)
            {
                data.AsSpan(rows[i] * dimension, dimension).CopyTo(sample.AsSpan(i * dimension));
            }
        }
        bool ann = options.GlobalAssignment == AnnAssignment.On || options.GlobalAssignment == AnnAssignment.Auto && count >= 4096;
        float[] centroids = Numerics.Train(sample, dimension, count, Numerics.ResolveEpochs(options.CoarseSolver, options.Epochs), options.Seed, true, options.CoarseSolver, ann);
        int[] assignments = new int[n];
        using CentroidAssignment? assignment = ann ? CentroidAssignment.Hnsw(centroids, dimension) : null;
        for (int i = 0; i < n; i++)
        {
            assignments[i] = assignment?.Nearest(data.AsSpan(i * dimension, dimension)) ?? Numerics.Nearest(data.AsSpan(i * dimension, dimension), centroids, dimension);
        }
        return new(centroids, assignments, false);
    }

    private static void ValidateOptions(int dimension, BuildOptions options)
    {
        if (dimension <= 0 || options.Subspaces <= 0 || options.Subspaces % 4 != 0 || dimension % options.Subspaces != 0)
        {
            throw new ArgumentException("Dimension must be positive and divisible by Subspaces; Subspaces must be a positive multiple of four.", nameof(dimension));
        }

        _ = Numerics.ResolveEpochs(options.CoarseSolver, options.Epochs);
        _ = Numerics.ResolveEpochs(options.ProductQuantizerSolver, options.ProductQuantizerEpochs);
        if (!Enum.IsDefined(options.GlobalAssignment) || options.MaxDegreeOfParallelism is 0 or < -1 || !Enum.IsDefined(options.Clustering) || options.GlobalTrainingPointsPerCentroid < 0 || options.CentroidCount <= 0 || options.MaximumTrainingVectorsPerToken is <= 0 || options.ProductQuantizerSampleSize <= 0 || options.MicroThreshold < 2 || options.SmallThreshold < Math.Max(4, options.MicroThreshold) || options.GraphNeighbors < 2 || options.GraphConstructionEf < options.GraphNeighbors || options.RoutingEf <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options));
        }
    }
}
