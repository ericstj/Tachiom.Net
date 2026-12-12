namespace TachiomNet;

/// <summary>Source-derived TAC damped-spread budget allocation and per-token Lloyd clustering.</summary>
public static class TokenAwareClustering
{
    /// <summary>Allocates one/micro, two/small and at least four/active centroids. May underfill a tail-only budget, as upstream does.</summary>
    public static IReadOnlyDictionary<long, int> Allocate(ReadOnlySpan<float> vectors, int dimension,
        ReadOnlySpan<long> tokenIds, int budget, int microThreshold = 128, int smallThreshold = 256)
    {
        Validate(vectors, dimension, tokenIds, budget, microThreshold, smallThreshold);
        float[] data = Numerics.HalfCopy(vectors);
        return AllocateCore(data, dimension, Groups(tokenIds), Math.Min(budget, tokenIds.Length), microThreshold, smallThreshold);
    }

    /// <summary>Rounds input and coarse centroids to binary16, matching upstream storage. Insufficient TAC budgets fall back to global Lloyd.</summary>
    public static ClusteringResult Train(ReadOnlySpan<float> vectors, int dimension,
        ReadOnlySpan<long> tokenIds, int budget, double? epochs = null, int microThreshold = 128, int smallThreshold = 256,
        KMeansSolver solver = KMeansSolver.Lloyd, int? maximumTrainingVectors = null)
    {
        Validate(vectors, dimension, tokenIds, budget, microThreshold, smallThreshold);
        double resolvedEpochs = Numerics.ResolveEpochs(solver, epochs);
        if (maximumTrainingVectors is <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maximumTrainingVectors));
        }
        float[] data = Numerics.HalfCopy(vectors);
        var groups = Groups(tokenIds);
        budget = Math.Min(budget, tokenIds.Length);
        int floor = groups.Values.Sum(g => g.Count < microThreshold ? 1 : g.Count < smallThreshold ? 2 : 4);
        int[] assignments = new int[tokenIds.Length];
        if (budget < floor)
        {
            float[] global = TrainGroup(data, dimension, budget, resolvedEpochs, solver, maximumTrainingVectors);
            for (int i = 0; i < assignments.Length; i++)
            {
                assignments[i] = Numerics.Nearest(data.AsSpan(i * dimension, dimension), global, dimension);
            }

            return new(global, assignments, true);
        }
        var allocation = AllocateCore(data, dimension, groups, budget, microThreshold, smallThreshold);
        List<float> all = [];
        foreach (var (id, indices) in groups)
        {
            float[] group = new float[checked(indices.Count * dimension)];
            for (int i = 0; i < indices.Count; i++)
            {
                data.AsSpan(indices[i] * dimension, dimension).CopyTo(group.AsSpan(i * dimension));
            }

            float[] centroids = TrainGroup(group, dimension, allocation[id], resolvedEpochs, solver, maximumTrainingVectors);
            int offset = all.Count / dimension;
            for (int i = 0; i < indices.Count; i++)
            {
                assignments[indices[i]] = offset + Numerics.Nearest(group.AsSpan(i * dimension, dimension), centroids, dimension);
            }

            all.AddRange(centroids);
        }
        return new(all.ToArray(), assignments, false);
    }

    /// <summary>Upstream's per-token sampling rule: automatic beyond one million rows, or an explicit cap. Sampling never changes the final full-group assignment pass.</summary>
    public static int GetTrainingSampleSize(int vectorCount, int centroidCount, double epochs, int? maximumTrainingVectors = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vectorCount);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(centroidCount);
        _ = Numerics.ResolveEpochs(KMeansSolver.EMeans, epochs);
        if (maximumTrainingVectors is <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maximumTrainingVectors));
        }
        if (maximumTrainingVectors is int cap)
        {
            return Math.Min(vectorCount, cap);
        }
        if (vectorCount <= 1_000_000)
        {
            return vectorCount;
        }
        double candidate = Math.Max(1_000_000, Math.Max(78L * centroidCount, Math.Floor(vectorCount / Math.Max(1, 2 * epochs))));
        return (int)Math.Min(Math.Min(10_000_000, vectorCount), candidate);
    }

    private static float[] TrainGroup(float[] group, int dimension, int count, double epochs, KMeansSolver solver, int? cap)
    {
        int n = group.Length / dimension;
        int sampleCount = GetTrainingSampleSize(n, count, epochs, cap);
        if (sampleCount < count)
        {
            throw new ArgumentException("The token-group training sample must contain at least as many rows as centroids.", nameof(cap));
        }
        float[] sample = group;
        if (sampleCount < n)
        {
            sample = new float[checked(sampleCount * dimension)];
            int[] selected = TrainingSampling.UniformRows(n, sampleCount, 525, false);
            for (int i = 0; i < selected.Length; i++)
            {
                group.AsSpan(selected[i] * dimension, dimension).CopyTo(sample.AsSpan(i * dimension));
            }
        }
        return Numerics.Train(sample, dimension, count, epochs, 524, true, solver);
    }

    private static void Validate(ReadOnlySpan<float> data, int dimension, ReadOnlySpan<long> ids, int budget, int micro, int small)
    {
        Numerics.ValidateVectors(data, dimension, true);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(budget);
        if (micro < 2 || small < Math.Max(micro, 4))
        {
            throw new ArgumentOutOfRangeException(nameof(micro));
        }

        if (ids.IsEmpty || ids.Length != data.Length / dimension)
        {
            throw new ArgumentException("One token id per nonempty vector row is required.", nameof(ids));
        }

        foreach (long id in ids)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(id);
        }
    }

    private static SortedDictionary<long, List<int>> Groups(ReadOnlySpan<long> ids)
    {
        SortedDictionary<long, List<int>> groups = [];
        for (int i = 0; i < ids.Length; i++)
        {
            if (!groups.TryGetValue(ids[i], out var group))
            {
                groups.Add(ids[i], group = []);
            }

            group.Add(i);
        }
        return groups;
    }

    private static Dictionary<long, int> AllocateCore(float[] data, int dimension,
        SortedDictionary<long, List<int>> groups, int budget, int micro, int small)
    {
        Dictionary<long, int> result = [];
        List<(long Id, int Count, double Score)> active = [];
        foreach (var (id, indices) in groups)
        {
            if (indices.Count < small)
            {
                result[id] = indices.Count < micro ? 1 : 2;
                continue;
            }
            float[] mean = new float[dimension];
            foreach (int i in indices)
            {
                for (int d = 0; d < dimension; d++)
                {
                    mean[d] += data[i * dimension + d];
                }
            }

            for (int d = 0; d < dimension; d++)
            {
                mean[d] *= 1f / indices.Count;
            }

            double variance = 0;
            foreach (int i in indices)
            {
                for (int d = 0; d < dimension; d++)
                {
                    float difference = data[i * dimension + d] - mean[d];
                    variance += difference * difference;
                }
            }

            active.Add((id, indices.Count, Math.Sqrt(indices.Count) * variance / indices.Count));
        }
        int remaining = Math.Max(0, budget - result.Values.Sum());
        if (active.Count == 0 || remaining == 0)
        {
            return result;
        }

        double total = active.Sum(a => a.Score);
        var bounded = active.Select(a =>
        {
            double provisional = Math.Max(4, total > 0 ? a.Score / total * remaining : (double)remaining / active.Count);
            int cap = Math.Max(4, a.Count / 39);
            int rounded = Math.Max(4, (int)Math.Round(provisional, MidpointRounding.AwayFromZero));
            return new Allocation(a.Id, Math.Min(rounded, cap), provisional - Math.Floor(provisional), cap, rounded > cap);
        }).ToList();
        int differenceBudget = remaining - bounded.Sum(a => a.Count);
        if (differenceBudget > 0)
        {
            var eligible = bounded.Where(a => !a.Capped).OrderByDescending(a => a.Fraction).ToList();
            while (differenceBudget > 0)
            {
                bool progress = false;
                foreach (var a in eligible)
                {
                    if (differenceBudget > 0 && a.Count < a.Cap)
                    {
                        a.Count++;
                        differenceBudget--;
                        progress = true;
                    }
                }

                if (!progress)
                {
                    break;
                }
            }
            var ordered = bounded.OrderByDescending(a => a.Fraction).ToList();
            while (differenceBudget > 0)
            {
                foreach (var a in ordered)
                {
                    if (differenceBudget > 0)
                    {
                        a.Count++;
                        differenceBudget--;
                    }
                }
            }
        }
        else if (differenceBudget < 0)
        {
            var ordered = bounded.OrderByDescending(a => a.Count).ToList();
            while (differenceBudget < 0)
            {
                bool progress = false;
                foreach (var a in ordered)
                {
                    if (differenceBudget < 0 && a.Count > 4)
                    {
                        a.Count--;
                        differenceBudget++;
                        progress = true;
                    }
                }

                if (!progress)
                {
                    break;
                }
            }
        }
        foreach (var a in bounded)
        {
            result[a.Id] = a.Count;
        }

        return result;
    }

    private sealed class Allocation(long id, int count, double fraction, int cap, bool capped)
    {
        internal long Id = id;
        internal int Count = count;
        internal double Fraction = fraction;
        internal int Cap = cap;
        internal bool Capped = capped;
    }
}
