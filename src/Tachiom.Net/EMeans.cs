namespace TachiomNet;

/// <summary>The fitted batch size, cosine-schedule starting step, epoch row counts and revival threshold used by vectorium's default e-means.</summary>
public sealed record EMeansRecipe(int BatchSize, double InitialStep, IReadOnlyList<int> EpochRows, float UnusedThreshold)
{
    public int TotalSteps => EpochRows.Sum(rows => (rows - 1) / BatchSize + 1);

    /// <summary>Resolves the upstream automatic quality (dimension ≤16) or throughput scaling law.</summary>
    public static EMeansRecipe Resolve(int vectorCount, int centroidCount, int dimension, double epochs = 2)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vectorCount);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(centroidCount);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimension);
        _ = Numerics.ResolveEpochs(KMeansSolver.EMeans, epochs);
        double coefficient = dimension <= 16 ? 0.00439175 : 0.035134;
        double raw = coefficient * Math.Pow(centroidCount, 0.134749) * Math.Pow(vectorCount, 0.876473) * Math.Pow(epochs, 0.813344);
        int batch = RoundPowerOfTwo(raw);
        batch = Math.Clamp(Math.Min(batch, dimension <= 16 ? vectorCount / 2 : RoundPowerOfTwo(vectorCount / 2.0)), 1, vectorCount);
        double step = Math.Clamp(0.8244 * Math.Pow(centroidCount, -0.4617) * Math.Pow(batch, 0.9003) * Math.Pow(vectorCount, -0.4498) * Math.Pow(epochs, -0.1057), 1e-4, 1);
        int whole = (int)Math.Floor(epochs);
        int remainder = (int)Math.Round((epochs - whole) * vectorCount, MidpointRounding.ToEven);
        List<int> rows = [];
        if (whole == 0)
        {
            if (remainder == 0)
            {
                throw new ArgumentOutOfRangeException(nameof(epochs), "The fractional epoch rounds to an empty pass.");
            }
            rows.Add(remainder);
        }
        else
        {
            rows.AddRange(Enumerable.Repeat(vectorCount, whole - 1));
            if (remainder > 0)
            {
                rows.Add(remainder);
            }
            rows.Add(vectorCount);
        }
        return new(batch, step, rows.AsReadOnly(), dimension <= 2 ? 0 : 0.1f);
    }

    private static int RoundPowerOfTwo(double value)
    {
        if (value <= 1)
        {
            return 1;
        }
        double low = Math.Pow(2, Math.Floor(Math.Log2(value)));
        double result = value / low < low * 2 / value ? low : low * 2;
        return (int)Math.Min(result, int.MaxValue);
    }
}

internal static class EMeans
{
    // vectorium keeps full-precision EMA positions but rounds the assignment snapshot
    // when the coarse-centroid encoder stores binary16 values.
    internal static float[] Train(float[] data, int dimension, int count, double epochs, int seed, bool half, bool ann = false)
    {
        int n = data.Length / dimension;
        EMeansRecipe recipe = EMeansRecipe.Resolve(n, count, dimension, epochs);
        int[] order = Enumerable.Range(0, n).ToArray();
        int[] initial = new TrainingRandom(unchecked((ulong)(long)seed + 1)).Sample(n, count);
        float[] centroids = new float[checked(count * dimension)];
        for (int c = 0; c < count; c++)
        {
            data.AsSpan(initial[c] * dimension, dimension).CopyTo(centroids.AsSpan(c * dimension));
        }
        float[] usage = Enumerable.Repeat(1f / 65536, count).ToArray();
        int[] lastAssignments = Enumerable.Repeat(-1, n).ToArray();
        TrainingRandom split = new(unchecked((ulong)(long)seed));
        int step = 0;
        int totalSteps = recipe.TotalSteps;
        using CentroidAssignment? assignment = ann ? CentroidAssignment.Ivf(dimension, seed, half) : null;
        for (int epoch = 0; epoch < recipe.EpochRows.Count; epoch++)
        {
            for (int i = 0; i < n; i++)
            {
                order[i] = i;
            }
            uint epochSeed = unchecked((uint)seed * 1_000_003u + (uint)epoch);
            new TrainingRandom(epochSeed).Shuffle(order);
            int rows = recipe.EpochRows[epoch];
            for (int start = 0; start < rows; start += recipe.BatchSize)
            {
                int length = Math.Min(recipe.BatchSize, rows - start);
                float[] snapshot = half ? Numerics.HalfCopy(centroids) : centroids;
                assignment?.Refresh(snapshot);
                List<int>[] members = Enumerable.Range(0, count).Select(_ => new List<int>()).ToArray();
                for (int i = start; i < start + length; i++)
                {
                    int row = order[i];
                    int c = assignment?.Nearest(data.AsSpan(row * dimension, dimension)) ?? Numerics.Nearest(data.AsSpan(row * dimension, dimension), snapshot, dimension);
                    members[c].Add(row);
                    if (epoch == recipe.EpochRows.Count - 1)
                    {
                        lastAssignments[row] = c;
                    }
                }
                double fraction = (double)Math.Min(step, totalSteps) / Math.Max(1, totalSteps);
                double cosine = 0.5 * (1 + Math.Cos(Math.PI * fraction));
                double scheduled = recipe.InitialStep * (0.1 + (1 - 0.1) * cosine);
                bool replace = scheduled >= 1;
                float alpha = (float)scheduled;
                for (int c = 0; c < count; c++)
                {
                    if (members[c].Count == 0)
                    {
                        if (!replace)
                        {
                            usage[c] *= 1 - alpha;
                        }
                        continue;
                    }
                    members[c].Sort();
                    float[] mean = Mean(data, dimension, members[c]);
                    usage[c] = (replace ? 0 : usage[c] * (1 - alpha)) + alpha * members[c].Count;
                    float weight = alpha * members[c].Count / usage[c];
                    for (int d = 0; d < dimension; d++)
                    {
                        int index = c * dimension + d;
                        centroids[index] = weight >= 1 ? mean[d] : centroids[index] + weight * (mean[d] - centroids[index]);
                    }
                }
                if ((step + 1) % 5 == 0)
                {
                    Revive(centroids, dimension, usage, recipe.UnusedThreshold, split);
                }
                step++;
            }
        }
        List<int>[] finalMembers = Enumerable.Range(0, count).Select(_ => new List<int>()).ToArray();
        for (int i = 0; i < n; i++)
        {
            if (lastAssignments[i] >= 0)
            {
                finalMembers[lastAssignments[i]].Add(i);
            }
        }
        for (int c = 0; c < count; c++)
        {
            if (finalMembers[c].Count > 0)
            {
                Mean(data, dimension, finalMembers[c]).CopyTo(centroids, c * dimension);
            }
        }
        return half ? Numerics.HalfCopy(centroids) : centroids;
    }

    private static float[] Mean(float[] data, int dimension, List<int> members)
    {
        float[] mean = new float[dimension];
        foreach (int i in members)
        {
            for (int d = 0; d < dimension; d++)
            {
                mean[d] += data[i * dimension + d];
            }
        }
        for (int d = 0; d < dimension; d++)
        {
            mean[d] *= 1f / members.Count;
        }
        return mean;
    }

    private static void Revive(float[] centroids, int dimension, float[] usage, float tau, TrainingRandom random)
    {
        if (tau <= 0)
        {
            return;
        }
        float total = 0;
        foreach (float mass in usage)
        {
            total += mass;
        }
        float threshold = total * tau / usage.Length;
        int[] unused = Enumerable.Range(0, usage.Length).Where(c => usage[c] < threshold).ToArray();
        int donors = usage.Count(mass => mass >= threshold && mass > 0);
        int splits = Math.Min(unused.Length, donors);
        if (splits == 0)
        {
            return;
        }
        var keyed = Enumerable.Range(0, usage.Length).Select(c =>
        {
            double uniform = Math.Max(random.NextDouble(), 2.2250738585072014E-308);
            double key = usage[c] >= threshold && usage[c] > 0 ? Math.Log(usage[c]) - Math.Log(-Math.Log(uniform)) : double.NegativeInfinity;
            return (Id: c, Key: key);
        }).OrderByDescending(item => item.Key).ThenBy(item => item.Id).Take(splits).ToArray();
        for (int i = 0; i < splits; i++)
        {
            int source = keyed[i].Id, destination = unused[i];
            bool identical = true;
            for (int d = 0; d < dimension; d++)
            {
                float value = centroids[source * dimension + d];
                float offset = d % 2 == 0 ? 1e-4f : -1e-4f;
                centroids[source * dimension + d] = value * (1 - offset);
                centroids[destination * dimension + d] = value * (1 + offset);
                identical &= centroids[source * dimension + d] == centroids[destination * dimension + d];
            }
            if (identical)
            {
                int first = destination * dimension;
                float up = MathF.BitIncrement(centroids[first]);
                centroids[first] = float.IsFinite(up) ? up : MathF.BitDecrement(centroids[first]);
            }
            usage[source] /= 2;
            usage[destination] = usage[source];
        }
    }
}
