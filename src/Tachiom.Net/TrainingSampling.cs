namespace TachiomNet;

internal static class TrainingSampling
{
    internal static int[] UniformRows(int count, int sampleCount, int seed, bool sorted)
    {
        int[] rows = new TrainingRandom(unchecked((ulong)(long)seed)).Sample(count, sampleCount);
        if (sorted)
        {
            Array.Sort(rows);
        }
        return rows;
    }

    // The pinned implementation excludes singleton token types, caps each quota once,
    // and distributes at most one remainder per type. This can underfill the request.
    internal static int[] ProductRows(float[] residuals, int dimension, long[] ids, int sampleCount)
    {
        int n = residuals.Length / dimension;
        if (sampleCount >= n)
        {
            return Enumerable.Range(0, n).ToArray();
        }
        if (ids.Length == 0)
        {
            return UniformRows(n, sampleCount, 42, true);
        }
        var groups = ids.Select((id, i) => (Id: id, Row: i)).GroupBy(item => item.Id).OrderBy(g => g.Key)
            .Select(g => g.Select(item => item.Row).ToArray()).Where(g => g.Length > 1).ToArray();
        double[] scores = new double[groups.Length];
        for (int g = 0; g < groups.Length; g++)
        {
            double[] mean = new double[dimension], m2 = new double[dimension];
            int count = 0;
            foreach (int i in groups[g])
            {
                count++;
                for (int d = 0; d < dimension; d++)
                {
                    float value = residuals[i * dimension + d];
                    double delta = value - mean[d];
                    mean[d] += delta / count;
                    m2[d] += delta * (value - mean[d]);
                }
            }
            scores[g] = Math.Sqrt(count) * m2.Sum() / count;
        }
        double total = scores.Sum();
        double[] shares = groups.Select((g, i) => total > 0 ? scores[i] / total * sampleCount : (double)g.Length / n * sampleCount).ToArray();
        int[] allocation = shares.Select(share => (int)Math.Floor(share)).ToArray();
        int deficit = Math.Max(0, sampleCount - allocation.Sum());
        foreach (int g in Enumerable.Range(0, groups.Length).OrderByDescending(i => shares[i] - allocation[i]).Take(deficit))
        {
            if (allocation[g] < groups[g].Length)
            {
                allocation[g]++;
            }
        }
        TrainingRandom random = new(42);
        List<int> result = new(sampleCount);
        for (int g = 0; g < groups.Length; g++)
        {
            int take = Math.Min(allocation[g], groups[g].Length);
            if (take > 0)
            {
                random.Shuffle(groups[g]);
                result.AddRange(groups[g].Take(take));
            }
        }
        result.Sort();
        return result.ToArray();
    }
}
