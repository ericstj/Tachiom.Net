using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace TachiomNet;

internal static class Numerics
{
    internal static void ValidateVectors(ReadOnlySpan<float> values, int dimension, bool half = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimension);
        if (values.Length % dimension != 0)
        {
            throw new ArgumentException("Vectors must contain complete dimension-sized rows.", nameof(values));
        }

        foreach (float value in values)
        {
            if (!float.IsFinite(value) || (half && !Half.IsFinite((Half)value)))
            {
                throw new ArgumentException("Vectors must be finite and, for document/coarse vectors, representable as binary16.", nameof(values));
            }
        }
    }

    internal static float[] HalfCopy(ReadOnlySpan<float> values)
    {
        float[] result = new float[values.Length];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = (float)(Half)values[i];
        }

        return result;
    }

    internal static int Nearest(ReadOnlySpan<float> value, ReadOnlySpan<float> centroids, int dimension)
    {
        if (dimension == Vector<float>.Count || dimension == 2 * Vector<float>.Count)
        {
            return NearestVectors(value, centroids, dimension);
        }
        if (dimension == 4)
        {
            return NearestFour(value, centroids);
        }
        int best = 0;
        float bestDistance = float.PositiveInfinity;
        for (int c = 0; c < centroids.Length / dimension; c++)
        {
            float distance = SquaredDistance(value, centroids.Slice(c * dimension, dimension));
            if (distance < bestDistance)
            {
                bestDistance = distance;
                best = c;
            }
        }
        return best;
    }

    private static int NearestVectors(ReadOnlySpan<float> value, ReadOnlySpan<float> centroids, int dimension)
    {
        ref float data = ref MemoryMarshal.GetReference(centroids);
        Vector<float> first = new(value);
        int count = centroids.Length / dimension;
        int best = 0;
        float bestDistance = float.PositiveInfinity;
        if (dimension == Vector<float>.Count)
        {
            for (int c = 0; c < count; c++)
            {
                Vector<float> difference = first - Vector.LoadUnsafe(ref data, (nuint)(c * dimension));
                float distance = Vector.Sum(difference * difference);
                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    best = c;
                }
            }
        }
        else
        {
            Vector<float> second = new(value.Slice(Vector<float>.Count));
            for (int c = 0; c < count; c++)
            {
                Vector<float> difference = first - Vector.LoadUnsafe(ref data, (nuint)(c * dimension));
                Vector<float> sum = difference * difference;
                difference = second - Vector.LoadUnsafe(ref data, (nuint)(c * dimension + Vector<float>.Count));
                sum += difference * difference;
                float distance = Vector.Sum(sum);
                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    best = c;
                }
            }
        }
        return best;
    }

    private static int NearestFour(ReadOnlySpan<float> value, ReadOnlySpan<float> centroids)
    {
        float x0 = value[0], x1 = value[1], x2 = value[2], x3 = value[3];
        ref float data = ref MemoryMarshal.GetReference(centroids);
        int best = 0;
        float bestDistance = float.PositiveInfinity;
        for (int c = 0; c < centroids.Length / 4; c++)
        {
            float d0 = x0 - Unsafe.Add(ref data, c * 4);
            float d1 = x1 - Unsafe.Add(ref data, c * 4 + 1);
            float d2 = x2 - Unsafe.Add(ref data, c * 4 + 2);
            float d3 = x3 - Unsafe.Add(ref data, c * 4 + 3);
            float distance = d0 * d0;
            distance += d1 * d1;
            distance += d2 * d2;
            distance += d3 * d3;
            if (distance < bestDistance)
            {
                bestDistance = distance;
                best = c;
            }
        }
        return best;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float SquaredDistance(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        ref float l = ref MemoryMarshal.GetReference(left);
        ref float r = ref MemoryMarshal.GetReference(right);
        Vector<float> sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= left.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            Vector<float> difference = Vector.LoadUnsafe(ref l, (nuint)i) - Vector.LoadUnsafe(ref r, (nuint)i);
            sum += difference * difference;
        }
        float result = Vector.Sum(sum);
        for (; i < left.Length; i++)
        {
            float difference = left[i] - right[i];
            result += difference * difference;
        }
        return result;
    }

    // vectorium Lloyd updates means, then splits empty clusters with alternating perturbations.
    internal static float[] Train(float[] data, int dimension, int count, double epochs, int seed, bool half, KMeansSolver solver = KMeansSolver.Lloyd, bool ann = false)
    {
        ValidateEpochs(solver, epochs);
        int n = data.Length / dimension;
        if (count < 1 || count > n)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }

        if (count == n)
        {
            return half ? HalfCopy(data) : (float[])data.Clone();
        }

        if (solver == KMeansSolver.EMeans)
        {
            return EMeans.Train(data, dimension, count, epochs, seed, half, ann);
        }

        TrainingRandom init = new(unchecked((ulong)(long)seed + 1)), split = new(unchecked((ulong)(long)seed));
        int[] sample = init.Sample(n, count);
        float[] centroids = new float[checked(count * dimension)];
        for (int c = 0; c < count; c++)
        {
            data.AsSpan(sample[c] * dimension, dimension).CopyTo(centroids.AsSpan(c * dimension));
        }

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            using CentroidAssignment? assignment = ann ? CentroidAssignment.Hnsw(centroids, dimension) : null;
            float[] means = new float[centroids.Length];
            float[] sizes = new float[count];
            for (int i = 0; i < n; i++)
            {
                var row = data.AsSpan(i * dimension, dimension);
                int c = assignment?.Nearest(row) ?? Nearest(row, centroids, dimension);
                sizes[c]++;
                for (int d = 0; d < dimension; d++)
                {
                    means[c * dimension + d] += row[d];
                }
            }
            for (int c = 0; c < count; c++)
            {
                if (sizes[c] > 0)
                {
                    for (int d = 0; d < dimension; d++)
                    {
                        means[c * dimension + d] *= 1f / sizes[c];
                    }
                }
            }

            for (int c = 0; c < count; c++)
            {
                if (sizes[c] != 0)
                {
                    continue;
                }

                int donor = 0;
                while (split.NextSingle() >= (sizes[donor] - 1) / (n - count))
                {
                    donor = (donor + 1) % count;
                }

                for (int d = 0; d < dimension; d++)
                {
                    float value = means[donor * dimension + d];
                    float epsilon = d % 2 == 0 ? 1f / 1024 : -1f / 1024;
                    means[c * dimension + d] = value * (1 + epsilon);
                    means[donor * dimension + d] = value * (1 - epsilon);
                }
                sizes[c] = sizes[donor] / 2;
                sizes[donor] /= 2;
            }
            centroids = half ? HalfCopy(means) : means;
        }
        return centroids;
    }

    internal static double ResolveEpochs(KMeansSolver solver, double? epochs)
    {
        double result = epochs ?? (solver == KMeansSolver.EMeans ? 2 : 10);
        ValidateEpochs(solver, result);
        return result;
    }

    private static void ValidateEpochs(KMeansSolver solver, double epochs)
    {
        if (!Enum.IsDefined(solver) || !double.IsFinite(epochs) || epochs <= 0 || epochs > int.MaxValue ||
            (solver == KMeansSolver.Lloyd && epochs != Math.Truncate(epochs)))
        {
            throw new ArgumentOutOfRangeException(nameof(epochs), "Epochs must be positive and finite; Lloyd requires whole epochs.");
        }
    }
}
