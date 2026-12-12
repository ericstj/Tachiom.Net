using System.Security.Cryptography;
using System.Text;

namespace TachiomNet;

public sealed partial class TachiomIndex
{
    /// <summary>Saves a checksummed managed format; leaves the stream open. This is not upstream's bincode format.</summary>
    public void Save(Stream stream)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(stream);
        using MemoryStream payload = new();
        using (BinaryWriter writer = new(payload, Encoding.UTF8, true))
        {
            writer.Write(Dimension);
            writer.Write(Subspaces);
            writer.Write(CentroidCount);
            writer.Write(DocumentCount);
            writer.Write(TokenCount);
            writer.Write(_options.GraphNeighbors);
            writer.Write(_options.GraphConstructionEf);
            writer.Write(_options.RoutingEf);
            writer.Write(_options.Seed);
            writer.Write(_norms is not null);
            writer.Write(_mean is not null);
            foreach (float v in _coarse)
            {
                writer.Write(v);
            }

            foreach (float v in _pq)
            {
                writer.Write(v);
            }

            foreach (int v in _starts)
            {
                writer.Write(v);
            }

            foreach (int v in _assignments)
            {
                writer.Write(v);
            }

            writer.Write(_codes);
            if (_norms is not null)
            {
                foreach (Half v in _norms)
                {
                    writer.Write(BitConverter.HalfToUInt16Bits(v));
                }
            }

            if (_mean is not null)
            {
                foreach (float v in _mean)
                {
                    writer.Write(v);
                }
            }
        }
        ReadOnlySpan<byte> bytes = payload.GetBuffer().AsSpan(0, checked((int)payload.Length));
        using BinaryWriter output = new(stream, Encoding.UTF8, true);
        output.Write("TACHIOMN"u8);
        output.Write(1);
        output.Write(bytes.Length);
        output.Write(SHA256.HashData(bytes));
        output.Write(bytes);
    }

    /// <summary>Loads one managed index and rebuilds its HNSW routing graph. Rejects malformed, truncated or checksum-invalid data before construction.</summary>
    public static TachiomIndex Load(Stream stream, int maximumPayloadBytes = 1_073_741_824)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maximumPayloadBytes);
        using BinaryReader input = new(stream, Encoding.UTF8, true);
        try
        {
            if (!input.ReadBytes(8).AsSpan().SequenceEqual("TACHIOMN"u8) || input.ReadInt32() != 1)
            {
                throw new InvalidDataException("Unrecognized Tachiom.Net format/version.");
            }

            int length = input.ReadInt32();
            if (length < 38 || length > maximumPayloadBytes)
            {
                throw new InvalidDataException("Index payload exceeds configured bounds.");
            }

            byte[] expected = input.ReadBytes(32), bytes = input.ReadBytes(length);
            if (bytes.Length != length || !SHA256.HashData(bytes).AsSpan().SequenceEqual(expected))
            {
                throw new InvalidDataException("Truncated or corrupt index payload.");
            }

            using MemoryStream payload = new(bytes, false);
            using BinaryReader reader = new(payload);
            int dimension = reader.ReadInt32(), subspaces = reader.ReadInt32(), centroids = reader.ReadInt32(), docs = reader.ReadInt32(), tokens = reader.ReadInt32();
            BuildOptions options = new()
            {
                Subspaces = subspaces,
                GraphNeighbors = reader.ReadInt32(),
                GraphConstructionEf = reader.ReadInt32(),
                RoutingEf = reader.ReadInt32(),
                Seed = reader.ReadInt32()
            };
            bool normalize = reader.ReadBoolean(), center = reader.ReadBoolean();
            ValidateOptions(dimension, options);
            if (centroids <= 0 || docs < 0 || tokens < 0)
            {
                throw new InvalidDataException("Invalid index shape.");
            }

            long expectedLength = 38L + ((long)centroids * dimension + 256L * dimension + docs + 1L + tokens) * 4
                + (long)tokens * subspaces + (normalize ? tokens * 2L : 0) + (center ? dimension * 4L : 0);
            if (expectedLength != length)
            {
                throw new InvalidDataException("Index shape does not match payload length.");
            }

            float[] ReadFloats(int count)
            {
                float[] result = new float[count];
                for (int i = 0; i < count; i++)
                {
                    result[i] = reader.ReadSingle();
                    if (!float.IsFinite(result[i]))
                    {
                        throw new InvalidDataException("Nonfinite index value.");
                    }
                }
                return result;
            }
            float[] coarse = ReadFloats(checked(centroids * dimension)), pq = ReadFloats(checked(256 * dimension));
            Numerics.ValidateVectors(coarse, dimension, true);
            int[] starts = new int[checked(docs + 1)], assignments = new int[tokens];
            for (int i = 0; i < starts.Length; i++)
            {
                starts[i] = reader.ReadInt32();
                if (starts[i] < 0 || starts[i] > tokens || (i == 0 ? starts[i] != 0 : starts[i] < starts[i - 1]))
                {
                    throw new InvalidDataException("Invalid document offsets.");
                }
            }
            if (starts[^1] != tokens)
            {
                throw new InvalidDataException("Token count mismatch.");
            }

            for (int i = 0; i < tokens; i++)
            {
                assignments[i] = reader.ReadInt32();
                if ((uint)assignments[i] >= (uint)centroids)
                {
                    throw new InvalidDataException("Invalid coarse assignment.");
                }
            }
            byte[] codes = reader.ReadBytes(checked(tokens * subspaces));
            Half[]? norms = normalize ? new Half[tokens] : null;
            if (norms is not null)
            {
                for (int i = 0; i < tokens; i++)
                {
                    norms[i] = BitConverter.UInt16BitsToHalf(reader.ReadUInt16());
                    if (!Half.IsFinite(norms[i]) || norms[i] < (Half)0)
                    {
                        throw new InvalidDataException("Invalid residual norm.");
                    }
                }
            }

            float[]? mean = center ? ReadFloats(dimension) : null;
            return new(dimension, coarse, pq, assignments, starts, codes, norms, mean, options with
            {
                NormalizeResiduals = normalize,
                CenterDataset = center
            });
        }
        catch (Exception ex) when (ex is EndOfStreamException or OverflowException or ArgumentException)
        {
            throw new InvalidDataException("Invalid Tachiom.Net index.", ex);
        }
    }
}
