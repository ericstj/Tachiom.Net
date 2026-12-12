using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using TachiomNet;

if (Environment.ProcessorCount != 1)
{
    throw new InvalidOperationException("Set DOTNET_PROCESSOR_COUNT=1 before starting the process.");
}
using BinaryReader reader = new(File.OpenRead(args[0]));
if (reader.ReadUInt32() != 0x31425454)
{
    throw new InvalidDataException("Invalid benchmark input.");
}
int dim = reader.ReadInt32(), docs = reader.ReadInt32(), coarseCount = reader.ReadInt32();
int queryCount = reader.ReadInt32(), queryTokens = reader.ReadInt32();
int[] lengths = Enumerable.Range(0, docs).Select(_ => reader.ReadInt32()).ToArray();
float[] ReadFloats(int count) => Enumerable.Range(0, count).Select(_ => reader.ReadSingle()).ToArray();
float[] vectors = ReadFloats(lengths.Sum() * dim), coarse = ReadFloats(coarseCount * dim);
int[] assignments = Enumerable.Range(0, lengths.Sum()).Select(_ => reader.ReadInt32()).ToArray();
float[] pq = ReadFloats(256 * dim), queries = ReadFloats(queryCount * queryTokens * dim);
var modes = new List<object>();
SearchOptions search = new() { CentroidProbes = Math.Min(20, coarseCount), CandidateCount = Math.Min(256, docs), RoutingEf = 64, Lambda = 0.1f, Alpha = null };
foreach (string mode in new[] { "pretrained", "trained-flat", "trained-ann" })
{
    TachiomIndex Build()
    {
        BuildOptions options = new()
        {
            CentroidCount = coarseCount,
            Clustering = ClusteringStrategy.Global,
            GlobalAssignment = mode == "trained-ann" ? AnnAssignment.On : AnnAssignment.Off,
            Epochs = 3,
            ProductQuantizerEpochs = 3,
            ProductQuantizerSampleSize = 1024,
            CenterDataset = false,
            GraphNeighbors = 32,
            GraphConstructionEf = 200,
            RoutingEf = 64,
            Seed = 42,
            MaxDegreeOfParallelism = 1
        };
        return mode == "pretrained"
            ? TachiomIndex.FromPretrained(dim, vectors, lengths, coarse, assignments, pq, options)
            : TachiomIndex.Build(dim, vectors, [], lengths, options);
    }

    using (TachiomIndex warm = Build())
    {
        for (int pass = 0; pass < 3; pass++)
        {
            for (int q = 0; q < queryCount; q++)
            {
                _ = warm.Search(queries.AsSpan(q * queryTokens * dim, queryTokens * dim), 10, search);
            }
        }
    }
    List<double> buildMs = [];
    TachiomIndex? index = null;
    for (int repeat = 0; repeat < 3; repeat++)
    {
        index?.Dispose();
        index = null;
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long start = Stopwatch.GetTimestamp();
        index = Build();
        buildMs.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
    }
    TachiomIndex ready = index!;
    using (ready)
    {
        for (int q = 0; q < queryCount; q++)
        {
            _ = ready.Search(queries.AsSpan(q * queryTokens * dim, queryTokens * dim), 10, search);
        }
        List<double> queryUs = [];
        List<int[]> ids = [];
        List<float[]> scores = [];
        long allocatedBytes = 0;
        for (int repeat = 0; repeat < 5; repeat++)
        {
            for (int q = 0; q < queryCount; q++)
            {
                long before = GC.GetAllocatedBytesForCurrentThread();
                long start = Stopwatch.GetTimestamp();
                var hits = ready.Search(queries.AsSpan(q * queryTokens * dim, queryTokens * dim), 10, search);
                double elapsed = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
                allocatedBytes += GC.GetAllocatedBytesForCurrentThread() - before;
                queryUs.Add(elapsed);
                if (repeat == 0)
                {
                    ids.Add(hits.Select(h => h.DocumentId).ToArray());
                    scores.Add(hits.Select(h => h.Score).ToArray());
                }
            }
        }
        using MemoryStream saved = new();
        ready.Save(saved);
        List<double> loadMs = [];
        byte[] bytes = saved.ToArray();
        for (int repeat = 0; repeat < 3; repeat++)
        {
            using MemoryStream input = new(bytes, false);
            long start = Stopwatch.GetTimestamp();
            using var loaded = TachiomIndex.Load(input);
            loadMs.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        }
        modes.Add(new
        {
            mode,
            build_ms = buildMs,
            load_ms = loadMs,
            query_us = queryUs,
            index_bytes = saved.Length,
            allocated_bytes = allocatedBytes,
            ids,
            scores
        });
    }
}
File.WriteAllText(args[1], JsonSerializer.Serialize(new
{
    runtime = RuntimeInformation.FrameworkDescription,
    processor_count = Environment.ProcessorCount,
    vector_float_width = Vector<float>.Count,
    avx2 = Avx2.IsSupported,
    avx512f = Avx512F.IsSupported,
    training_workers = 1,
    dimension = dim,
    documents = docs,
    tokens = lengths.Sum(),
    modes
}));
