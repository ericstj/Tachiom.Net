using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using TachiomNet;

if (Environment.ProcessorCount != 1)
{
    throw new InvalidOperationException("Set DOTNET_PROCESSOR_COUNT=1.");
}
List<object> results = [];
foreach (var (tier, mode) in new[] { ("small", "pretrained"), ("large", "trained-ann") })
{
    using BinaryReader reader = new(File.OpenRead(Path.Combine(args[0], tier + ".bin")));
    if (reader.ReadUInt32() != 0x31425454)
    {
        throw new InvalidDataException();
    }
    int dimension = reader.ReadInt32(), documents = reader.ReadInt32(), centroids = reader.ReadInt32();
    _ = reader.ReadInt32();
    _ = reader.ReadInt32();
    int[] lengths = Enumerable.Range(0, documents).Select(_ => reader.ReadInt32()).ToArray();
    int tokens = lengths.Sum();
    float[] Floats(int count) => Enumerable.Range(0, count).Select(_ => reader.ReadSingle()).ToArray();
    float[] vectors = Floats(tokens * dimension), coarse = Floats(centroids * dimension);
    int[] assignments = Enumerable.Range(0, tokens).Select(_ => reader.ReadInt32()).ToArray();
    float[] pq = Floats(256 * dimension);
    BuildOptions options = new()
    {
        CentroidCount = centroids,
        Clustering = ClusteringStrategy.Global,
        GlobalAssignment = AnnAssignment.On,
        GlobalTrainingPointsPerCentroid = 64,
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
    TachiomIndex Build() => mode == "pretrained"
        ? TachiomIndex.FromPretrained(dimension, vectors, lengths, coarse, assignments, pq, options)
        : TachiomIndex.Build(dimension, vectors, [], lengths, options);
    BuildProbe.Reset();
    using (var warm = Build())
    {
    }
    object graphChecks = BuildProbe.Snapshot();
    List<object> samples = [];
    for (int repeat = 0; repeat < 3; repeat++)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        BuildProbe.Reset();
        BuildProbe.Enabled = true;
        long processBytes = GC.GetTotalAllocatedBytes(true);
        TachiomIndex index;
        using (BuildProbe.Measure("build.total"))
        {
            index = Build();
        }
        processBytes = GC.GetTotalAllocatedBytes(true) - processBytes;
        BuildProbe.Enabled = false;
        samples.Add(new { process_allocated_bytes = processBytes, measurement = BuildProbe.Snapshot() });
        index.Dispose();
    }
    results.Add(new { tier, mode, dimension, documents, tokens, centroids, graphChecks, samples });
}
File.WriteAllText(args[1], JsonSerializer.Serialize(new
{
    runtime = RuntimeInformation.FrameworkDescription,
    processor_count = Environment.ProcessorCount,
    vector_float_width = Vector<float>.Count,
    results
}, new JsonSerializerOptions { WriteIndented = true }));
