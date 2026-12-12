using TachiomNet;

const int dimension = 8;
float[] vectors = Enumerable.Range(0, 256 * dimension)
    .Select(i => ((i * 17 + i / dimension * 13) % 101) / 64f - 0.75f).ToArray();
long[] tokenIds = Enumerable.Range(0, 256).Select(i => (long)(i % 4)).ToArray();
int[] lengths = Enumerable.Repeat(8, 32).ToArray();

using var index = TachiomIndex.Build(dimension, vectors, tokenIds, lengths,
    new BuildOptions { CentroidCount = 4 });
float[] query = vectors.AsSpan(7 * 8 * dimension, 3 * dimension).ToArray();
var options = new SearchOptions { CentroidProbes = 4, Alpha = null };
foreach (var hit in index.Search(query, 5, options))
{
    Console.WriteLine($"Document {hit.DocumentId}: {hit.Score:F6}");
}

using MemoryStream saved = new();
index.Save(saved);
saved.Position = 0;
using var loaded = TachiomIndex.Load(saved);
if (!index.Search(query, 5, options).SequenceEqual(loaded.Search(query, 5, options)))
{
    throw new InvalidOperationException("Persistence changed search results.");
}
