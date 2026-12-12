using System.Diagnostics;
using System.Security.Cryptography;
using HnswNet;

namespace TachiomNet;

internal static class BuildProbe
{
    private static readonly Dictionary<string, Counter> Counters = [];
    private static readonly List<object> Graphs = [];
    private static readonly List<object> GraphChecks = [];
    internal static bool Enabled;

    internal static void Reset()
    {
        Counters.Clear();
        Graphs.Clear();
        GraphChecks.Clear();
    }

    internal static Scope Measure(string stage) => Enabled ? new(stage) : default;

    internal static void CheckGraph(string stage, HnswIndex index)
    {
        if (!Enabled)
        {
            using MemoryStream saved = new();
            index.Save(saved);
            GraphChecks.Add(new { stage, sha256 = Convert.ToHexString(SHA256.HashData(saved.GetBuffer().AsSpan(0, (int)saved.Length))) });
        }
    }

    internal static void Graph(string stage, int dimension, int vectors, int m, int constructionEf, int searchEf)
    {
        if (Enabled)
        {
            Graphs.Add(new { stage, dimension, vectors, m, construction_ef = constructionEf, search_ef = searchEf });
        }
    }

    internal static object Snapshot() => new
    {
        graphs = Graphs.ToArray(),
        graph_checks = GraphChecks.ToArray(),
        operations = Counters.ToDictionary(pair => pair.Key, pair => new
        {
            calls = pair.Value.Calls,
            elapsed_ms = pair.Value.Ticks * 1000.0 / Stopwatch.Frequency,
            allocated_bytes = pair.Value.Bytes,
            max_call_allocated_bytes = pair.Value.MaxBytes
        })
    };

    internal readonly struct Scope : IDisposable
    {
        private readonly string? _stage;
        private readonly long _time;
        private readonly long _bytes;

        internal Scope(string stage)
        {
            _stage = stage;
            _bytes = GC.GetAllocatedBytesForCurrentThread();
            _time = Stopwatch.GetTimestamp();
        }

        public void Dispose()
        {
            if (_stage is null)
            {
                return;
            }
            long ticks = Stopwatch.GetTimestamp() - _time;
            long bytes = GC.GetAllocatedBytesForCurrentThread() - _bytes;
            if (!Counters.TryGetValue(_stage, out Counter? counter))
            {
                counter = new();
                Counters.Add(_stage, counter);
            }
            counter.Calls++;
            counter.Ticks += ticks;
            counter.Bytes += bytes;
            counter.MaxBytes = Math.Max(counter.MaxBytes, bytes);
        }
    }

    private sealed class Counter
    {
        internal long Calls;
        internal long Ticks;
        internal long Bytes;
        internal long MaxBytes;
    }
}
