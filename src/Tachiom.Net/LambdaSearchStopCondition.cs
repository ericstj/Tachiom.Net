using HnswNet;

namespace TachiomNet;

// kANNolo's best-cap pool and relaxed tail, expressed as a policy over Hnsw.Net's frontier.
internal sealed class LambdaSearchStopCondition : BaseSearchStopCondition
{
    private int _k;
    private int _ef;
    private int _capacity;
    private float _lambda;
    private readonly List<(long Id, float Distance)> _pool = [];
    private readonly HashSet<long> _pending = [];

    internal LambdaSearchStopCondition(int k, int ef, float lambda) => Configure(k, ef, lambda);

    internal void Configure(int k, int ef, float lambda)
    {
        _k = k;
        _ef = Math.Max(1, ef);
        _capacity = Math.Max(k, _ef);
        _lambda = lambda;
    }

    protected override void OnSearchStarted()
    {
        _pool.Clear();
        _pending.Clear();
    }

    public override void AddPointToResult(long id, ReadOnlySpan<float> vector, float distance)
    {
        int lo = 0, hi = _pool.Count;
        while (lo < hi)
        {
            int mid = lo + (hi - lo) / 2;
            if (_pool[mid].Distance <= distance)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }

        _pool.Insert(lo, (id, distance));
        _pending.Add(id);
    }

    public override void RemovePointFromResult(long id, ReadOnlySpan<float> vector, float distance)
    {
        _pool.RemoveAt(_pool.Count - 1);
        // For lambda > 1 a later improvement can loosen the relative bound. A point
        // discarded now must not reappear merely because HNSW still has it queued.
        if (_lambda == 0 || !Eligible(distance))
        {
            _pending.Remove(id);
        }
    }

    public override bool ShouldStopSearch(float candidateDistance, float lowerBound) =>
        _pool.Count >= _k && !Eligible(candidateDistance);

    public override bool ShouldConsiderCandidate(float candidateDistance, float lowerBound) =>
        _pool.Count < _capacity || candidateDistance < _pool[^1].Distance || _lambda > 0 && Eligible(candidateDistance);

    public override bool ShouldRemoveExtra() => _pool.Count > _capacity;

    public override bool ShouldExpandCandidate(long id, float distance) => _pending.Remove(id);

    public override void FilterResults(List<(long Id, float Distance)> results)
    {
        if (results.Count > _k)
        {
            results.RemoveRange(_k, results.Count - _k);
        }
    }

    private bool Eligible(float distance)
    {
        if (_pool.Count < _ef)
        {
            return true;
        }

        float threshold = _pool[_ef - 1].Distance;
        return distance <= threshold + MathF.Abs(threshold) * _lambda;
    }
}
