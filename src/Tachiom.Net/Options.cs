namespace TachiomNet;

/// <summary>The source k-means solver used for coarse clusters or residual codebooks.</summary>
public enum KMeansSolver
{
    Lloyd,
    EMeans
}

public enum ClusteringStrategy
{
    TokenAware,
    Global
}

/// <summary>Global k-means nearest-centroid acceleration. Auto enables it from 4096 centroids.</summary>
public enum AnnAssignment
{
    Auto,
    On,
    Off
}

/// <summary>Training parameters. Sampling affects training only; every token is encoded and assigned.</summary>
public sealed record BuildOptions
{
    public int CentroidCount { get; init; } = 256;
    public ClusteringStrategy Clustering { get; init; } = ClusteringStrategy.TokenAware;
    public int GlobalTrainingPointsPerCentroid { get; init; } = 64;
    public AnnAssignment GlobalAssignment { get; init; } = AnnAssignment.Auto;
    /// <summary>Maximum parallel PQ training workers; -1 uses the runtime default.</summary>
    public int MaxDegreeOfParallelism { get; init; } = -1;
    public int Subspaces { get; init; } = 4;
    /// <summary>Coarse training budget; null selects 10 epochs for Lloyd or 2 for e-means.</summary>
    public double? Epochs
    {
        get; init;
    }
    public KMeansSolver CoarseSolver { get; init; } = KMeansSolver.Lloyd;
    public KMeansSolver ProductQuantizerSolver { get; init; } = KMeansSolver.Lloyd;
    public double? ProductQuantizerEpochs
    {
        get; init;
    }
    /// <summary>Null uses upstream's automatic per-token sampling; int.MaxValue disables it.</summary>
    public int? MaximumTrainingVectorsPerToken
    {
        get; init;
    }
    public int ProductQuantizerSampleSize { get; init; } = 10_000_000;
    public int MicroThreshold { get; init; } = 128;
    public int SmallThreshold { get; init; } = 256;
    public bool NormalizeResiduals
    {
        get; init;
    }
    public bool CenterDataset { get; init; } = true;
    public int Seed { get; init; } = 42;
    public int GraphNeighbors { get; init; } = 32;
    public int GraphConstructionEf { get; init; } = 200;
    public int RoutingEf { get; init; } = 64;
}

/// <summary>Candidate budgets and upstream alpha/beta pruning. No exact reranking is performed.</summary>
public sealed record SearchOptions
{
    public int CentroidProbes { get; init; } = 20;
    public int CandidateCount { get; init; } = 500;
    /// <summary>Per-search routing beam; null uses the index's build-time RoutingEf.</summary>
    public int? RoutingEf
    {
        get; init;
    }
    /// <summary>Finite nonnegative kANNolo relative expansion margin. Null/zero disable relaxation; values above one are supported.</summary>
    public float? Lambda
    {
        get; init;
    }
    public float? Alpha { get; init; } = 0.45f;
    public int? Beta
    {
        get; init;
    }
}

/// <summary>A document's zero-based ordinal and compressed MaxSim similarity (higher is better).</summary>
public readonly record struct SearchResult(int DocumentId, float Score);

/// <summary>Coarse centroids in token-id order and one global centroid assignment per token.</summary>
public sealed record ClusteringResult(float[] Centroids, int[] Assignments, bool UsedGlobalFallback);
