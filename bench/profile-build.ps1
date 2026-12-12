param(
    [Parameter(Mandatory)][string]$ValidationGate,
    [Parameter(Mandatory)][string]$HnswProfileDirectory,
    [string]$Label = 'before',
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$previousLocation = Get-Location
$previousEnvironment = @{}
foreach ($name in @('DOTNET_PROCESSOR_COUNT','DOTNET_TieredCompilation')) {
    $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
$run = {
    Set-Location $root
    $env:DOTNET_PROCESSOR_COUNT = '1'
    $env:DOTNET_TieredCompilation = '0'
    $HnswProfileDirectory = (Resolve-Path $HnswProfileDirectory).Path
    $generated = Join-Path $root 'artifacts\build-profile-src'
    $output = Join-Path $root 'bench\results\build-callsite-2026-12-11'
    New-Item -ItemType Directory -Force $generated,$output | Out-Null
    function Replace-Once([string]$text, [string]$old, [string]$replacement) {
        if ([regex]::Matches($text, [regex]::Escape($old)).Count -ne 1) { throw "Instrumentation site changed: $old" }
        return $text.Replace($old,$replacement)
    }
    $index = [IO.File]::ReadAllText((Join-Path $root 'src\Tachiom.Net\TachiomIndex.cs')).Replace("`r`n","`n")
    $index = Replace-Once $index '        _routing = new HnswIndex' @'
        BuildProbe.Graph("routing", dimension, CentroidCount, options.GraphNeighbors, options.GraphConstructionEf, options.RoutingEf);
        using var graphBuild = BuildProbe.Measure("routing.graph.build");
        var graphConstructor = BuildProbe.Measure("routing.graph.constructor");
        _routing = new HnswIndex
'@
    $index = Replace-Once $index '        for (int c = 0; c < CentroidCount; c++)' "        graphConstructor.Dispose();`n        for (int c = 0; c < CentroidCount; c++)"
    $index = Replace-Once $index '            _routing.Add(c, coarse.AsSpan(c * dimension, dimension));' '            using (BuildProbe.Measure("routing.graph.add")) { _routing.Add(c, coarse.AsSpan(c * dimension, dimension)); }'
    $routingEnd = "            using (BuildProbe.Measure(`"routing.graph.add`")) { _routing.Add(c, coarse.AsSpan(c * dimension, dimension)); }`n        }"
    $index = Replace-Once $index $routingEnd ($routingEnd + "`n        BuildProbe.CheckGraph(`"routing`", _routing);")
    [IO.File]::WriteAllText((Join-Path $generated 'TachiomIndex.cs'), $index)
    $assignment = [IO.File]::ReadAllText((Join-Path $root 'src\Tachiom.Net\CentroidAssignment.cs')).Replace("`r`n","`n")
    $assignment = Replace-Once $assignment '        var result = new CentroidAssignment(dimension);' @'
        BuildProbe.Graph("assignment", dimension, centroids.Length / dimension, 32, 200, 16);
        using var graphBuild = BuildProbe.Measure("assignment.graph.build");
        var result = new CentroidAssignment(dimension);
'@
    $assignment = Replace-Once $assignment '            result._graph = new HnswIndex(dimension, DistanceMetric.EuclideanL2, 32, 200, 42) { Ef = 16 };' '            using (BuildProbe.Measure("assignment.graph.constructor")) { result._graph = new HnswIndex(dimension, DistanceMetric.EuclideanL2, 32, 200, 42) { Ef = 16 }; }'
    $assignment = Replace-Once $assignment '                result._graph.Add(c, centroids.AsSpan(c * dimension, dimension));' '                using (BuildProbe.Measure("assignment.graph.add")) { result._graph.Add(c, centroids.AsSpan(c * dimension, dimension)); }'
    $assignment = Replace-Once $assignment '            return result;' "            BuildProbe.CheckGraph(`"assignment`", result._graph);`n            return result;"
    $assignment = Replace-Once $assignment '            return checked((int)_graph.Search(query, 1)[0].Id);' @'
            using var measuredSearch = BuildProbe.Measure("assignment.search");
            return checked((int)_graph.Search(query, 1)[0].Id);
'@
    [IO.File]::WriteAllText((Join-Path $generated 'CentroidAssignment.cs'), $assignment)
    dotnet build bench\Tachiom.BuildProfile\Tachiom.BuildProfile.csproj -c Release "-p:HnswProfileDirectory=$HnswProfileDirectory" --verbosity quiet
    if ($LASTEXITCODE) { throw 'Profile overlay build failed.' }
    if ((Get-FileHash (Join-Path $HnswProfileDirectory 'Hnsw.Net.dll')).Hash -ne (Get-FileHash bench\Tachiom.BuildProfile\bin\Release\net10.0\Hnsw.Net.dll).Hash) { throw 'Unexpected runtime Hnsw assembly.' }
    if ($PrepareOnly) {
        $frozen = Join-Path $root "artifacts\build-profile-$Label"
        if (Test-Path $frozen) { throw "Preserve existing frozen profile: $frozen" }
        New-Item -ItemType Directory $frozen | Out-Null
        Copy-Item bench\Tachiom.BuildProfile\bin\Release\net10.0\* $frozen
    } else {
        dotnet bench\Tachiom.BuildProfile\bin\Release\net10.0\Tachiom.BuildProfile.dll artifacts\bench (Join-Path $output "$Label.json")
        if ($LASTEXITCODE) { throw 'Instrumented build failed.' }
    }
    Get-Item src\Tachiom.Net\*.cs,bench\Tachiom.BuildProfile\*.cs,bench\profile-build.ps1,(Join-Path $generated '*.cs'),(Join-Path $HnswProfileDirectory 'Hnsw.Net.dll') | ForEach-Object {
        @{path=$_.FullName;sha256=(Get-FileHash $_.FullName -Algorithm SHA256).Hash}
    } | ConvertTo-Json | Set-Content (Join-Path $output "$Label-sources.json")
}.GetNewClosure()
try {
    & $ValidationGate $run
} finally {
    Set-Location $previousLocation
    foreach ($name in $previousEnvironment.Keys) {
        if ($null -eq $previousEnvironment[$name]) {
            Remove-Item "Env:\$name" -ErrorAction SilentlyContinue
        } else {
            Set-Item "Env:\$name" $previousEnvironment[$name]
        }
    }
}
