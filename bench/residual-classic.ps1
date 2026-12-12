param([Parameter(Mandatory)][string]$ValidationGate)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$previousLocation = Get-Location
$previousEnvironment = @{}
foreach ($name in @('DOTNET_PROCESSOR_COUNT','DOTNET_TieredCompilation')) {
    $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
$run = {
    Set-Location $root
    $output = 'bench\results\classic-residual-2026-12-11'
    if (Test-Path $output) { throw 'Preserve existing residual check.' }
    New-Item -ItemType Directory $output | Out-Null
    $env:DOTNET_PROCESSOR_COUNT='1'
    $env:DOTNET_TieredCompilation='0'
    $order = @('growth','classic','classic','growth','growth','classic','classic','growth')
    @{order=$order;build_samples_per_process=3;warm_builds_per_case=1;selection='Fixed ABBA ABBA, all samples retained'} |
        ConvertTo-Json | Set-Content (Join-Path $output 'order.json')
    for ($i=0; $i -lt $order.Length; $i++) {
        $implementation = $order[$i]
        $binary = Join-Path $root "artifacts\build-profile-$implementation\Tachiom.BuildProfile.dll"
        dotnet $binary artifacts\bench (Join-Path $output "$i-$implementation.json")
        if ($LASTEXITCODE) { throw "Residual check failed: $i/$implementation" }
    }
    python bench\summarize-classic.py $output
    if ($LASTEXITCODE) { throw 'Residual summary failed.' }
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
