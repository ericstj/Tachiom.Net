param(
    [Parameter(Mandatory)][string]$ValidationGate,
    [string]$HnswNetProject = $env:HnswNetProject,
    [string]$Toolchain = '1.100.0',
    [string]$ResultName = '2026-12-11-i7-13800h',
    [string]$BaselineDirectory,
    [string]$OriginalDirectory,
    [switch]$CaptureProfile
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$previousLocation = Get-Location
$previousEnvironment = @{}
foreach ($name in @('DOTNET_PROCESSOR_COUNT','DOTNET_TieredCompilation','RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RUSTC_BOOTSTRAP','RUSTFLAGS','HnswNetProject')) {
    $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
$run = {
    Set-Location $root
    Write-Output 'Acquired shared validation gate: building and running both implementations serially.'
    $env:DOTNET_PROCESSOR_COUNT = '1'
    $env:DOTNET_TieredCompilation = '0'
    $env:RAYON_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:RUSTC_BOOTSTRAP = '1'
    $env:RUSTFLAGS = '-C target-cpu=native'
    if ($HnswNetProject) { $env:HnswNetProject = $HnswNetProject }
    if ($BaselineDirectory) { $BaselineDirectory = (Resolve-Path $BaselineDirectory).Path }
    if ($OriginalDirectory) { $OriginalDirectory = (Resolve-Path $OriginalDirectory).Path }
    $inputs = Join-Path $root 'artifacts\bench'
    $output = Join-Path $root "bench\results\$ResultName"
    if (Test-Path $output) { throw "Preserve existing result directory: $output" }
    New-Item -ItemType Directory -Force $inputs,$output | Out-Null
    $actual = git -C .upstream rev-parse HEAD
    if ($actual -ne '61e52e13a4545b003eed02886b38bf58bdfd422b') { throw 'Unexpected upstream commit.' }
    Copy-Item bench\native.rs .upstream\examples\dotnet_benchmark.rs
    dotnet build bench\Tachiom.Benchmarks\Tachiom.Benchmarks.csproj -c Release --verbosity quiet *> artifacts\bench\managed-build.log
    if ($LASTEXITCODE) { Get-Content artifacts\bench\managed-build.log -Tail 30; throw 'Managed build failed.' }
    Push-Location .upstream
    try {
        cargo "+$Toolchain" build --locked --offline --release --example dotnet_benchmark *> ..\artifacts\bench\native-build.log
        if ($LASTEXITCODE) { Get-Content ..\artifacts\bench\native-build.log -Tail 35; throw 'Native build failed.' }
    } finally { Pop-Location }
    python bench\compare.py prepare $inputs
    if ($LASTEXITCODE) { throw 'Input generation failed.' }
    Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json | Set-Content (Join-Path $output 'hardware.json')
    dotnet --info | Set-Content (Join-Path $output 'dotnet-info.txt')
    rustc "+$Toolchain" --version | Set-Content (Join-Path $output 'rustc-version.txt')
    $sources = Get-ChildItem src,bench\Tachiom.Benchmarks -Filter *.cs -Recurse |
        Where-Object { $_.FullName -notmatch '\\(bin|obj)\\' } |
        ForEach-Object { @{ path = [IO.Path]::GetRelativePath($root, $_.FullName); sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash } }
    $sources += Get-Item bench\native.rs,bench\compare.py,bench\profile.py,bench\run.ps1 | ForEach-Object {
        @{ path = [IO.Path]::GetRelativePath($root, $_.FullName); sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash }
    }
    if ($HnswNetProject) {
        $dependencyRoot = Split-Path $HnswNetProject -Parent
        $sources += Get-ChildItem $dependencyRoot -Filter *.cs -Recurse |
            Where-Object { $_.FullName -notmatch '\\(bin|obj)\\' } |
            ForEach-Object { @{ path = 'Hnsw.Net\' + [IO.Path]::GetRelativePath($dependencyRoot, $_.FullName); sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash } }
    }
    $sources += @{ path = '.upstream\Cargo.lock'; sha256 = (Get-FileHash .upstream\Cargo.lock -Algorithm SHA256).Hash }
    $sources | ConvertTo-Json | Set-Content (Join-Path $output 'sources.json')
    $native = Join-Path $root '.upstream\target\release\examples\dotnet_benchmark.exe'
    $managed = Join-Path $root 'bench\Tachiom.Benchmarks\bin\Release\net10.0\Tachiom.Benchmarks.dll'
    @{ managed_sha256 = (Get-FileHash $managed -Algorithm SHA256).Hash; native_sha256 = (Get-FileHash $native -Algorithm SHA256).Hash } |
        ConvertTo-Json | Set-Content (Join-Path $output 'binaries.json')
    Get-ChildItem (Split-Path $managed) -Filter *.dll | ForEach-Object {
        @{ name = $_.Name; sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash }
    } | ConvertTo-Json | Set-Content (Join-Path $output 'managed-binaries.json')
    foreach ($baseline in @(@('baseline',$BaselineDirectory),@('original',$OriginalDirectory))) {
        if ($baseline[1]) {
            Get-ChildItem $baseline[1] -Filter *.dll | ForEach-Object {
                @{ name = $_.Name; sha256 = (Get-FileHash $_.FullName -Algorithm SHA256).Hash }
            } | ConvertTo-Json | Set-Content (Join-Path $output "$($baseline[0])-binaries.json")
        }
    }
    foreach ($tier in @('small','medium','large')) {
        $order = if ($tier -eq 'medium') { @('native','managed') } else { @('managed','native') }
        if ($BaselineDirectory) { $order = @('baseline') + $order }
        if ($OriginalDirectory) { $order = @('original') + $order }
        foreach ($implementation in $order) {
            Write-Output "Running $tier / $implementation (one worker)."
            $input = Join-Path $inputs "$tier.bin"
            $result = Join-Path $output "$tier-$implementation.json"
            if ($implementation -eq 'native') {
                & $native $input $result *> (Join-Path $inputs "$tier-native.log")
            } elseif ($implementation -eq 'managed') {
                dotnet $managed $input $result *> (Join-Path $inputs "$tier-managed.log")
            } elseif ($implementation -eq 'baseline') {
                dotnet (Join-Path $BaselineDirectory 'Tachiom.Benchmarks.dll') $input $result *> (Join-Path $inputs "$tier-baseline.log")
            } else {
                dotnet (Join-Path $OriginalDirectory 'Tachiom.Benchmarks.dll') $input $result *> (Join-Path $inputs "$tier-original.log")
            }
            if ($LASTEXITCODE) { Get-Content (Join-Path $inputs "$tier-$implementation.log") -Tail 30; throw "$tier / $implementation failed." }
        }
    }
    python bench\compare.py summarize $inputs $output
    if ($LASTEXITCODE) { throw 'Aggregation failed.' }
    if ($CaptureProfile) {
        $profile = Join-Path $inputs 'profile-after.nettrace'
        & (Join-Path $HOME '.dotnet\tools\dotnet-trace.exe') collect --providers 'Microsoft-DotNETCore-SampleProfiler:0:5' --format Speedscope --output $profile -- dotnet $managed (Join-Path $inputs 'large.bin') (Join-Path $inputs 'profile-large.json')
        if ($LASTEXITCODE) { throw 'Profiling failed.' }
        python bench\profile.py (Join-Path $inputs 'profile-after.speedscope.json') (Join-Path $output 'profile-after.json') *> (Join-Path $inputs 'profile-after.log')
        if ($LASTEXITCODE) { throw 'Profile aggregation failed.' }
    }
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
