param(
    [string]$Toolchain = 'nightly-2026-10-16',
    [switch]$UseBootstrap
)

$ErrorActionPreference = 'Stop'
$installed = rustup toolchain list
if ($LASTEXITCODE -or !($installed | Where-Object { $_.StartsWith("$Toolchain-") -or $_.StartsWith("$Toolchain ") })) {
    throw "Rust toolchain '$Toolchain' must already be installed. No toolchain is installed automatically."
}
$previousBootstrap = $env:RUSTC_BOOTSTRAP
Push-Location (Join-Path $PSScriptRoot '..')
try {
    if ($UseBootstrap) { $env:RUSTC_BOOTSTRAP = '1' }
    if (!(Test-Path '.upstream\Cargo.toml')) {
        git clone https://github.com/tusKANNy/tachiom.git .upstream
        if ($LASTEXITCODE) { throw 'Clone failed' }
    }
    git -C .upstream checkout --detach 61e52e13a4545b003eed02886b38bf58bdfd422b
    if ($LASTEXITCODE) { throw 'Checkout failed' }
    New-Item -ItemType Directory -Force .upstream\examples | Out-Null
    Copy-Item tools\oracle.rs .upstream\examples\dotnet_oracle.rs
    $output = Join-Path (Get-Location) 'tests\Tachiom.Net.Tests\oracle.json'
    Push-Location .upstream
    try {
        cargo "+$Toolchain" run --example dotnet_oracle -- $output
        if ($LASTEXITCODE) { throw 'Upstream oracle failed' }
    } finally {
        $env:RUSTC_BOOTSTRAP = $previousBootstrap
        Pop-Location
    }
} finally { Pop-Location }
