param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Task,

    [Parameter(Position = 1)]
    [int]$MaxSteps = 30,

    [switch]$DumpOnly,

    [switch]$DebugImage,

    [switch]$Visual,

    [switch]$NoVisual,

    [switch]$NoOcr,

    [string]$DebugDir = "debug_observations"
)

$ErrorActionPreference = "Stop"

$python = Join-Path $PSScriptRoot ".conda-env\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project conda environment not found: $python"
}

$argsList = @((Join-Path $PSScriptRoot "cloud.py"), $Task, "--max-steps", $MaxSteps)
if ($DumpOnly) {
    $argsList += "--dump-only"
}
if ($DebugImage) {
    $argsList += "--debug-image"
}
if ($Visual) {
    $argsList += "--visual"
}
if ($NoVisual) {
    $argsList += "--no-visual"
}
if ($NoOcr) {
    $argsList += "--no-ocr"
}
if ($DebugDir) {
    $argsList += @("--debug-dir", $DebugDir)
}

& $python @argsList
