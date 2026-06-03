$ErrorActionPreference = "Stop"

$python = Join-Path $PSScriptRoot ".conda-env\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project conda environment not found: $python"
}

& $python (Join-Path $PSScriptRoot "local.py")
