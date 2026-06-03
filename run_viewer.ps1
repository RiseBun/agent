$ErrorActionPreference = "Stop"

$python = Join-Path $PSScriptRoot ".conda-env\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Project conda environment not found: $python"
}

Write-Host ""
Write-Host "Trace viewer (read-only) starting at http://127.0.0.1:8770/" -ForegroundColor Green
Write-Host "Browses all historical runs in .runs/ - does NOT need pc_agent.local / pc_agent.cloud running." -ForegroundColor DarkGray
Write-Host "Ctrl+C to stop." -ForegroundColor DarkGray
Write-Host ""

& $python -m pc_agent.trace serve
