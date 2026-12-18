param([string]$Python = '', [string]$Output = '')
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $workspacePath = Split-Path -Parent $PSScriptRoot
    $localPython = Join-Path $workspacePath '.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $localPython) { $Python = $localPython }
    else { $Python = (Get-Command python -ErrorAction Stop).Source }
}
$runArgs = @((Join-Path $PSScriptRoot 'run_experiments.py'), '--config', (Join-Path $PSScriptRoot 'config.json'))
if ($Output) { $runArgs += @('--out', $Output) }
& $Python @runArgs
if ($LASTEXITCODE -ne 0) { throw "Experiment runner failed with exit code $LASTEXITCODE" }
