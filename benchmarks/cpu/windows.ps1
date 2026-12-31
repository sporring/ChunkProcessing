$ErrorActionPreference = 'Stop'
$driver = Join-Path $PSScriptRoot 'probe.py'
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 -B $driver @args
} else {
    & python -B $driver @args
}
exit $LASTEXITCODE
