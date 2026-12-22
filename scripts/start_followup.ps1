param(
    [Parameter(Mandatory = $true)][string]$SourceRevision,
    [Parameter(Mandatory = $true)][string]$CodeSha256
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot
$LogDirectory = Join-Path $ProjectRoot 'artifacts/followup_2026-12-09'
New-Item -ItemType Directory -Force -Path $LogDirectory | Out-Null
$env:NAIL_REQUIRE_CUDA = '1'
$Process = Start-Process -FilePath "$ProjectRoot/.venv/Scripts/python.exe" `
    -ArgumentList @('-u', 'scripts/queue_followup_study.py', '--source-revision', $SourceRevision,
        '--expect-code-sha256', $CodeSha256) `
    -WorkingDirectory $ProjectRoot -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput (Join-Path $LogDirectory 'queue-launch.log') `
    -RedirectStandardError (Join-Path $LogDirectory 'queue-launch.err.log')
exit $Process.ExitCode
