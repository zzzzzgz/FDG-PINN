$ErrorActionPreference = 'Stop'
$log = Join-Path $PSScriptRoot 'revised_plan.log'
try {
    while ((Get-ScheduledTask -TaskName 'FDG-PINN-LossWeightingAblation').State -in 'Running','Queued') {
        Start-Sleep -Seconds 15
    }
    "Resuming revised seed plan: $(Get-Date -Format o)" | Out-File -LiteralPath $log
    $python = 'F:\Anaconda\envs\PINN\python.exe'
    & $python -u (Join-Path $PSScriptRoot 'run_comparison.py') *>> $log
    exit $LASTEXITCODE
} catch {
    $_ | Out-File -LiteralPath $log -Append
    exit 1
}
