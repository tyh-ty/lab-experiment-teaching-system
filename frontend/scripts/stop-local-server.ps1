$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$listeners = Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue
$stopped = $false

foreach ($listener in $listeners) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener.OwningProcess)"
    if ($process.CommandLine -and $process.CommandLine.Contains($projectRoot)) {
        Stop-Process -Id $listener.OwningProcess -Force
        $stopped = $true
    }
}

if ($stopped) {
    Write-Host 'System server stopped.'
} else {
    Write-Host 'No project server is listening on port 5000.'
}
