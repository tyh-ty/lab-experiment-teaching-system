$ErrorActionPreference = 'Stop'

$port = 5000
$url = "http://localhost:$port"
$projectRoot = Split-Path -Parent $PSScriptRoot
$serverScript = Join-Path $PSScriptRoot 'run-local-server.ps1'
$logPath = Join-Path $projectRoot '.local-server.log'

function Test-LocalPort {
    param([int]$Port)

    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $connection = $client.ConnectAsync('127.0.0.1', $Port)
        if (-not $connection.Wait(300)) {
            return $false
        }
        return $client.Connected
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Add-Type -AssemblyName PresentationFramework
    [System.Windows.MessageBox]::Show(
        "Node.js is required.`nInstall Node.js 20 LTS or newer, then run this launcher again.`n`nhttps://nodejs.org/",
        'Node.js Required',
        'OK',
        'Warning'
    ) | Out-Null
    exit 1
}

if (-not (Test-LocalPort -Port $port)) {
    $powershell = (Get-Process -Id $PID).Path
    $serverProcess = Start-Process `
        -FilePath $powershell `
        -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $serverScript) `
        -WorkingDirectory $projectRoot `
        -WindowStyle Hidden `
        -PassThru

    $deadline = (Get-Date).AddMinutes(10)
    while ((Get-Date) -lt $deadline) {
        if (Test-LocalPort -Port $port) {
            break
        }
        if ($serverProcess.HasExited) {
            break
        }
        Start-Sleep -Milliseconds 500
    }
}

if (Test-LocalPort -Port $port) {
    Start-Process $url
    exit 0
}

Add-Type -AssemblyName PresentationFramework
[System.Windows.MessageBox]::Show(
    "The system could not start. See the log file:`n$logPath",
    'Startup Failed',
    'OK',
    'Error'
) | Out-Null
exit 1
