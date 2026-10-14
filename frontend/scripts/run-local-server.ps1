$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$logPath = Join-Path $projectRoot '.local-server.log'
$tsxCommand = Join-Path $projectRoot 'node_modules\.bin\tsx.CMD'

Set-Location -LiteralPath $projectRoot
Add-Content -LiteralPath $logPath -Value "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Starting local server"

try {
    if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
        throw 'Node.js is not installed. Install Node.js 20 LTS or newer first.'
    }

    if (-not (Test-Path -LiteralPath $tsxCommand)) {
        Add-Content -LiteralPath $logPath -Value 'Installing project dependencies...'

        $ErrorActionPreference = 'Continue'
        if (Get-Command corepack -ErrorAction SilentlyContinue) {
            & corepack pnpm install --frozen-lockfile *>> $logPath
        } elseif (Get-Command npx -ErrorAction SilentlyContinue) {
            & npx --yes pnpm@9.0.0 install --frozen-lockfile *>> $logPath
        } else {
            $ErrorActionPreference = 'Stop'
            throw 'Neither Corepack nor npx is available to install dependencies.'
        }
        $installExitCode = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'

        if ($installExitCode -ne 0) {
            throw "Dependency installation failed with exit code $installExitCode."
        }
    }

    if (-not (Test-Path -LiteralPath $tsxCommand)) {
        throw 'The local tsx executable is unavailable after dependency installation.'
    }

    $env:PORT = '5000'
    $env:HOSTNAME = 'localhost'
    $env:COZE_PROJECT_ENV = 'DEV'
    $env:NEXT_TELEMETRY_DISABLED = '1'

    Add-Content -LiteralPath $logPath -Value 'Starting the web server at http://localhost:5000 ...'
    $ErrorActionPreference = 'Continue'
    & $tsxCommand src/server.ts *>> $logPath
    $serverExitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($serverExitCode -ne 0) {
        throw "Web server exited with code $serverExitCode."
    }
} catch {
    Add-Content -LiteralPath $logPath -Value "ERROR: $($_.Exception.Message)"
    exit 1
}
