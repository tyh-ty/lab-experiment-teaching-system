$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot
$outputPath = Join-Path $workspaceRoot 'experiment-teaching-system-portable.zip'
$excludedDirectories = @(
    'node_modules',
    '.next',
    'dist',
    'output',
    '.playwright-cli',
    '.git'
)
$excludedFiles = @(
    '.local-server.log',
    '.shortcut-server.log',
    'tsconfig.tsbuildinfo'
)

function Get-RelativeArchivePath {
    param(
        [string]$BasePath,
        [string]$FullPath
    )

    $baseUri = [System.Uri]::new($BasePath.TrimEnd('\') + '\')
    $fileUri = [System.Uri]::new($FullPath)
    return [System.Uri]::UnescapeDataString(
        $baseUri.MakeRelativeUri($fileUri).ToString()
    ).Replace('\', '/')
}

if (Test-Path -LiteralPath $outputPath) {
    [System.IO.File]::Delete($outputPath)
}

$files = [System.Collections.Generic.List[System.IO.FileInfo]]::new()
$directories = [System.Collections.Generic.Stack[string]]::new()
$directories.Push($projectRoot)

while ($directories.Count -gt 0) {
    $currentDirectory = $directories.Pop()

    foreach ($directory in Get-ChildItem -LiteralPath $currentDirectory -Directory -Force) {
        if ($excludedDirectories -contains $directory.Name) {
            continue
        }
        $directories.Push($directory.FullName)
    }

    foreach ($file in Get-ChildItem -LiteralPath $currentDirectory -File -Force) {
        if ($excludedFiles -contains $file.Name) {
            continue
        }
        if ($file.Extension -eq '.log') {
            continue
        }
        if ($file.Name -like '.env*' -and $file.Name -ne '.env.example') {
            continue
        }
        $files.Add($file)
    }
}

$archive = [System.IO.Compression.ZipFile]::Open(
    $outputPath,
    [System.IO.Compression.ZipArchiveMode]::Create
)

try {
    foreach ($file in $files) {
        $entryName = Get-RelativeArchivePath -BasePath $projectRoot -FullPath $file.FullName
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive,
            $file.FullName,
            $entryName,
            [System.IO.Compression.CompressionLevel]::Optimal
        ) | Out-Null
    }
} finally {
    $archive.Dispose()
}

$verificationArchive = [System.IO.Compression.ZipFile]::OpenRead($outputPath)
try {
    if ($verificationArchive.Entries.Count -eq 0) {
        throw 'The generated archive contains no files.'
    }
    $entryCount = $verificationArchive.Entries.Count
} finally {
    $verificationArchive.Dispose()
}

Write-Host "Portable package created with $entryCount files:`n$outputPath"
