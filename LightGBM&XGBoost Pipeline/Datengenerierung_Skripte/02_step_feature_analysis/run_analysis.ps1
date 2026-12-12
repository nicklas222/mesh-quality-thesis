param(
    [string]$InputPath = "",
    [string]$OutputPath = "",
    [switch]$Recursive,
    [switch]$JsonPerFile
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Analyzer = Join-Path $ScriptDir "analyze_step_features.py"

if (-not (Test-Path -LiteralPath $Analyzer)) {
    throw "Analyzer not found: $Analyzer"
}

if ([string]::IsNullOrWhiteSpace($InputPath)) {
    $InputPath = Split-Path -Parent $ScriptDir
}

if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $OutputPath = Join-Path $ScriptDir "results"
}

$InputPath = (Resolve-Path -LiteralPath $InputPath).Path
if (-not (Test-Path -LiteralPath $OutputPath)) {
    New-Item -ItemType Directory -Force -Path $OutputPath | Out-Null
}
$OutputPath = (Resolve-Path -LiteralPath $OutputPath).Path

$argsList = @(
    $Analyzer,
    "--input", $InputPath,
    "--output", $OutputPath
)

if ($Recursive) {
    $argsList += "--recursive"
}

if ($JsonPerFile) {
    $argsList += "--json-per-file"
}

$projectRoot = [IO.Path]::GetFullPath((Join-Path $ScriptDir '..\..\..'))
$projectConfig = Get-Content -LiteralPath (Join-Path $projectRoot 'project_paths.json') -Raw | ConvertFrom-Json
$portableFreeCadPython = Join-Path $projectRoot $projectConfig.freecad_python

$freeCadPythonCandidates = @(
    $portableFreeCadPython,
    "C:\Program Files\FreeCAD 1.1\bin\python.exe",
    "C:\Program Files\FreeCAD 1.0\bin\python.exe",
    "C:\Program Files\FreeCAD 0.22\bin\python.exe",
    "C:\Program Files\FreeCAD 0.21\bin\python.exe",
    "C:\Program Files\FreeCAD 0.20\bin\python.exe",
    "$env:LOCALAPPDATA\Programs\FreeCAD 1.1\bin\python.exe",
    "$env:LOCALAPPDATA\Programs\FreeCAD 1.0\bin\python.exe",
    "$env:LOCALAPPDATA\Programs\FreeCAD 0.21\bin\python.exe"
)

$freeCadCmdCandidates = @(
    "C:\Program Files\FreeCAD 1.1\bin\freecadcmd.exe",
    "C:\Program Files\FreeCAD 1.0\bin\freecadcmd.exe",
    "C:\Program Files\FreeCAD 0.22\bin\FreeCADCmd.exe",
    "C:\Program Files\FreeCAD 0.21\bin\FreeCADCmd.exe",
    "C:\Program Files\FreeCAD 0.20\bin\FreeCADCmd.exe",
    "$env:LOCALAPPDATA\Programs\FreeCAD 1.1\bin\freecadcmd.exe",
    "$env:LOCALAPPDATA\Programs\FreeCAD 1.0\bin\freecadcmd.exe",
    "$env:LOCALAPPDATA\Programs\FreeCAD 0.21\bin\FreeCADCmd.exe"
)

$freeCadPython = $freeCadPythonCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1

if ($freeCadPython) {
    Write-Host "Using FreeCAD Python: $freeCadPython"
    & $freeCadPython @argsList
    exit $LASTEXITCODE
}

$freeCadCmd = Get-Command FreeCADCmd,freecadcmd -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty Source

if (-not $freeCadCmd) {
    $freeCadCmd = $freeCadCmdCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}

if ($freeCadCmd) {
    Write-Host "Using FreeCAD: $freeCadCmd"
    & $freeCadCmd -c "exec(open(r'$Analyzer', encoding='utf-8').read())"
    exit $LASTEXITCODE
}

throw "FreeCAD Python/FreeCADCmd not found. The analyzer is FreeCAD-only."
