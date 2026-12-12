$projectPython = Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) { throw 'Projekt-venv fehlt. Siehe migration/README.md.' }
& $projectPython -m mesh_parameter_ml.cli @args
exit $LASTEXITCODE
