@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "ANALYZER=%SCRIPT_DIR%analyze_step_features.py"
for %%I in ("%SCRIPT_DIR%..") do set "INPUT_DIR=%%~fI"
set "OUTPUT_DIR=%SCRIPT_DIR%results"

if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

set "PYTHON_EXE="
if exist "C:\Program Files\FreeCAD 1.1\bin\python.exe" set "PYTHON_EXE=C:\Program Files\FreeCAD 1.1\bin\python.exe"
if not defined PYTHON_EXE if exist "C:\Program Files\FreeCAD 1.0\bin\python.exe" set "PYTHON_EXE=C:\Program Files\FreeCAD 1.0\bin\python.exe"
if not defined PYTHON_EXE if exist "C:\Program Files\FreeCAD 0.22\bin\python.exe" set "PYTHON_EXE=C:\Program Files\FreeCAD 0.22\bin\python.exe"
if not defined PYTHON_EXE if exist "C:\Program Files\FreeCAD 0.21\bin\python.exe" set "PYTHON_EXE=C:\Program Files\FreeCAD 0.21\bin\python.exe"
if not defined PYTHON_EXE if exist "%LOCALAPPDATA%\Programs\FreeCAD 1.1\bin\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\Programs\FreeCAD 1.1\bin\python.exe"
if not defined PYTHON_EXE if exist "%LOCALAPPDATA%\Programs\FreeCAD 1.0\bin\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\Programs\FreeCAD 1.0\bin\python.exe"

if defined PYTHON_EXE (
    echo Using FreeCAD Python: %PYTHON_EXE%
    "%PYTHON_EXE%" "%ANALYZER%" --input "%INPUT_DIR%" --output "%OUTPUT_DIR%" %*
    exit /b %ERRORLEVEL%
)

echo FreeCAD Python not found. This analyzer is FreeCAD-only.
exit /b 1
