@echo off
"%~dp0..\..\.venv\Scripts\python.exe" -m mesh_parameter_ml.cli %*
exit /b %errorlevel%
