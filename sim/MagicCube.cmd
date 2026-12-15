@echo off
set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0replay_xtac.py" --task magiccube --viewer
if errorlevel 1 pause
