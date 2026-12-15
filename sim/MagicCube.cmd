@echo off
"%~dp0..\.venv\Scripts\python.exe" "%~dp0replay_xtac.py" --task magiccube --viewer
if errorlevel 1 pause
