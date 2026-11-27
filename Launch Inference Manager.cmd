@echo off
where py >nul 2>nul
if errorlevel 1 goto python
py -3 "%~dp0inference-manager.py"
goto done
:python
python "%~dp0inference-manager.py"
:done
if errorlevel 1 pause
