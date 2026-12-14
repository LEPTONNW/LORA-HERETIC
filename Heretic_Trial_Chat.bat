@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0trial-chat\start.ps1"
if errorlevel 1 (
    pause
    exit /b 1
)
exit /b 0
