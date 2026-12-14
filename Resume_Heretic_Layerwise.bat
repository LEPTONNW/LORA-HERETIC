@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "%~dp0Start_Heretic_Layerwise.bat" resume
exit /b %ERRORLEVEL%
