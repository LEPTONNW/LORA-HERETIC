@echo off
setlocal EnableExtensions DisableDelayedExpansion
if /i "%~1"=="--start-nvfp4" goto :startnew
if /i "%~1"=="--resume" goto :resume
call "%~dp0Start_Heretic_Layerwise.bat" tui
exit /b %ERRORLEVEL%
:startnew
call "%~dp0Start_Heretic_Layerwise.bat" tui --start-nvfp4
exit /b %ERRORLEVEL%
:resume
call "%~dp0Start_Heretic_Layerwise.bat" tui --resume
exit /b %ERRORLEVEL%
