@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "PYTHONPATH=%CD%\src"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HOME=%CD%\cache"
set "PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False"
set "HERETIC_CONFIG_FILE=%CD%\config.layerwise.toml"
set "HERETIC_DEVICE_MAP=layer-stream"
set "GGML_CUDA_MMQ_PREC=q8"
set HERETIC_DTYPES=["bfloat16"]
set "HERETIC_QUANTIZATION=none"
set "PY=%CD%\.venv\Scripts\python.exe"
set "MODEL=%CD%\models"
set "JOURNAL=%CD%\checkpoints_layerwise\staged"
set "ACTION="
if not exist "%PY%" goto :missing
if not exist "%MODEL%\config.json" goto :missing
if not exist "%HERETIC_CONFIG_FILE%" goto :missing
call "%~dp0Select_Heretic_RTX.cmd" || exit /b 1
if /i "%~1"=="tui" goto :tui
if /i "%~1"=="resume" (
    "%PY%" -c "import sys; from heretic.project_paths import active_journal; p=active_journal(); print('Checkpoint:',p); sys.exit(0 if p.is_file() and p.stat().st_size>0 else 1)"
    if errorlevel 1 goto :no_checkpoint
    set "ACTION=--checkpoint-action continue"
)
echo Q8 / NVFP4 / Q6 / Q4 / BF16 for evaluation and export. BF16 layer search and KL.
"%PY%" -c "import sys; from heretic.main import main; sys.exit(main())" --model "%MODEL%" --study-checkpoint-dir "%JOURNAL%" %ACTION%
set "RC=%ERRORLEVEL%"
echo Heretic layerwise exit code: %RC%
pause
exit /b %RC%

:tui
where.exe node.exe >nul 2>nul
if errorlevel 1 goto :classic
if not exist "%CD%\ink-ui\node_modules\ink\package.json" (
    call npm.cmd ci --prefix "%CD%\ink-ui" --ignore-scripts --no-fund --no-audit
    if errorlevel 1 goto :classic
)
set "NO_COLOR="
set "FORCE_COLOR=3"
node.exe "%CD%\ink-ui\app.mjs" %2
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%

:classic
echo Ink dependencies unavailable. Opening the previous console interface.
"%PY%" -m heretic.tui %2
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%

:missing
echo Missing local environment, models\config.json or config.layerwise.toml.
pause
exit /b 1

:no_checkpoint
echo No layerwise study journal. Use Start_Heretic_Layerwise.bat to choose a format.
pause
exit /b 1
