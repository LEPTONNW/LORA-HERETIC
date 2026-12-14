@echo off
setlocal
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONPATH=%~dp0src"
set "HF_HOME=%~dp0cache"
set "HERETIC_CONFIG_FILE=%~dp0config.toml"
set HERETIC_DTYPES=["bfloat16"]
set "HERETIC_QUANTIZATION=none"
set "HERETIC_DEVICE_MAP=gemma4-cpu-gpu"
set "HERETIC_OFFLOAD_OUTPUTS_TO_CPU=true"

:: === Export settings ===
:: Skip the "What do you want to do?" menu -> go straight to Save.
set "HERETIC_MODEL_ACTION=save"
:: Merge the LoRA into the base model and export the full model (safetensors).
set "HERETIC_EXPORT_STRATEGY=merge"
:: Output folder for the merged safetensors model.
set "HERETIC_SAVE_DIRECTORY=%~dp0output\decensored-model"

if not exist ".venv\Scripts\heretic.exe" (
    echo ERROR: Heretic executable not found in .venv.
    pause
    exit /b 1
)
if not exist "models\config.json" (
    echo ERROR: models\config.json not found.
    pause
    exit /b 1
)
if not exist "config.toml" (
    echo ERROR: config.toml not found.
    pause
    exit /b 1
)
call "%~dp0Select_Heretic_RTX.cmd" || exit /b 1
".venv\Scripts\python.exe" -c "import sys; from heretic.project_paths import CHECKPOINTS, MODEL, old_filename; p=CHECKPOINTS / old_filename(str(MODEL)); sys.exit(0 if p.is_file() and p.stat().st_size else 1)"
if errorlevel 1 (
    echo Missing matching legacy checkpoint.
    exit /b 1
)
echo.
echo === Converting: applying ARA trial and exporting merged safetensors ===
echo     Trial:         interactive (you pick from the Pareto front)
echo     Export:        merge (LoRA merged into base model)
echo     Output:        %HERETIC_SAVE_DIRECTORY%
echo.

".venv\Scripts\heretic.exe" --model "%~dp0models"
set "RESULT=%ERRORLEVEL%"
echo.
echo Heretic exit code: %RESULT%
if "%RESULT%"=="0" (
    echo.
    echo === Export complete ===
    echo Merged model saved to: %HERETIC_SAVE_DIRECTORY%
) else (
    echo.
    echo === Export FAILED (exit code %RESULT%) ===
)
pause
exit /b %RESULT%