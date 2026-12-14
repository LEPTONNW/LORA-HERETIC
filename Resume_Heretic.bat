@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || goto :fail
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%~dp0src"
set "ATEN_CPU_CAPABILITY=avx2"
set "MKL_ENABLE_INSTRUCTIONS=AVX2"
set "HERETIC_DENSE_FP32_CACHE_GIB=7"
set "HF_HOME=%CD%\cache"
set "MODEL=%CD%\models"
set "CHECKPOINTS=%CD%\checkpoints"
set "PY=%CD%\.venv\Scripts\python.exe"
if exist "%CD%\config.toml" set "HERETIC_CONFIG_FILE=%CD%\config.toml"

if not exist "%PY%" goto :missing
if not exist "%MODEL%\config.json" goto :missing

rem Use the same model ID and journal naming convention as Heretic.
rem Refuse to start a fresh run if the expected checkpoint is absent.
"%PY%" -c "import sys; from pathlib import Path; p=Path(sys.argv[2])/(''.join(c if c.isalnum() or c in '_-' else '--' for c in sys.argv[1])+'.jsonl'); print('Checkpoint:',p); sys.exit(0 if p.is_file() and p.stat().st_size>0 else 1)" "%MODEL%" "%CHECKPOINTS%"
if errorlevel 1 goto :no_checkpoint
call "%~dp0Select_Heretic_RTX.cmd" || exit /b 1

rem Preserve the original study settings, including batch size and device map.
rem Do not set CPU-only or GPU-only overrides. Never request restart.
echo Resuming existing Heretic study...
"%PY%" -c "import sys; from heretic.main import main; sys.exit(main())" --model "%MODEL%" --study-checkpoint-dir "%CHECKPOINTS%" --checkpoint-action continue
set "RC=%ERRORLEVEL%"
echo.
echo Heretic exited with code %RC%.
pause
exit /b %RC%

:missing
echo ERROR: Missing Python environment or models\config.json.
echo Put this BAT in the existing Heretic folder.
goto :fail

:no_checkpoint
echo ERROR: Matching checkpoint was not found or could not be checked.
echo No new run was started. Check the original model path and checkpoint directory.
goto :fail

:fail
pause
exit /b 1
