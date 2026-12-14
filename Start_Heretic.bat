@echo off
setlocal
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONPATH=%~dp0src"
set "ATEN_CPU_CAPABILITY=avx2"
set "MKL_ENABLE_INSTRUCTIONS=AVX2"
set "HERETIC_DENSE_FP32_CACHE_GIB=7"
set "HF_HOME=%~dp0cache"
set "HERETIC_CONFIG_FILE=%~dp0config.toml"
set HERETIC_DTYPES=["bfloat16"]
set "HERETIC_QUANTIZATION=none"
set "HERETIC_DEVICE_MAP=gemma4-cpu-gpu"
set "HERETIC_OFFLOAD_OUTPUTS_TO_CPU=true"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Python executable not found in .venv.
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
".venv\Scripts\python.exe" -c "import sys; from heretic.main import main; sys.exit(main())" --model "%~dp0models"
set "RESULT=%ERRORLEVEL%"
echo.
echo Heretic exit code: %RESULT%
pause
exit /b %RESULT%
