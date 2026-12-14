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
if not exist "%MODEL%\" mkdir "%MODEL%"
if not exist "%CD%\output\" mkdir "%CD%\output"
if not exist "%CD%\output\" echo [!] Cannot create "output". Check write access before exporting.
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
rem Show every missing prerequisite, including on a machine with no Python yet.
set "PREVIOUS_CP="
for /f "tokens=2 delims=:" %%P in ('chcp') do set "PREVIOUS_CP=%%P"
chcp 65001 >nul
echo(
echo   LORA HERETIC    /    First run setup    /    첫 실행 준비
echo   "%CD%"
echo(
if not exist "%PY%" (
    echo [!] .venv\Scripts\python.exe
    echo     Create the environment in this folder using PowerShell.
    echo     이 폴더에서 PowerShell을 열고 가상환경을 만드세요.
    echo     py -3.11 -m venv .venv
    echo     Install CUDA PyTorch and dependencies as shown in README.md.
    echo     docs\setup-windows.md 1단계에 따라 CUDA용 PyTorch와 의존성을 설치하세요.
    echo(
)
if not exist "%HERETIC_CONFIG_FILE%" (
    echo [!] config.layerwise.toml
    echo     Restore this file from the same release next to Heretic_TUI.bat.
    echo     같은 버전의 저장소에서 이 파일을 받아 Heretic_TUI.bat 옆에 두세요.
    echo(
)
if not exist "%CD%\prompts\combined_refusal_test.txt" (
    echo [!] prompts\combined_refusal_test.txt
    echo     After installation, prepare the prompts and tools.
    echo     의존성 설치 후 아래 명령으로 평가 문항과 도구를 준비하세요.
    echo     .\.venv\Scripts\python.exe .\prepare_windows.py
    echo(
)
if not exist "%MODEL%\config.json" (
    echo [!] models\config.json
    echo     Put the original Gemma 4 31B IT BF16 files directly in the models folder.
    echo     원본 BF16 가중치, 설정, 토크나이저를 models 폴더 바로 아래에 넣으세요.
    echo     https://huggingface.co/google/gemma-4-31B-it
    echo     "%MODEL%\config.json"
    echo(
)
echo   Keep output\ for saved models.    output 폴더는 결과물 저장용입니다.
echo   EN  README.md  /  Quick start      KO  docs\setup-windows.md
echo   After setup, reopen Heretic_TUI.bat.    준비 후 Heretic_TUI.bat을 다시 여세요.
echo(
if defined PREVIOUS_CP chcp %PREVIOUS_CP% >nul
pause
exit /b 1

:no_checkpoint
echo No layerwise study journal. Use Start_Heretic_Layerwise.bat to choose a format.
pause
exit /b 1
