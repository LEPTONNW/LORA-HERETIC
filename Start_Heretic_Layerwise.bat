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
if not exist "%HERETIC_CONFIG_FILE%" goto :missing
if /i "%~1"=="tui" goto :first_run
if not exist "%PY%" goto :missing
if not exist "%MODEL%\config.json" goto :missing

:select_gpu
call "%~dp0Select_Heretic_RTX.cmd" || goto :failed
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

:first_run
set "PREVIOUS_CP="
for /f "tokens=2 delims=:" %%P in ('chcp') do set "PREVIOUS_CP=%%P"
chcp 65001 >nul
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "PROBE=import sys; sys.exit(0 if sys.implementation.name=='cpython' and sys.version_info[:2]==(3,11) and sys.maxsize.bit_length()==63 else 1)"
set "BASE_PY="
if exist "%PY%" (
    "%PY%" -I -S -c "%PROBE%" >nul 2>nul
    if not errorlevel 1 set "BASE_PY=%PY%"
)
if defined BASE_PY goto :prepare
where.exe py.exe >nul 2>nul
if not errorlevel 1 (
    py.exe -3.11 -I -S -c "%PROBE%" >nul 2>nul
    if not errorlevel 1 goto :prepare_launcher
)
for %%P in ("%LocalAppData%\Programs\Python\Python311\python.exe" "%ProgramFiles%\Python311\python.exe") do (
    if not defined BASE_PY if exist "%%~P" (
        "%%~P" -I -S -c "%PROBE%" >nul 2>nul
        if not errorlevel 1 set "BASE_PY=%%~P"
    )
)
if defined BASE_PY goto :prepare
for /f "delims=" %%P in ('where.exe python.exe python3.exe 2^>nul ^| findstr.exe /i /v /l /c:"\Microsoft\WindowsApps\python"') do (
    if not defined BASE_PY (
        "%%P" -I -S -c "%PROBE%" >nul 2>nul
        if not errorlevel 1 set "BASE_PY=%%P"
    )
)
if defined BASE_PY goto :prepare
echo(
echo [!] Python 3.11 x64 is required. Install it and reopen Heretic_TUI.bat.
echo     Python 3.11 64비트를 찾지 못했습니다. Python을 설치한 뒤 Heretic_TUI.bat을 다시 여세요.
echo     https://www.python.org/downloads/windows/
echo(
goto :setup_pause

:prepare_launcher
py.exe -3.11 -I -S -X utf8 -u "%CD%\prepare_windows.py" --startup
if not "%ERRORLEVEL%"=="0" goto :setup_failed
goto :prepared

:prepare
"%BASE_PY%" -I -S -X utf8 -u "%CD%\prepare_windows.py" --startup
if not "%ERRORLEVEL%"=="0" goto :setup_failed

:prepared
if defined PREVIOUS_CP chcp %PREVIOUS_CP% >nul
goto :select_gpu

:setup_failed
echo [!] Setup failed. Check the error above and reopen Heretic_TUI.bat to retry.
echo     설치를 완료하지 못했습니다. 위 오류를 확인한 뒤 다시 실행하세요.
goto :setup_pause

:tui
where.exe node.exe >nul 2>nul
if errorlevel 1 goto :classic
node.exe -e "process.exit(Number(process.versions.node.split('.')[0]) >= 22 ? 0 : 1)" >nul 2>nul
if errorlevel 1 goto :classic
if not exist "%CD%\ink-ui\node_modules\ink\package.json" (
    if exist "%CD%\ink-ui\node_modules\" goto :classic
    call npm.cmd ci --prefix "%CD%\ink-ui" --ignore-scripts --no-fund --no-audit
    if errorlevel 1 goto :classic
)
set "NO_COLOR="
set "FORCE_COLOR=3"
node.exe "%CD%\ink-ui\app.mjs" %2
set "RC=%ERRORLEVEL%"
goto :tui_exit

:classic
echo Ink requires Node.js 22+ and the bundled packages. Opening the Python console.
"%PY%" -m heretic.tui %2
set "RC=%ERRORLEVEL%"

:tui_exit
if not "%RC%"=="0" (
    echo [!] LORA HERETIC TUI exited with code %RC%. Check the error above.
    pause
)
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
if not exist "%PY%" echo [!] Run Heretic_TUI.bat for automatic setup. Heretic_TUI.bat을 실행하면 가상환경을 준비합니다.
if not exist "%HERETIC_CONFIG_FILE%" (
    echo [!] config.layerwise.toml
    echo     Restore this file from the same release next to Heretic_TUI.bat.
    echo     같은 버전의 저장소에서 이 파일을 받아 Heretic_TUI.bat 옆에 두세요.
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
:setup_pause
rem Changing the console code page can clear the visible error. Wait first.
pause
if defined PREVIOUS_CP chcp %PREVIOUS_CP% >nul
exit /b 1

:failed
pause
exit /b 1

:no_checkpoint
echo No layerwise study journal. Use Start_Heretic_Layerwise.bat to choose a format.
pause
exit /b 1
