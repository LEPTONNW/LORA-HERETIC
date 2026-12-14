@echo off
rem Called from the project root after setting PYTHONPATH. Keep device choice
rem local to the calling launcher. Never fall back to all CUDA devices.
set "HERETIC_RTX_UUID="
set "HERETIC_RTX_NAME="
for /f "tokens=1,2 delims=|" %%G in ('.venv\Scripts\python.exe -m heretic.trial_runtime --batch') do (
    set "HERETIC_RTX_UUID=%%G"
    set "HERETIC_RTX_NAME=%%H"
)
if not defined HERETIC_RTX_UUID (
    echo ERROR: No supported NVIDIA RTX device was detected. Check the NVIDIA driver.
    exit /b 1
)
set "CUDA_VISIBLE_DEVICES=%HERETIC_RTX_UUID%"
set "HERETIC_AUTO_CUDA=1"
exit /b 0
