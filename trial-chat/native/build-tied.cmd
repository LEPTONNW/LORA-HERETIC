@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0..\.." || exit /b 1
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" "trial-chat\native\prepare_tied.py" || exit /b 1
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 || exit /b 1
set "PATH=%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cd /d "%~dp0..\build\tied-native" || exit /b 1
cmake -G Ninja -S src -B out -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF || exit /b 1
cmake --build out --target llama --parallel 8 || exit /b 1
if not exist "%~dp0bin" mkdir "%~dp0bin"
copy /y "out\bin\llama.dll" "%~dp0bin\llama-tied.dll" >nul || exit /b 1
set "TIED_DLL=%~dp0bin\llama-tied.dll"
powershell.exe -NoProfile -Command "(Get-FileHash -LiteralPath $env:TIED_DLL).Hash | Set-Content -LiteralPath ([IO.Path]::ChangeExtension($env:TIED_DLL,'sha256')) -Encoding Ascii" || exit /b 1
