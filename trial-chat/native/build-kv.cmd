@echo off
setlocal
cd /d "%~dp0..\.."
set "PATCH="
if /i "%~1"=="iq-fp4" set "PATCH=--iq-fp4"
if /i "%~1"=="nvfp4-modes" set "PATCH=--nvfp4-modes"
if /i "%~1"=="nvfp4-modes-legacy" set "PATCH=--nvfp4-modes"
".venv\Scripts\python.exe" "trial-chat\native\prepare_kv.py" %PATCH% || exit /b 1
set "VSROOT="
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT exit /b 1
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.44 || exit /b 1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "PATH=%CUDA_PATH%\bin;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cd /d "%~dp0..\build\kv-native"
set "OUT=out"
set "ARCH=120a-real"
set "MODULE=ggml-cuda-kv.dll"
if /i "%~1"=="iq-fp4" set "MODULE=ggml-cuda-iq-fp4.dll"
if /i "%~1"=="nvfp4-modes" set "MODULE=ggml-cuda-nvfp4.dll"
if /i "%~1"=="nvfp4-modes-legacy" (
  set "OUT=out-legacy"
  set "ARCH=75-virtual;80-virtual;89-virtual"
  set "MODULE=ggml-cuda-nvfp4-legacy.dll"
)
if /i "%~1"=="legacy" (
  set "OUT=out-legacy"
  set "ARCH=75-virtual;80-virtual;89-virtual"
  set "MODULE=ggml-cuda-kv-legacy.dll"
)
cmake -G Ninja -S src -B %OUT% -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON "-DCMAKE_CUDA_ARCHITECTURES=%ARCH%" -DGGML_CUDA_FA_QUANTS=f16-f16 -DGGML_CUDA_COMPRESSION_MODE=none -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF || exit /b 1
cmake --build %OUT% --target ggml-cuda --parallel 6 || exit /b 1
if not exist "%~dp0bin" mkdir "%~dp0bin"
copy /y "%OUT%\bin\ggml-cuda.dll" "%~dp0bin\%MODULE%" >nul || exit /b 1
