@echo off
rem Creates the project's own virtual environment (funlab) so nothing here touches HSLab's packages.
rem   setup_env.bat          -> PyTorch for CPU (works everywhere)
rem   setup_env.bat gpu      -> PyTorch for an NVIDIA GPU (CUDA 12.4 build)
setlocal
cd /d "%~dp0"
set MODE=%1
if "%MODE%"=="" set MODE=cpu

py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" 2>nul
if errorlevel 1 (
    echo Python 3.10 or newer was not found by the "py" launcher. Install it from python.org and run this again.
    exit /b 1
)

if not exist "funlab\Scripts\python.exe" (
    echo Creating funlab ...
    py -3 -m venv funlab || exit /b 1
)
set PY=funlab\Scripts\python.exe

%PY% -m pip install --upgrade pip setuptools wheel || exit /b 1
%PY% -m pip install -r requirements.txt || exit /b 1

if /i "%MODE%"=="gpu" (
    %PY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 || exit /b 1
) else (
    %PY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || exit /b 1
)

rem sam2 builds against the torch that is already installed; the optional CUDA extension is skipped
set SAM2_BUILD_CUDA=0
%PY% -m pip install --no-build-isolation sam2 || exit /b 1

echo.
%PY% -c "import PyQt5, cv2, numpy, torch, sam2; print('OK  torch', torch.__version__, ' CUDA available:', torch.cuda.is_available())" || exit /b 1
echo.
echo Done. Start the app with run_fungus.bat
