@echo off
rem Starts the Fungus App (measures fungus area with a trained model) with the project's own environment.
cd /d "%~dp0"
if not exist "funlab\Scripts\python.exe" (
    echo The environment is not set up yet - run setup_env.bat first.
    exit /b 1
)
"funlab\Scripts\python.exe" -m apps.fungus_app %*
