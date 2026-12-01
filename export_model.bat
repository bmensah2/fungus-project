@echo off
rem Copies a trained run into the Fungus App Models folder:  export_model.bat "<run folder>" "<Models folder>" [name]
cd /d "%~dp0"
if not exist "funlab\Scripts\python.exe" (
    echo The environment is not set up yet - run setup_env.bat first.
    exit /b 1
)
"funlab\Scripts\python.exe" export_model.py %*
