@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if /i "%CONDA_DEFAULT_ENV%"=="storage-lab" goto ready
if exist "D:\ProgramData\anaconda3\condabin\conda.bat" (
    call "D:\ProgramData\anaconda3\condabin\conda.bat" activate storage-lab
) else (
    call conda activate storage-lab
)
if errorlevel 1 (
    echo Activate storage-lab in Anaconda Prompt first.
    pause
    exit /b 1
)
:ready
python -m streamlit run dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false
