@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
python -m unittest -v || exit /b 1
python validate_months.py --workers 4 || exit /b 1
python audit_results.py || exit /b 1
echo Completed. Run start_dashboard.bat to explore the results.
