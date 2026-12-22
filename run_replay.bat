@echo off
setlocal
cd /d "%~dp0" || exit /b 1

python storage_lp_24h.py || exit /b 1
python compare_lp_milp_24h.py || exit /b 1
python compare_demand_24h.py || exit /b 1
python forecast_demo.py || exit /b 1
python simulate_month.py || exit /b 1
python analyze_month.py || exit /b 1
python benchmark_month.py || exit /b 1
python calibrate_uncertainty.py || exit /b 1
python simulate_stochastic.py --days 30 || exit /b 1

echo Replay complete. Results are in the results folder.
exit /b 0