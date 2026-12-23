from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from compare_demand_24h import (
    DEMAND_RATE_YUAN_PER_MW,
    DEGRADATION_RATE_YUAN_PER_MWH,
)
from storage_lp_24h import CAPACITY, POWER, DT, TOL, build_model


ROOT = Path(__file__).resolve().parent


def solve_dispatch(load_mw, price, initial_mwh, historical_peak_mw,
                   terminal_mwh=None, *, peak_margin_mw=0.0):
    if not np.isfinite(peak_margin_mw) or peak_margin_mw < 0:
        raise ValueError("需量裕度必须为非负有限值")
    load_mw = np.asarray(load_mw, dtype=float)
    price = np.asarray(price, dtype=float)
    n = len(load_mw)

    cost, A_eq, b_eq, bounds, _, _, _ = build_model(
        "储能调度", load_mw, price, CAPACITY, POWER, initial_mwh / CAPACITY
    )
    if terminal_mwh is None:
        A_eq, b_eq = A_eq[:-1], b_eq[:-1]
    else:
        b_eq[-1] = terminal_mwh

    cost[n:3 * n] = DEGRADATION_RATE_YUAN_PER_MWH * DT
    cost = np.r_[cost, np.zeros(n), DEMAND_RATE_YUAN_PER_MW]
    A_eq = np.pad(A_eq, ((0, 0), (0, n + 1)))
    bounds = bounds + [(0, 1)] * n + [(historical_peak_mw, None)]

    peak_idx = 5 * n
    A_ub = np.zeros((3 * n, 5 * n + 1))
    b_ub = np.zeros(3 * n)

    for t in range(n):
        mode_idx = 4 * n + t
        A_ub[2 * t, n + t] = 1.0
        A_ub[2 * t, mode_idx] = -POWER
        A_ub[2 * t + 1, 2 * n + t] = 1.0
        A_ub[2 * t + 1, mode_idx] = POWER
        b_ub[2 * t + 1] = POWER

        A_ub[2 * n + t, t] = 1.0
        A_ub[2 * n + t, peak_idx] = -1.0
        # 预测购电 + 裕度 <= 计费峰值。历史峰值和功率平衡使用原值。
        b_ub[2 * n + t] = -peak_margin_mw

    result = linprog(
        cost, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub,
        bounds=bounds, integrality=[0] * (4 * n) + [1] * n + [0],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)

    grid, charge, discharge, energy = np.split(result.x[:4 * n], 4)
    assert np.max(np.abs(A_eq @ result.x - b_eq)) <= TOL
    assert not np.any((charge > TOL) & (discharge > TOL))

    return pd.DataFrame({
        "planned_grid_mw": grid,
        "charge_mw": charge,
        "discharge_mw": discharge,
        "energy_end_mwh": energy,
    })


def main():
    issued_at = pd.Timestamp("2025-04-01 00:00")
    forecasts = pd.read_csv(
        ROOT / "results" / "forecast" / "april_forecasts.csv",
        parse_dates=["issued_at", "target_at"],
    )
    tariff = pd.read_csv(
        ROOT / "data" / "demo_hourly.csv",
        usecols=["timestamp", "energy_price_yuan_per_mwh"],
        parse_dates=["timestamp"],
    ).set_index("timestamp")

    day = forecasts.loc[forecasts["issued_at"] == issued_at].sort_values("target_at")
    day = day.reset_index(drop=True)
    assert len(day) == 24
    assert day["target_at"].tolist() == list(pd.date_range(issued_at, periods=24, freq="h"))

    price = tariff.loc[day["target_at"], "energy_price_yuan_per_mwh"].to_numpy()
    dispatch = solve_dispatch(
        day["forecast_mw"], price,
        initial_mwh=1.0, historical_peak_mw=0.0, terminal_mwh=1.0,
    )

    plan = pd.concat([day[["target_at", "forecast_mw"]], dispatch], axis=1)
    plan["energy_price_yuan_per_mwh"] = price
    out = ROOT / "results" / "day_ahead_2025-04-01.csv"
    plan.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"计划小时数：{len(plan)}")
    print(f"预测负荷峰值：{plan['forecast_mw'].max():.4f} MW")
    print(f"计划购电峰值：{plan['planned_grid_mw'].max():.4f} MW")
    print(f"计划期末电量：{plan['energy_end_mwh'].iloc[-1]:.4f} MWh")
    print(f"计划文件：{out}")


if __name__ == "__main__":
    main()
