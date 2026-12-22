import numpy as np
import pandas as pd

from compare_demand_24h import (
    DEMAND_RATE_YUAN_PER_MW,
    DEGRADATION_RATE_YUAN_PER_MWH,
)
from day_ahead import ROOT, solve_dispatch
from storage_lp_24h import CAPACITY, POWER, SOC_MIN, SOC_MAX, ETA_CH, ETA_DIS, DT, TOL


E_MIN = CAPACITY * SOC_MIN
E_MAX = CAPACITY * SOC_MAX


def execute_step(actual_load, instruction, energy, price):
    # 按当前电量和设备功率限制执行。放电最多覆盖实际负荷，避免反送电。
    charge = max(0.0, min(
        instruction["charge_mw"], POWER, (E_MAX - energy) / (ETA_CH * DT)
    ))
    discharge = max(0.0, min(
        instruction["discharge_mw"], POWER,
        (energy - E_MIN) * ETA_DIS / DT, actual_load,
    ))
    assert not (charge > TOL and discharge > TOL)

    grid = actual_load + charge - discharge
    end_energy = energy + charge * ETA_CH * DT - discharge * DT / ETA_DIS
    assert E_MIN - TOL <= end_energy <= E_MAX + TOL

    return {
        "actual_load_mw": actual_load,
        "charge_mw": charge,
        "discharge_mw": discharge,
        "grid_mw": grid,
        "energy_end_mwh": float(np.clip(end_energy, E_MIN, E_MAX)),
        "energy_cost_yuan": grid * price * DT,
        "degradation_cost_yuan": (charge + discharge) * DT * DEGRADATION_RATE_YUAN_PER_MWH,
        "adjusted": (
            abs(charge - instruction["charge_mw"]) > TOL
            or abs(discharge - instruction["discharge_mw"]) > TOL
        ),
    }


def replay(hours, actual, price, day_plan, forecasts, rolling):
    energy, peak = 1.0, 0.0
    rows = []

    for i, t in enumerate(hours):
        if rolling:
            horizon = hours[i:]
            forecast = forecasts.get_group(t).set_index("target_at")
            instruction = solve_dispatch(
                forecast.loc[horizon, "forecast_mw"],
                price.loc[horizon],
                initial_mwh=energy,
                historical_peak_mw=peak,
                terminal_mwh=1.0,
            ).iloc[0]
        else:
            instruction = day_plan.loc[t]

        # 调度指令确定后才读取本小时的真实负荷。
        row = execute_step(actual.loc[t], instruction, energy, price.loc[t])
        energy = row["energy_end_mwh"]
        peak = max(peak, row["grid_mw"])
        rows.append({"timestamp": t, **row, "peak_so_far_mw": peak})

    return pd.DataFrame(rows)


def main():
    hours = pd.date_range("2025-04-01 00:00", periods=24, freq="h")
    data = pd.read_csv(
        ROOT / "data" / "demo_hourly.csv", parse_dates=["timestamp"]
    ).set_index("timestamp")
    day_plan = pd.read_csv(
        ROOT / "results" / "day_ahead_2025-04-01.csv", parse_dates=["target_at"]
    ).set_index("target_at")
    forecasts = pd.read_csv(
        ROOT / "results" / "forecast" / "april_forecasts.csv",
        parse_dates=["issued_at", "target_at"],
    ).groupby("issued_at")

    for name, rolling, filename in [
        ("日前", False, "replay_day_ahead.csv"),
        ("滚动", True, "replay_rolling.csv"),
    ]:
        log = replay(
            hours, data["load_mw"], data["energy_price_yuan_per_mwh"],
            day_plan, forecasts, rolling,
        )
        peak = log["grid_mw"].max()
        energy_bill = log["energy_cost_yuan"].sum()
        demand_bill = DEMAND_RATE_YUAN_PER_MW * peak
        degradation = log["degradation_cost_yuan"].sum()
        end_energy = log["energy_end_mwh"].iloc[-1]
        assert abs(end_energy - 1.0) <= TOL, f"{name}实际期末电量未回到 1 MWh"

        log.to_csv(ROOT / "results" / filename, index=False, encoding="utf-8-sig")
        print(
            f"{name} | 实际峰值 {peak:.4f} MW | 电量费 {energy_bill:,.2f} 元"
            f" | 首日新增需量费 {demand_bill:,.2f} 元 | 退化 {degradation:,.2f} 元"
            f" | 合计 {energy_bill + demand_bill + degradation:,.2f} 元"
            f" | 期末电量 {end_energy:.4f} MWh | 指令修正 {log['adjusted'].sum()} 次"
        )


if __name__ == "__main__":
    main()