from time import perf_counter

import pandas as pd

from compare_demand_24h import DEMAND_RATE_YUAN_PER_MW
from day_ahead import ROOT, solve_dispatch
from simulate_day import E_MIN, E_MAX, execute_step
from storage_lp_24h import POWER, ETA_CH, ETA_DIS, DT, TOL


START_ENERGY = 1.0
END_ENERGY = 1.0


def rule_instruction(energy, price, last_hour):
    # 月末恢复到约定电量，计算指令时只使用当前电量。
    if last_hour:
        delta = END_ENERGY - energy
        return {
            "charge_mw": max(0.0, delta / (ETA_CH * DT)),
            "discharge_mw": max(0.0, -delta * ETA_DIS / DT),
        }

    return {
        "charge_mw": min(POWER, (E_MAX - energy) / (ETA_CH * DT))
        if price <= 300 else 0.0,
        "discharge_mw": min(POWER, (energy - E_MIN) * ETA_DIS / DT)
        if price >= 900 else 0.0,
    }


def replay_month(strategy, hours, actual, price, forecasts):
    energy, peak = START_ENERGY, 0.0
    rows = []
    solve_count, solve_seconds = 0, 0.0

    for i, t in enumerate(hours):
        if strategy == "no_storage":
            instruction = {"charge_mw": 0.0, "discharge_mw": 0.0}

        elif strategy == "rule":
            instruction = rule_instruction(energy, price.loc[t], i == len(hours) - 1)

        else:
            # 日前每天更新一次计划，滚动每小时更新一次计划。
            if strategy == "rolling" or t.hour == 0:
                horizon = hours[i:i + 24]
                forecast = forecasts.get_group(t).set_index("target_at")
                terminal = END_ENERGY if horizon[-1] == hours[-1] else None

                started = perf_counter()
                plan = solve_dispatch(
                    forecast.loc[horizon, "forecast_mw"],
                    price.loc[horizon],
                    initial_mwh=energy,
                    historical_peak_mw=peak,
                    terminal_mwh=terminal,
                )
                solve_seconds += perf_counter() - started
                solve_count += 1
                plan.index = horizon

            instruction = plan.loc[t]

        # 先确定指令，再读取本小时实际负荷并更新状态。
        row = execute_step(actual.loc[t], instruction, energy, price.loc[t])
        energy = row["energy_end_mwh"]
        peak = max(peak, row["grid_mw"])
        rows.append({"timestamp": t, **row, "peak_so_far_mw": peak})

        if strategy == "rolling" and (i + 1) % 168 == 0:
            print(f"滚动回放进度：{i + 1}/{len(hours)} 小时", flush=True)

    if strategy != "no_storage":
        assert abs(energy - END_ENERGY) <= TOL, (
            f"{strategy} 月末实际电量 {energy:.6f} MWh，未回到 {END_ENERGY} MWh"
        )

    return pd.DataFrame(rows), solve_count, solve_seconds


def main():
    hours = pd.date_range("2025-04-01", "2025-05-01", freq="h", inclusive="left")
    data = pd.read_csv(
        ROOT / "data" / "demo_hourly.csv", parse_dates=["timestamp"]
    ).set_index("timestamp")
    forecasts = pd.read_csv(
        ROOT / "results" / "forecast" / "april_forecasts.csv",
        parse_dates=["issued_at", "target_at"],
    ).groupby("issued_at")

    out_dir = ROOT / "results" / "month_2025_04"
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    for key, label in [
        ("no_storage", "无储能"),
        ("rule", "规则调度"),
        ("day_ahead", "日前 MILP"),
        ("rolling", "滚动 MILP"),
    ]:
        log, solve_count, solve_seconds = replay_month(
            key, hours, data["load_mw"], data["energy_price_yuan_per_mwh"], forecasts
        )
        assert len(log) == 720
        log.to_csv(out_dir / f"{key}.csv", index=False, encoding="utf-8-sig")

        peak = log["grid_mw"].max()
        energy_bill = log["energy_cost_yuan"].sum()
        demand_bill = peak * DEMAND_RATE_YUAN_PER_MW
        degradation = log["degradation_cost_yuan"].sum()
        summaries.append({
            "策略": label,
            "最大需量MW": peak,
            "电量费元": energy_bill,
            "需量费元": demand_bill,
            "退化成本元": degradation,
            "综合成本元": energy_bill + demand_bill + degradation,
            "月末电量MWh": log["energy_end_mwh"].iloc[-1] if key != "no_storage" else None,
            "指令修正次数": int(log["adjusted"].sum()),
            "求解次数": solve_count,
            "求解耗时秒": solve_seconds,
        })

    summary = pd.DataFrame(summaries)
    summary["相对无储能节省元"] = summary.loc[0, "综合成本元"] - summary["综合成本元"]
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    print(f"结果目录：{out_dir}")


if __name__ == "__main__":
    main()