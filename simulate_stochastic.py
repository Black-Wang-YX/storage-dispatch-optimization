import argparse
from time import perf_counter

import pandas as pd

from compare_demand_24h import DEMAND_RATE_YUAN_PER_MW
from day_ahead import ROOT, solve_dispatch
from simulate_day import execute_step
from stochastic_dispatch import make_scenarios, solve_stochastic
from storage_lp_24h import TOL


def replay(strategy, hours, actual, price, forecasts, residuals):
    energy, peak = 1.0, 0.0
    rows = []

    for i, t in enumerate(hours):
        horizon = hours[i:i + 24]
        forecast = forecasts.get_group(t).set_index("target_at")
        point = forecast.loc[horizon, "forecast_mw"].to_numpy()
        tariff = price.loc[horizon].to_numpy()
        terminal = 1.0 if horizon[-1] == hours[-1] else None
        state = dict(
            initial_mwh=energy,
            historical_peak_mw=peak,
            terminal_mwh=terminal,
        )

        started = perf_counter()
        if strategy == "stochastic":
            scenarios = make_scenarios(point, t, residuals)
            instruction = solve_stochastic(scenarios, tariff, **state)
        else:
            instruction = solve_dispatch(point, tariff, **state).iloc[0]
        elapsed = perf_counter() - started

        # 指令确定后，用这一小时的实际负荷模拟执行。
        row = execute_step(actual.loc[t], instruction, energy, price.loc[t])
        energy = row["energy_end_mwh"]
        peak = max(peak, row["grid_mw"])
        rows.append({
            "timestamp": t,
            "forecast_mw": point[0],
            "planned_charge_mw": instruction["charge_mw"],
            "planned_discharge_mw": instruction["discharge_mw"],
            **row,
            "peak_so_far_mw": peak,
            "solve_seconds": elapsed,
        })

        if strategy == "stochastic" and (i + 1) % 24 == 0:
            print(f"随机回放进度 {i + 1}/{len(hours)} 小时", flush=True)

    assert abs(energy - 1.0) <= TOL, f"{strategy} 实际期末电量为 {energy:.6f} MWh"
    return pd.DataFrame(rows)


def summarize(label, log):
    peak = log["grid_mw"].max()
    energy_bill = log["energy_cost_yuan"].sum()
    demand_bill = peak * DEMAND_RATE_YUAN_PER_MW
    degradation = log["degradation_cost_yuan"].sum()
    return {
        "策略": label,
        "实际峰值MW": peak,
        "电量费元": energy_bill,
        "新增需量费元": demand_bill,
        "退化成本元": degradation,
        "综合成本元": energy_bill + demand_bill + degradation,
        "期末电量MWh": log["energy_end_mwh"].iloc[-1],
        "指令修正次数": int(log["adjusted"].sum()),
        "求解耗时秒": log["solve_seconds"].sum(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.days <= 30:
        parser.error("--days 必须在 1 到 30 之间")

    hours = pd.date_range("2025-04-01", periods=24 * args.days, freq="h")
    data = pd.read_csv(
        ROOT / "data" / "demo_hourly.csv", parse_dates=["timestamp"]
    ).set_index("timestamp")
    forecasts = pd.read_csv(
        ROOT / "results" / "forecast" / "april_forecasts.csv",
        parse_dates=["issued_at", "target_at"],
    ).groupby("issued_at")
    residuals = pd.read_csv(
        ROOT / "results" / "uncertainty" / "march_residual_paths.csv",
        parse_dates=["issued_at"],
    )

    out_dir = ROOT / "results" / f"stochastic_{args.days}d"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs = {}
    summaries = []

    for key, label in [
        ("deterministic", "确定性滚动"),
        ("stochastic", "随机滚动"),
    ]:
        log = replay(
            key, hours, data["load_mw"], data["energy_price_yuan_per_mwh"],
            forecasts, residuals,
        )
        assert len(log) == len(hours)
        logs[key] = log
        summaries.append(summarize(label, log))
        log.to_csv(out_dir / f"{key}.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(summaries)
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    action_columns = ["planned_charge_mw", "planned_discharge_mw"]
    action_diff = (
        logs["deterministic"][action_columns] - logs["stochastic"][action_columns]
    ).abs().max(axis=1)
    savings = summary.loc[0, "综合成本元"] - summary.loc[1, "综合成本元"]
    print(f"充放电指令不同的小时数：{int((action_diff > TOL).sum())}")
    print(f"随机滚动相对确定性滚动节省：{savings:,.2f} 元")
    print(f"结果目录：{out_dir}")


if __name__ == "__main__":
    main()