import argparse
from time import perf_counter

import pandas as pd

from day_ahead import ROOT, solve_dispatch
from settlement import settle
from simulate_day import execute_step
from stochastic_dispatch import make_scenarios, solve_stochastic
from storage_lp_24h import TOL


def replay(strategy, hours, actual, price, forecasts, residuals, *, peak_margin_mw=0.0):
    if strategy not in ("deterministic", "stochastic", "tiebreak"):
        raise ValueError(f"未知滚动策略 {strategy}")
    if strategy != "deterministic" and peak_margin_mw != 0:
        raise ValueError("场景随机策略不使用固定裕度")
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
        if strategy in ("stochastic", "tiebreak"):
            scenarios = make_scenarios(point, t, residuals)
            instruction = solve_stochastic(
                scenarios, tariff, **state, peak_tiebreak=strategy == "tiebreak"
            )
        else:
            instruction = solve_dispatch(
                point, tariff, **state, peak_margin_mw=peak_margin_mw
            ).iloc[0]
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

        if strategy == "tiebreak":
            rows[-1].update({
                "selection": instruction["selection"],
                "first_discharge_mw": instruction["first_discharge_mw"],
                "first_cost_yuan": instruction["first_cost_yuan"],
                "expected_cost_yuan": instruction["expected_cost_yuan"],
                "block_peak_drop_mw": instruction.get("block_peak_drop_mw", 0.0),
            })
        if strategy in ("stochastic", "tiebreak") and (i + 1) % 24 == 0:
            print(f"随机回放进度 {i + 1}/{len(hours)} 小时", flush=True)

    assert abs(energy - 1.0) <= TOL, f"{strategy} 实际期末电量为 {energy:.6f} MWh"
    return pd.DataFrame(rows)


def summarize(label, log, actual, price):
    bill = settle(log, actual, price)
    # 沿用原仪表盘读取的列名。
    return {
        "策略": label,
        "实际峰值MW": bill.pop("最大需量MW"),
        "新增需量费元": bill.pop("需量费元"),
        **bill,
        "期末电量MWh": log["energy_end_mwh"].iloc[-1],
        "指令修正次数": int(log["adjusted"].sum()),
        "求解耗时秒": log["solve_seconds"].sum(),
    }


def read_inputs(days):
    hours = pd.date_range("2025-04-01", periods=24 * days, freq="h")
    data = pd.read_csv(
        ROOT / "data" / "demo_hourly.csv", parse_dates=["timestamp"]
    ).set_index("timestamp").loc[hours]
    forecasts = pd.read_csv(
        ROOT / "results" / "forecast" / "april_forecasts.csv",
        parse_dates=["issued_at", "target_at"],
    )
    residuals = pd.read_csv(
        ROOT / "results" / "uncertainty" / "march_residual_paths.csv",
        parse_dates=["issued_at"],
    )

    return hours, data["load_mw"], data["energy_price_yuan_per_mwh"], forecasts, residuals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.days <= 30:
        parser.error("--days 必须在 1 到 30 之间")

    hours, actual, price, forecasts, residuals = read_inputs(args.days)
    forecasts = forecasts.groupby("issued_at")
    out_dir = ROOT / "results" / f"stochastic_{args.days}d"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs = {}
    summaries = []

    for key, label in [
        ("deterministic", "确定性滚动"),
        ("stochastic", "随机滚动"),
    ]:
        log = replay(key, hours, actual, price, forecasts, residuals)
        logs[key] = log
        summaries.append(summarize(label, log, actual, price))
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
