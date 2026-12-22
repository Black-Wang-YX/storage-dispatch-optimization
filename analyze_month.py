import pandas as pd

from compare_demand_24h import DEMAND_RATE_YUAN_PER_MW
from day_ahead import ROOT
from simulate_month import replay_month


def summarize(log):
    peak = float(log["grid_mw"].max())
    cost = (
        log["energy_cost_yuan"].sum()
        + DEMAND_RATE_YUAN_PER_MW * peak
        + log["degradation_cost_yuan"].sum()
    )
    return peak, cost


def main():
    out_dir = ROOT / "results" / "month_2025_04"
    logs = {
        name: pd.read_csv(out_dir / f"{name}.csv", parse_dates=["timestamp"])
        .set_index("timestamp")
        for name in ["no_storage", "rule", "day_ahead", "rolling"]
    }
    forecasts = pd.read_csv(
        ROOT / "results" / "forecast" / "april_forecasts.csv",
        parse_dates=["issued_at", "target_at"],
    )
    data = pd.read_csv(
        ROOT / "data" / "demo_hourly.csv", parse_dates=["timestamp"]
    ).set_index("timestamp")

    peak_time = logs["day_ahead"]["grid_mw"].idxmax()
    print(f"日前最高购电时刻：{peak_time}")
    columns = ["actual_load_mw", "charge_mw", "discharge_mw", "grid_mw"]
    peak_comparison = pd.DataFrame({
        name: log.loc[peak_time, columns] for name, log in logs.items()
    }).T
    print(peak_comparison.to_string(float_format=lambda value: f"{value:.4f}"))

    forecast_at_peak = forecasts.loc[
        (forecasts["issued_at"] == peak_time.normalize())
        & (forecasts["target_at"] == peak_time),
        "forecast_mw",
    ].item()
    print(f"日前对该小时的负荷预测：{forecast_at_peak:.4f} MW")

    # 只为事后对照替换预测值，保留发报时刻和每个窗口的范围。
    perfect = forecasts.copy()
    perfect["forecast_mw"] = perfect["target_at"].map(data["load_mw"])
    assert perfect["forecast_mw"].notna().all()

    hours = logs["day_ahead"].index
    for name in ["day_ahead", "rolling"]:
        oracle_log, _, _ = replay_month(
            name, hours, data["load_mw"], data["energy_price_yuan_per_mwh"],
            perfect.groupby("issued_at"),
        )
        hgb_peak, hgb_cost = summarize(logs[name])
        oracle_peak, oracle_cost = summarize(oracle_log)
        print(
            f"{name} | HGB 峰值 {hgb_peak:.4f} MW"
            f" | 完美预测峰值 {oracle_peak:.4f} MW"
            f" | HGB 成本 {hgb_cost:,.2f} 元"
            f" | 完美预测成本 {oracle_cost:,.2f} 元"
            f" | 成本差 {hgb_cost - oracle_cost:,.2f} 元"
        )


if __name__ == "__main__":
    main()