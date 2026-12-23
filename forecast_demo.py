from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from storage_lp_24h import LOAD, TOU_PRICE


ROOT = Path(__file__).resolve().parent
TEST_START = pd.Timestamp("2025-04-01")


def make_demo_data(start="2025-01-01", end="2025-05-01", seed=42):
    timestamps = pd.date_range(start, end, freq="h", inclusive="left")
    rng = np.random.default_rng(seed)

    # 沿用现有日负荷曲线，增加周末差异、日间波动和小时噪声。
    weekend_factor = np.where(timestamps.day_of_week >= 5, 0.8, 1.0)
    daily_noise = np.repeat(rng.normal(0, 0.15, len(timestamps) // 24), 24)
    load = (
        LOAD[timestamps.hour] * weekend_factor
        + daily_noise
        + rng.normal(0, 0.08, len(timestamps))
    )

    return pd.DataFrame({
        "timestamp": timestamps,
        "load_mw": load,
        "energy_price_yuan_per_mwh": TOU_PRICE[timestamps.hour],
    })


def make_forecast_examples(data):
    timestamps = pd.DatetimeIndex(data["timestamp"])
    load = data["load_mw"].to_numpy()

    # 每个发报时刻预测当前待执行小时及其后 23 小时。
    issued = np.repeat(np.arange(168, len(data)), 24)
    lead = np.tile(np.arange(24), len(data) - 168)
    target = issued + lead
    valid = target < len(data)
    issued, lead, target = issued[valid], lead[valid], target[valid]

    past_24h_mean = pd.Series(load).shift(1).rolling(24).mean().to_numpy()
    return pd.DataFrame({
        "issued_at": timestamps[issued],
        "target_at": timestamps[target],
        "lead_hours": lead,
        "target_hour": timestamps[target].hour,
        "target_weekday": timestamps[target].day_of_week,
        "last_observed_mw": load[issued - 1],
        "past_24h_mean_mw": past_24h_mean[issued],
        "yesterday_same_hour_mw": load[target - 24],
        "weekly_baseline_mw": load[target - 168],
        "actual_mw": load[target],
    })


def predict_from_march(data):
    examples = make_forecast_examples(data)

    # 训练样本的目标时点必须在 4 月之前。
    train = examples.loc[examples["target_at"] < TEST_START]
    test = examples.loc[examples["issued_at"] >= TEST_START].copy()
    features = [
        "lead_hours", "target_hour", "target_weekday",
        "last_observed_mw", "past_24h_mean_mw",
        "yesterday_same_hour_mw", "weekly_baseline_mw",
    ]

    model = HistGradientBoostingRegressor(max_iter=120, random_state=42)
    model.fit(train[features], train["actual_mw"])
    test["forecast_mw"] = model.predict(test[features])
    return test


def main():
    data = make_demo_data()
    test = predict_from_march(data)

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results" / "forecast").mkdir(parents=True, exist_ok=True)
    data.to_csv(ROOT / "data" / "demo_hourly.csv", index=False)
    test[[
        "issued_at", "target_at", "lead_hours",
        "weekly_baseline_mw", "forecast_mw",
    ]].to_csv(ROOT / "results" / "forecast" / "april_forecasts.csv", index=False)

    for label, column in [
        ("上周同期", "weekly_baseline_mw"),
        ("HGB", "forecast_mw"),
    ]:
        error = (test[column] - test["actual_mw"]).abs()
        print(f"{label} | 4 月样本外 MAE {error.mean():.4f} MW")

    print(f"测试月 {test['issued_at'].nunique()} 个发报时刻")
    print(f"预测表 {len(test):,} 行")
    print(test[["issued_at", "target_at", "lead_hours", "forecast_mw"]].head(3))


if __name__ == "__main__":
    main()
