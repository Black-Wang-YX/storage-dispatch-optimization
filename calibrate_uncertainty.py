from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from forecast_demo import make_forecast_examples


ROOT = Path(__file__).resolve().parent
MARCH_START = pd.Timestamp("2025-03-01")
APRIL_START = pd.Timestamp("2025-04-01")
FEATURES = [
    "lead_hours", "target_hour", "target_weekday",
    "last_observed_mw", "past_24h_mean_mw",
    "yesterday_same_hour_mw", "weekly_baseline_mw",
]


def main():
    data = pd.read_csv(
        ROOT / "data" / "demo_hourly.csv", parse_dates=["timestamp"]
    )
    examples = make_forecast_examples(data)

    # 训练标签截至 2 月，校准样本的发报和目标时刻都在 3 月。
    train = examples.loc[examples["target_at"] < MARCH_START]
    calibration = examples.loc[
        (examples["issued_at"] >= MARCH_START)
        & (examples["target_at"] < APRIL_START)
    ].copy()

    model = HistGradientBoostingRegressor(max_iter=120, random_state=42)
    model.fit(train[FEATURES], train["actual_mw"])
    calibration["forecast_mw"] = model.predict(calibration[FEATURES])

    # 正残差表示预测低估负荷。
    calibration["error_mw"] = (
        calibration["actual_mw"] - calibration["forecast_mw"]
    )
    paths = (
        calibration.pivot(
            index="issued_at", columns="lead_hours", values="error_mw"
        )
        .reindex(columns=range(24))
        .dropna()
    )
    paths.columns = [f"error_h{lead:02d}_mw" for lead in range(24)]

    out_dir = ROOT / "results" / "uncertainty"
    out_dir.mkdir(parents=True, exist_ok=True)
    calibration[[
        "issued_at", "target_at", "lead_hours",
        "forecast_mw", "actual_mw", "error_mw",
    ]].to_csv(out_dir / "march_residuals.csv", index=False)
    paths.to_csv(out_dir / "march_residual_paths.csv")

    peak = calibration.loc[calibration["target_hour"].between(17, 20)]
    print(f"3 月残差记录：{len(calibration):,} 条")
    print(f"完整 24 小时残差轨迹：{len(paths):,} 条")
    print(f"3 月样本外 MAE：{calibration['error_mw'].abs().mean():.4f} MW")
    print(f"全时段残差 P90：{calibration['error_mw'].quantile(0.90):.4f} MW")
    print(f"晚高峰残差 P90：{peak['error_mw'].quantile(0.90):.4f} MW")
    print(f"结果目录：{out_dir}")


if __name__ == "__main__":
    main()