"""只读取已导出的结果，按当前案例合同独立复核，不调用调度或结算代码。"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "results" / "validation"
KEYS = {"无储能": "no_storage", "规则调度": "rule", "日前 MILP": "day_ahead",
        "确定性滚动": "deterministic", "P90 裕度滚动": "margin",
        "随机滚动": "stochastic", "峰段择优": "tiebreak"}
CASES = {"原预测": "normal", "晚峰低估": "stress"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(folder=ROOT):
    summary = pd.read_csv(folder / "summary.csv")
    months = [f"2025-{m:02d}" for m in range(4, 8)]
    expected = pd.MultiIndex.from_product([months, CASES, KEYS])
    indexed = summary.set_index(["月份", "工况", "策略"])
    check(indexed.index.is_unique and indexed.index.sort_values().equals(expected.sort_values()),
          "月度结算缺失、重复或含未知工况")
    for month in months:
        hours = pd.date_range(month, periods=pd.Period(month).days_in_month * 24, freq="h")
        data = pd.read_csv(folder / month / "actual.csv", parse_dates=["timestamp"])
        check(hours.equals(pd.DatetimeIndex(data.timestamp)), f"{month} 缺少计量值")
        forecast = pd.read_csv(folder / month / "forecast.csv", parse_dates=["issued_at", "target_at"])
        lead = (forecast.target_at - forecast.issued_at) / pd.Timedelta(hours=1)
        check(len(forecast) == len(hours) * 24 - 276 and lead.between(0, 23).all()
              and (lead == forecast.lead_hours).all() and forecast.issued_at.isin(hours).all()
              and forecast.target_at.isin(hours).all() and np.isfinite(forecast.forecast_mw).all()
              and not forecast.duplicated(["issued_at", "target_at"]).any(), f"{month} 预测窗口错误")
        point = forecast.loc[lead == 0].set_index("issued_at").forecast_mw.loc[hours].to_numpy()
        for case, tag in CASES.items():
            ref = indexed.loc[(month, case, "随机滚动"), "综合成本元"]
            for name, key in KEYS.items():
                label = f"{month} {case} {name}"
                log = pd.read_csv(folder / month / tag / f"{key}.csv", parse_dates=["timestamp"])
                rec = indexed.loc[(month, case, name)]
                check(hours.equals(pd.DatetimeIndex(log.timestamp)) and len(hours) == rec["小时数"], label)
                if key in ("stochastic", "tiebreak", "deterministic", "margin"):
                    bias = 0.20 * ((hours.hour >= 17) & (hours.hour <= 20)) if tag == "stress" else 0
                    np.testing.assert_allclose(log.forecast_mw, np.maximum(0, point-bias), atol=1e-8,
                                               rtol=0, err_msg=label)
                if key == "day_ahead":
                    forecast_day = forecast.loc[forecast.issued_at.dt.hour == 0].set_index("target_at")
                    shift = 0.20 * ((hours.hour >= 17) & (hours.hour <= 20)) if tag == "stress" else 0
                    np.testing.assert_allclose(log.forecast_mw, forecast_day.forecast_mw.loc[hours] - shift,
                                               atol=1e-8, rtol=0, err_msg=label)
                ch, dis = log.charge_mw.to_numpy(), log.discharge_mw.to_numpy()
                grid = data.load_mw.to_numpy() + ch - dis
                energy = 1 + np.cumsum(0.9 * ch - dis / 0.9)
                check(np.isfinite(energy).all() and np.isfinite(grid).all()
                      and min(ch.min(), dis.min(), grid.min()) >= -1e-7
                      and max(ch.max(), dis.max()) <= 2 + 1e-7
                      and np.minimum(ch, dis).max() <= 1e-7 and energy.min() >= 0.4 - 1e-7
                      and energy.max() <= 1.8 + 1e-7 and abs(energy[-1] - 1) <= 1e-7, label)
                np.testing.assert_allclose([log.actual_load_mw, log.grid_mw, log.energy_end_mwh,
                                            log.peak_so_far_mw], [data.load_mw, grid, energy, np.maximum.accumulate(grid)],
                                           atol=1e-7, rtol=0, err_msg=label)
                fees = [grid @ data.energy_price_yuan_per_mwh, grid.max() * 30000, (ch + dis).sum() * 20]
                if key == "no_storage":
                    check(np.max(np.abs(ch) + np.abs(dis)) < 1e-7, label)
                for comparator in ("无储能", "P90 裕度滚动"):
                    target = indexed.loc[(month, case, comparator), "综合成本元"]
                    check(abs(rec[f"较{comparator}节省元"] - (target - sum(fees))) < .01, label)
                for field, value in zip(["电量费元", "需量费元", "退化成本元", "综合成本元", "较随机滚动节省元"],
                                        [*fees, sum(fees), ref - sum(fees)]):
                    check(abs(rec[field] - value) < 0.01, f"{label} {field} 不一致")
                check(abs(rec["最大需量MW"] - grid.max()) < 1e-7, label)
                if key == "tiebreak":
                    delta = log.expected_cost_yuan - log.first_cost_yuan
                    check(np.isfinite(delta).all() and delta.max() <= 1e-5, label)
                    check(log.selection.ne("skipped").sum() == 5 * len(hours) // 24, label)
    print(f"复核通过 {len(summary)} 组、{summary['小时数'].sum():,} 条逐时记录")
    pairs = summary.query("用途 == '独立验证' and 策略 == '峰段择优'").copy()
    print(pairs[["月份", "工况", "较随机滚动节省元", "较P90 裕度滚动节省元"]].to_string(index=False))
    return pairs


if __name__ == "__main__":
    audit()
