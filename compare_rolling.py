"""用同一套预测、执行和结算比较滚动调度策略。"""

import argparse

import numpy as np
import pandas as pd

from day_ahead import ROOT
from settlement import settle
from simulate_stochastic import read_inputs, replay
from storage_lp_24h import CAPACITY


def march_margin():
    residuals = pd.read_csv(
        ROOT / "results" / "uncertainty" / "march_residuals.csv",
        parse_dates=["issued_at", "target_at"],
    )
    if (residuals.empty or not residuals["issued_at"].dt.strftime("%Y-%m").eq("2025-03").all()
            or not residuals["target_at"].dt.strftime("%Y-%m").eq("2025-03").all()
            or not np.isfinite(residuals["error_mw"]).all()):
        raise ValueError("请用 calibrate_uncertainty.py 重新生成 3 月残差")
    return max(0.0, float(residuals["error_mw"].quantile(0.90)))


def evening_stress(forecasts):
    # 每个窗口按预测目标时间施加同一偏差，跨日窗口也一样。
    stressed = forecasts.copy()
    mask = stressed["target_at"].dt.hour.between(17, 20)
    stressed.loc[mask, "forecast_mw"] = (
        stressed.loc[mask, "forecast_mw"] - 0.20
    ).clip(lower=0)
    return stressed


def peak_events(case, logs):
    """在各策略形成峰值的时刻，横向对比当时已知状态与执行结果。"""
    peaks = {label: log["grid_mw"].idxmax() for label, log in logs.items()}
    rows = []
    for i in sorted(set(peaks.values())):
        for label, log in logs.items():
            row = log.loc[i]
            previous = log.loc[i - 1] if i else None
            energy = previous["energy_end_mwh"] if i else 1.0
            rows.append({
                "工况": case, "时刻": row["timestamp"], "策略": label,
                "本策略峰值时刻": i == peaks[label],
                "决策前峰值MW": previous["peak_so_far_mw"] if i else 0.0,
                "期初SOC百分比": 100 * energy / CAPACITY,
                "预测负荷MW": row.get("forecast_mw"), "实际负荷MW": row["actual_load_mw"],
                "充电MW": row["charge_mw"], "放电MW": row["discharge_mw"],
                "购电MW": row["grid_mw"],
            })
    return rows


def compare(days, *, tiebreak=False):
    hours, actual, price, forecasts, paths = read_inputs(days)
    margin = march_margin()
    if paths.empty or (paths["issued_at"] + pd.Timedelta(hours=23) >= hours[0]).any():
        raise ValueError("随机场景的完整残差轨迹须早于回测起点")
    print(f"3 月单侧 P90 裕度 {margin:.6f} MW，回放 {len(hours)} 小时", flush=True)
    strategies = [
        ("deterministic", "确定性滚动", 0.0),
        ("margin", "P90 裕度滚动", margin),
        ("stochastic", "随机滚动", 0.0),
    ]
    if tiebreak:
        strategies = [("stochastic", "随机滚动", 0.0), ("tiebreak", "峰段择优", 0.0)]
    rows, events, traces = [], [], {}
    for tag, case, frame in [
        ("normal", "原预测", forecasts),
        ("stress", "晚峰低估", evening_stress(forecasts)),
    ]:
        groups = frame.groupby("issued_at")
        logs = {}
        for key, label, reserve in strategies:
            print(f"{case} | {label}", flush=True)
            solver = "deterministic" if key == "margin" else key
            log = replay(solver, hours, actual, price, groups, paths, peak_margin_mw=reserve)
            bill = settle(log, actual, price)
            logs[label] = log
            traces[f"{tag}_{key}"] = log
            rows.append({
                "工况": case, "策略": label, "需量裕度MW": reserve, **bill,
                "P95决策耗时毫秒": 1000 * log["solve_seconds"].quantile(0.95),
                "指令修正次数": int(log["adjusted"].sum()),
                "期末电量MWh": log["energy_end_mwh"].iloc[-1],
            })
            if key == "tiebreak":
                status = log["selection"]
                rows[-1].update({
                    "二次求解次数": int(status.ne("skipped").sum()),
                    "择优采用次数": int(status.eq("selected").sum()),
                    "异常回退次数": int((~status.isin(["selected", "unchanged", "skipped"])).sum()),
                    "最大窗口成本增量元": (log["expected_cost_yuan"] - log["first_cost_yuan"]).max(),
                })
        events.extend(peak_events(case, logs))

    summary = pd.DataFrame(rows)
    base = summary.loc[summary["策略"] == strategies[0][1]].set_index("工况")["综合成本元"]
    normal = summary.loc[summary["工况"] == "原预测"].set_index("策略")["综合成本元"]
    savings = "较同工况随机滚动节省元" if tiebreak else "较同工况确定性节省元"
    summary[savings] = summary["工况"].map(base) - summary["综合成本元"]
    summary["较自身原预测增支元"] = summary["综合成本元"] - summary["策略"].map(normal)
    folder = "peak_tiebreak" if tiebreak else "rolling_comparison"
    out = ROOT / "results" / f"{folder}_{days}d"
    out.mkdir(parents=True, exist_ok=True)
    for name, log in traces.items():
        log.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(events).to_csv(out / "peak_events.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    columns = ["工况", "策略", "最大需量MW", "综合成本元", savings,
               "较自身原预测增支元", "P95决策耗时毫秒"]
    print(summary[columns].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(f"{len(summary)} 组轨迹与结算校验通过，结果目录 {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=30, help="从 4 月 1 日开始，默认整月")
    parser.add_argument("--tiebreak", action="store_true", help="比较随机滚动与峰段二次择优")
    args = parser.parse_args()
    if not 1 <= args.days <= 30:
        parser.error("--days 必须在 1 到 30 之间")
    compare(args.days, tiebreak=args.tiebreak)
