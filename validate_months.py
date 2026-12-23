"""冻结 3 月底的模型与误差分布，在开发月及其后的三个模拟月逐月回放。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from calibrate_uncertainty import main as calibrate
from compare_rolling import evening_stress, march_margin, peak_events
from day_ahead import ROOT
from forecast_demo import make_demo_data, predict_from_march
from settlement import settle
from simulate_month import replay_month
from simulate_stochastic import replay
from stochastic_dispatch import COST_TOL_YUAN


OUT = ROOT / "results" / "validation"
MONTHS = ("2025-04", "2025-05", "2025-06", "2025-07")
CASES = {"normal": "原预测", "stress": "晚峰低估"}
STRATEGIES = {
    "no_storage": "无储能", "rule": "规则调度", "day_ahead": "日前 MILP",
    "deterministic": "确定性滚动", "margin": "P90 裕度滚动",
    "stochastic": "随机滚动", "tiebreak": "峰段择优",
}
SEED = 20250501


def prepare(folder):
    history = make_demo_data()
    (ROOT / "data").mkdir(exist_ok=True)
    history.to_csv(ROOT / "data/demo_hourly.csv", index=False)
    calibrate()
    future = make_demo_data("2025-05-01", "2025-08-01", seed=SEED)
    data = pd.concat([history, future], ignore_index=True)
    test = predict_from_march(data)
    # 月末截断窗口，与月初重置的需量及月末电量约束一致。
    test = test.loc[test.issued_at.dt.to_period("M") == test.target_at.dt.to_period("M")]
    cols = ["issued_at", "target_at", "lead_hours", "weekly_baseline_mw", "forecast_mw"]
    for month in MONTHS:
        dest = folder / month
        dest.mkdir()
        inputs = data.loc[data.timestamp.dt.strftime("%Y-%m") == month]
        inputs.to_csv(dest / "actual.csv", index=False)
        forecasts = test.loc[test.issued_at.dt.strftime("%Y-%m") == month, cols]
        forecasts.to_csv(dest / "forecast.csv", index=False)
        if month == MONTHS[0]:
            (ROOT / "results/forecast").mkdir(exist_ok=True)
            forecasts.to_csv(ROOT / "results/forecast/april_forecasts.csv", index=False)


def run_case(folder, month, case):
    source = folder / month
    dest = source / case
    dest.mkdir()
    data = pd.read_csv(source / "actual.csv", parse_dates=["timestamp"]).set_index("timestamp")
    hours = pd.date_range(month, periods=pd.Period(month).days_in_month * 24, freq="h")
    if not data.index.equals(hours):
        raise ValueError(f"{month} 缺少完整小时记录")
    actual, price = data.load_mw, data.energy_price_yuan_per_mwh
    forecasts = pd.read_csv(source / "forecast.csv", parse_dates=["issued_at", "target_at"])
    if case == "stress":
        forecasts = evening_stress(forecasts)
    groups = forecasts.groupby("issued_at")
    paths = pd.read_csv(ROOT / "results/uncertainty/march_residual_paths.csv", parse_dates=["issued_at"])
    if paths.empty or not (paths.issued_at + pd.Timedelta(hours=23) < hours[0]).all():
        raise ValueError("残差路径必须早于回放月")
    margin = march_margin()
    rows, logs = [], {}
    for key, label in STRATEGIES.items():
        if key in ("no_storage", "rule", "day_ahead"):
            log, _, _ = replay_month(key, hours, actual, price, groups)
            if key == "day_ahead":
                midnight = forecasts.loc[forecasts.issued_at.dt.hour == 0].set_index("target_at")
                log["forecast_mw"] = midnight.loc[hours, "forecast_mw"].to_numpy()
        else:
            strategy = "deterministic" if key == "margin" else key
            log = replay(strategy, hours, actual, price, groups, paths,
                         peak_margin_mw=margin if key == "margin" else 0.0)
        bill = settle(log, actual, price)
        row = {
            "月份": month, "用途": "开发" if month == MONTHS[0] else "独立验证",
            "工况": CASES[case], "策略": label, "小时数": len(log), **bill,
            "峰值时刻": log.loc[log.grid_mw.idxmax(), "timestamp"],
            "期末电量MWh": log.energy_end_mwh.iloc[-1] if key != "no_storage" else None,
            "指令修正次数": int(log.adjusted.sum()),
        }
        if "solve_seconds" in log:
            row["P95决策耗时毫秒"] = log.solve_seconds.quantile(.95) * 1000
        if key == "tiebreak":
            delta = log.expected_cost_yuan - log.first_cost_yuan
            if not np.isfinite(delta).all() or delta.max() > COST_TOL_YUAN:
                raise ValueError("择优费用超出首层上限")
            row.update({
                "二次求解次数": int(log.selection.ne("skipped").sum()),
                "择优采用次数": int(log.selection.eq("selected").sum()),
                "异常回退次数": int((~log.selection.isin(["skipped", "selected", "unchanged"])).sum()),
                "最大窗口成本增量元": delta.max(),
            })
        logs[label] = log
        rows.append(row)
        log.to_csv(dest / f"{key}.csv", index=False, encoding="utf-8-sig")
    events = pd.DataFrame(peak_events(CASES[case], logs))
    events.to_csv(dest / "peak_events.csv", index=False, encoding="utf-8-sig")
    return rows


def validate(workers):
    OUT.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        stage = Path(tmp)
        prepare(stage)
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(run_case, stage, m, c) for m in MONTHS for c in CASES]
            for job in as_completed(jobs):
                batch = job.result()
                rows.extend(batch)
                print(f"{batch[0]['月份']} {batch[0]['工况']} 通过", flush=True)
        summary = pd.DataFrame(rows).sort_values(["月份", "工况"], kind="stable")
        for label in ["无储能", "随机滚动", "P90 裕度滚动"]:
            reference = summary.loc[summary["策略"] == label, ["月份", "工况", "综合成本元"]]
            col = f"较{label}节省元"
            summary = summary.merge(reference.rename(columns={"综合成本元": col}),
                                    on=["月份", "工况"], validate="many_to_one")
            summary[col] -= summary["综合成本元"]
        summary.to_csv(stage / "summary.csv", index=False, encoding="utf-8-sig")
        # 全部任务成功后发布，汇总表最后更新。
        files = sorted(stage.rglob("*.csv"), key=lambda path: path.name == "summary.csv")
        for path in files:
            dest = OUT / path.relative_to(stage)
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.replace(dest)
    print(summary.loc[summary["策略"] == "峰段择优",
                      ["月份", "工况", "最大需量MW", "综合成本元", "较随机滚动节省元"]].to_string(index=False))
    print(OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    validate(parser.parse_args().workers)
