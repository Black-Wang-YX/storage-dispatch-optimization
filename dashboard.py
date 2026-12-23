from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
V5_DIR = ROOT / "results" / "month_2025_04"
V6_DIR = ROOT / "results" / "stochastic_30d"

LOG_PATHS = {
    "无储能": V5_DIR / "no_storage.csv",
    "规则调度": V5_DIR / "rule.csv",
    "日前 MILP": V5_DIR / "day_ahead.csv",
    "确定性滚动": V6_DIR / "deterministic.csv",
    "随机滚动": V6_DIR / "stochastic.csv",
}


def load_monthly_summary():
    v5 = pd.read_csv(V5_DIR / "summary.csv")
    v5["策略"] = v5["策略"].replace({"滚动 MILP": "确定性滚动"})

    v6 = pd.read_csv(V6_DIR / "summary.csv").rename(columns={
        "实际峰值MW": "最大需量MW",
        "新增需量费元": "需量费元",
    })

    columns = [
        "策略", "最大需量MW", "电量费元", "需量费元",
        "退化成本元", "综合成本元",
    ]
    summary = pd.concat(
        [v5[columns], v6.loc[v6["策略"] == "随机滚动", columns]],
        ignore_index=True,
    )
    baseline = summary.loc[summary["策略"] == "无储能", "综合成本元"].item()
    summary["相对无储能节省元"] = baseline - summary["综合成本元"]
    return summary


def load_hourly_logs():
    return {
        name: pd.read_csv(path, parse_dates=["timestamp"])
        .set_index("timestamp")
        .sort_index()
        for name, path in LOG_PATHS.items()
    }


def select_day(log, day):
    return log.loc[log.index.normalize() == pd.Timestamp(day)]


def with_hour_labels(frame):
    hourly = frame.copy()
    hourly.insert(0, "时段", hourly.index.strftime("%H:%M"))
    return hourly.reset_index(drop=True)


def main():
    st.set_page_config(page_title="工商业储能仿真", layout="wide")
    if (ROOT / "results/validation/summary.csv").exists():
        from validation_view import render
        render()
        return
    st.title("工商业储能滚动调度仿真")
    st.caption("2025 年 4 月｜模拟负荷｜1 小时调度｜按月最大需量结算")

    summary = load_monthly_summary()
    logs = load_hourly_logs()

    st.header("月度结算")
    decimals = {column: 2 for column in summary.columns if column.endswith("元")}
    decimals["最大需量MW"] = 4
    st.dataframe(summary.round(decimals), hide_index=True)

    st.header("月内最大需量的变化")
    selected = st.multiselect(
        "选择策略",
        options=list(logs),
        default=["确定性滚动", "随机滚动"],
    )
    if selected:
        peaks = pd.DataFrame({
            name: logs[name]["peak_so_far_mw"] for name in selected
        })
        st.line_chart(peaks, y_label="累计最大购电功率（MW）")

    st.header("逐小时执行")
    deterministic = logs["确定性滚动"]
    chosen_day = st.date_input(
        "查看日期",
        value=deterministic["grid_mw"].idxmax().date(),
        min_value=deterministic.index.min().date(),
        max_value=deterministic.index.max().date(),
    )

    grid = pd.DataFrame({
        "实际负荷": select_day(deterministic, chosen_day)["actual_load_mw"]
    })
    for name in selected:
        grid[name] = select_day(logs[name], chosen_day)["grid_mw"]

    st.subheader("实际负荷与电网购电")
    st.line_chart(with_hour_labels(grid), x="时段", y_label="功率（MW）")

    actions = {}
    for name in selected:
        if name != "无储能":
            day_log = select_day(logs[name], chosen_day)
            actions[name] = day_log["charge_mw"] - day_log["discharge_mw"]

    if actions:
        st.subheader("储能充放电")
        st.bar_chart(
            with_hour_labels(pd.DataFrame(actions)),
            x="时段",
            stack=False,
            y_label="电池净功率（MW）",
        )
        st.caption("每根柱对应一个小时。正值表示充电，负值表示放电。")

    st.download_button(
        "下载月度结算表",
        data=summary.to_csv(index=False).encode("utf-8-sig"),
        file_name="ems_monthly_summary.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
