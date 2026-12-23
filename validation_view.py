"""从验收目录读取同一批轨迹与账单，避免切换图表时触发回放。"""

import altair as alt
import pandas as pd
import streamlit as st

from audit_results import ROOT, CASES, KEYS


COLORS = {"实际负荷": "#8496A6", "无储能": "#999894", "规则调度": "#9280CF",
          "日前 MILP": "#B26883", "确定性滚动": "#3672A5", "P90 裕度滚动": "#519BCF",
          "随机滚动": "#EB9141", "峰段择优": "#08AA91"}


def download(frame, title, name):
    st.download_button(title, frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=name, mime="text/csv")


def series_plot(data, unit, *, hourly=True, bars=False):
    names = list(data.columns)
    frame = data.copy()
    frame["时间"] = data.index.strftime("%H:%M" if hourly else "%m-%d %H:%M")
    frame = frame.melt(id_vars="时间", var_name="序列", value_name="值")
    colors = alt.Scale(domain=names, range=[COLORS[name] for name in names])
    step = 2 if hourly else 72
    axis = alt.Axis(values=list(frame["时间"].unique()[::step]), labelAngle=0, labelOverlap=True)
    if not hourly:
        # 只保留累计峰值变化点和首末点，整月七条线也可直接渲染。
        series = frame.groupby("序列", sort=False)["值"]
        frame = frame.loc[frame["值"].ne(series.shift()) | series.shift(-1).isna()]
    chart = alt.Chart(frame).encode(
        x=alt.X("时间:O", title=None, sort=None, axis=axis,
                scale=alt.Scale(domain=list(data.index.strftime("%H:%M" if hourly else "%m-%d %H:%M")))),
        order=alt.Order("时间:O"),
        y=alt.Y("值:Q", title=unit, scale=alt.Scale(zero=bars)),
        color=alt.Color("序列:N", scale=colors, legend=alt.Legend(title=None, orient="top")),
        tooltip=["时间:N", "序列:N", alt.Tooltip("值:Q", title=unit, format=".4f")],
    )
    if bars:
        chart = chart.mark_bar().encode(xOffset="序列:N")
    else:
        chart = chart.mark_line(interpolate="linear" if hourly else "step-after",
                                strokeWidth=2.5, point=hourly)
    st.altair_chart(chart.properties(height=225), width="stretch")


def overview(summary):
    st.subheader("跨月验证")
    st.caption("5–7 月独立模拟样本 · 正值表示峰段择优节省费用，负值表示成本增加。")
    ref = st.radio("对照策略", ["随机滚动", "P90 裕度滚动", "无储能"], horizontal=True)
    sample = summary[(summary["用途"] == "独立验证") & (summary["策略"] == "峰段择优")].copy()
    sample["节省额"] = sample[f"较{ref}节省元"]
    left, right = st.columns([1.55, 1])
    with left:
        chart = alt.Chart(sample).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("月份:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="工况:N",
            y=alt.Y("节省额:Q", title="相对对照策略节省（元）"),
            color=alt.Color("工况:N", scale=alt.Scale(domain=list(CASES),
                            range=["#08AA91", "#EB9141"]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["月份:N", "工况:N", alt.Tooltip("节省额:Q", title="节省（元）", format=",.2f")],
        )
        st.altair_chart(chart.properties(height=235), width="stretch")
    with right:
        table = sample.pivot(index="月份", columns="工况", values="节省额")[list(CASES)]
        table.loc["合计"] = table.sum()
        st.table(table.style.format("{:+,.2f}"))
        worst = sample.loc[sample["节省额"].idxmin()]
        st.caption(f"相对{ref}，最小节省额出现在 {worst['月份']} · {worst['工况']}，"
                   f"为 {worst['节省额']:+,.2f} 元。")
    holdout = summary[summary["用途"] == "独立验证"]
    totals = holdout.groupby(["工况", "策略"])["综合成本元"].sum().unstack()
    st.markdown("**各工况下三个月累计费用最低的策略**")
    for name, row in totals.iterrows():
        st.write(f"{name}　{row.idxmin()}　{row.min():,.2f} 元")
    st.caption("模型使用 1–3 月训练样本，3 月样本外残差用于场景校准。4 月用于开发。"
               "晚峰低估将目标时刻 17–20 时的预测降低 0.20 MW，两种工况共用实际负荷。")
    download(summary, "下载全部月度结果", "validation_summary.csv")


def render():
    summary = pd.read_csv(ROOT / "summary.csv")
    st.markdown("""<style>
        .block-container {max-width:1440px;padding-top:3.4rem}
        [data-testid="stMetricValue"]{font-variant-numeric:tabular-nums}
        h1 {letter-spacing:-.035em}
    </style>""", unsafe_allow_html=True)
    head, month_col, case_col = st.columns([2.6, 1, 1])
    head.title("工商业储能调度分析")
    head.caption("模拟负荷  ·  2 MW / 2 MWh  ·  小时调度  ·  月最大需量结算")
    month = month_col.selectbox("结算月", sorted(summary["月份"].unique()),
                                format_func=lambda x: x + (" · 开发" if x == "2025-04" else " · 验证"))
    case = case_col.selectbox("预测工况", list(CASES), index=1)
    folder = ROOT / month / CASES[case]
    bills = summary[(summary["月份"] == month) & (summary["工况"] == case)].set_index("策略")
    base, plan = bills.loc["随机滚动"], bills.loc["峰段择优"]
    logs = {name: pd.read_csv(folder / f"{key}.csv", parse_dates=["timestamp"]).set_index("timestamp")
            for name, key in KEYS.items()}
    cols = st.columns(4)
    for col, (label, value) in zip(cols, [
        ("峰段择优 · 综合成本（元）", f"{plan['综合成本元']:,.2f}"),
        ("相对随机滚动节省（元）", f"{plan['较随机滚动节省元']:+,.2f}"),
        ("最大需量（MW）", f"{plan['最大需量MW']:.4f}"),
        ("相对随机滚动削峰（kW）", f"{1000*(base['最大需量MW']-plan['最大需量MW']):+,.1f}"),
    ]):
        col.metric(label, value, border=True)

    event_tab, bill_tab, validation_tab, check_tab = st.tabs(
        ["峰值复盘", "月度结算", "独立验证", "运行校验"])
    with event_tab:
        day_col, lines_col = st.columns([1, 3])
        t = logs["随机滚动"].grid_mw.idxmax()
        day = day_col.date_input("复盘日期", value=t.date(), min_value=t.replace(day=1).date(),
                                 max_value=logs["随机滚动"].index[-1].date(), key=f"date_{month}_{case}")
        selected = lines_col.multiselect("图中策略", list(KEYS), ["随机滚动", "峰段择优"])
        names = selected or ["峰段择优"]
        day_logs = {name: log.loc[str(day)] for name, log in logs.items()}
        hourly = pd.DataFrame({"实际负荷": day_logs["随机滚动"].actual_load_mw})
        for name in names:
            hourly[name] = day_logs[name].grid_mw
        st.subheader("用户负荷与电网购电")
        series_plot(hourly, "功率（MW）")
        st.caption(f"当月随机滚动最高购电发生在 {t:%m 月 %d 日 %H:%M}，"
                   f"为 {base['最大需量MW']:.4f} MW。同一时刻，峰段择优购电 "
                   f"{logs['峰段择优'].at[t, 'grid_mw']:.4f} MW。"
                   f"峰段择优自身最高点为 {pd.Timestamp(plan['峰值时刻']):%m 月 %d 日 %H:%M}。")
        actions, levels = {}, {}
        for name in names:
            if name != "无储能":
                actions[name] = day_logs[name].charge_mw - day_logs[name].discharge_mw
                levels[name] = 100 * day_logs[name].energy_end_mwh / 2.0
        if actions:
            left, right = st.columns(2)
            with left:
                st.subheader("充电为正，放电为负")
                series_plot(pd.DataFrame(actions), "净功率（MW）", bars=True)
            with right:
                st.subheader("小时末 SOC")
                series_plot(pd.DataFrame(levels), "电量百分比（%）")
        events = pd.read_csv(folder / "peak_events.csv")
        with st.expander("查看各策略月峰值时刻的指令和电量"):
            st.dataframe(events.round(4), hide_index=True)
        download(events, "下载峰值复盘表", f"{month}_{CASES[case]}_events.csv")
    with bill_tab:
        st.subheader(f"{month} 月度结算 · {case}")
        fields = ["最大需量MW", "电量费元", "需量费元", "退化成本元", "综合成本元", "较无储能节省元"]
        st.dataframe(bills[fields].round({k: 4 if k.endswith("MW") else 2 for k in fields}),
                     width="stretch")
        st.subheader("月内累计最大需量")
        series_plot(pd.DataFrame({n: logs[n].peak_so_far_mw for n in names}), "购电功率（MW）", hourly=False)
        st.caption("曲线跟随峰值复盘中的策略选择。月需量费按最高小时购电功率 × 30,000 元/MW 计算。")
        download(bills.reset_index(), "下载本月结算表", f"{month}_{CASES[case]}_bill.csv")
    with validation_tab:
        overview(summary)
    with check_tab:
        st.subheader("执行轨迹与费用复算")
        st.dataframe(bills[["小时数", "指令修正次数", "期末电量MWh", "最大功率误差MW",
                            "最大电量误差MWh", "费用复算累计绝对差元", "P95决策耗时毫秒"]], width="stretch")
        st.caption(f"峰段择优共触发 {plan['二次求解次数']:.0f} 次，采用 {plan['择优采用次数']:.0f} 次，"
                   f"异常回退 {plan['异常回退次数']:.0f} 次。最大窗口成本增量 "
                   f"{plan['最大窗口成本增量元']:.2e} 元，允许数值误差 1e-5 元。")
        st.caption("P95 包含建模、求解和适用时的场景生成，受并行回放负载影响。空白表示该项未采集或不适用。")
        records = logs["峰段择优"]
        fallback = records[~records.selection.isin(["skipped", "selected", "unchanged"])]
        if not fallback.empty:
            st.warning(f"本月有 {len(fallback)} 次二次择优回退，实际执行首层指令。")
            reasons = {"cost_rejected": "成本复核超限", "solver_error": "求解报错",
                       "not_optimal": "未达最优"}
            st.dataframe(pd.DataFrame({
                "时间": fallback.index.strftime("%m-%d %H:%M"),
                "原因": fallback.selection.replace(reasons).to_numpy(),
                "首层放电 MW": fallback.first_discharge_mw.round(4).to_numpy(),
                "执行放电 MW": fallback.discharge_mw.round(4).to_numpy(),
            }), hide_index=True)
        download(logs["峰段择优"].reset_index(), "下载峰段择优逐时记录", f"{month}_{CASES[case]}_tiebreak.csv")
