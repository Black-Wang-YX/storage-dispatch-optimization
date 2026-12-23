"""从原始负荷、电价和实际充放电指令复核一个月或月初连续时段的账单。"""

import numpy as np
import pandas as pd

from compare_demand_24h import DEMAND_RATE_YUAN_PER_MW, DEGRADATION_RATE_YUAN_PER_MWH
from storage_lp_24h import CAPACITY, POWER, DT, ETA_CH, ETA_DIS, SOC_MIN, SOC_MAX, TOL


def settle(log, actual, price, *, initial_mwh=1.0, terminal_mwh=1.0):
    """actual 和 price 使用同一组预期时间戳。按月初历史需量为零结算。"""
    times = pd.DatetimeIndex(log["timestamp"])
    if (times.empty or not times.equals(actual.index) or not times.equals(price.index)
            or times[0] != times[0].normalize().replace(day=1)
            or times[-1].month != times[0].month
            or not times.equals(pd.date_range(times[0], periods=len(times), freq="h"))):
        raise ValueError("回放必须从月初逐时连续，并与原始负荷、电价逐行对齐")

    def check(bad, reason):
        indices = np.flatnonzero(bad)
        if indices.size:
            raise ValueError(f"{times[indices[0]]} {reason}")

    for col in ("actual_load_mw", "grid_mw", "charge_mw", "discharge_mw",
                "energy_end_mwh", "peak_so_far_mw", "energy_cost_yuan",
                "degradation_cost_yuan"):
        check(~np.isfinite(log[col].to_numpy()), f"{col} 含无效数值")

    load = actual.to_numpy(dtype=float)
    tariff = price.to_numpy(dtype=float)
    check(~np.isfinite(load) | ~np.isfinite(tariff), "原始负荷或电价无效")
    check(np.abs(load - log["actual_load_mw"].to_numpy()) > TOL, "实际负荷不一致")
    ch = log["charge_mw"].to_numpy()
    dis = log["discharge_mw"].to_numpy()
    check((ch < -TOL) | (dis < -TOL) | (ch > POWER + TOL) | (dis > POWER + TOL),
          "充放电功率越界")
    check((ch > TOL) & (dis > TOL), "同时充放电")
    grid = load + ch - dis
    check(grid < -TOL, "发生反送电")
    power_error = np.abs(grid - log["grid_mw"].to_numpy())
    check(power_error > TOL, "功率不平衡")
    peak = np.maximum.accumulate(grid)
    check(np.abs(peak - log["peak_so_far_mw"].to_numpy()) > TOL, "累计需量不一致")

    energy = initial_mwh + np.cumsum((ch * ETA_CH - dis / ETA_DIS) * DT)
    energy_error = np.abs(energy - log["energy_end_mwh"].to_numpy())
    check(energy_error > TOL, "电量递推异常")
    check((energy < CAPACITY * SOC_MIN - TOL) | (energy > CAPACITY * SOC_MAX + TOL),
          "SOC 越界")
    if abs(energy[-1] - terminal_mwh) > TOL:
        raise ValueError(f"期末电量 {energy[-1]:.6f} MWh 未达到 {terminal_mwh} MWh")

    electricity = grid * tariff * DT
    wear = (ch + dis) * DT * DEGRADATION_RATE_YUAN_PER_MWH
    demand = peak[-1] * DEMAND_RATE_YUAN_PER_MW
    total = electricity.sum() + demand + wear.sum()
    # 分项按小时比对，防止正负误差在月末抵消。
    energy_diff = np.abs(electricity - log["energy_cost_yuan"].to_numpy())
    wear_diff = np.abs(wear - log["degradation_cost_yuan"].to_numpy())
    peak_diff = abs(demand - log["peak_so_far_mw"].iloc[-1] * DEMAND_RATE_YUAN_PER_MW)
    discrepancy = energy_diff.sum() + wear_diff.sum() + peak_diff
    if discrepancy >= 0.01:
        raise ValueError(f"费用复算累计绝对差 {discrepancy:.6f} 元")
    return {
        "最大需量MW": peak[-1],
        "电量费元": electricity.sum(),
        "需量费元": demand,
        "退化成本元": wear.sum(),
        "综合成本元": total,
        "费用复算累计绝对差元": discrepancy,
        "最大功率误差MW": power_error.max(),
        "最大电量误差MWh": energy_error.max(),
    }
