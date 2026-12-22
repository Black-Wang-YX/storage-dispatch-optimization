import numpy as np
from scipy.optimize import linprog

from storage_lp_24h import LOAD, TOU_PRICE, CAPACITY, POWER, DT, TOL, build_model


HISTORICAL_PEAK_MW = 5.0
DEMAND_RATE_YUAN_PER_MW = 30_000.0
DEGRADATION_RATE_YUAN_PER_MWH = 20.0

def solve_case(name, objective_demand_rate,objective_degradation_rate=0.0):
    n = LOAD.size
    cost, A_eq, b_eq, bounds, _, _, _ = build_model(
        name, LOAD, TOU_PRICE, CAPACITY, POWER, soc_initial=0.50
    )

    # 追加 n 个充放电状态，再追加 1 个计费峰值变量。
    peak_idx = 5 * n
    cost = np.r_[cost, np.zeros(n), objective_demand_rate]
    cost[n:3 * n] = objective_degradation_rate * DT
    A_eq = np.pad(A_eq, ((0, 0), (0, n + 1)))
    bounds = bounds + [(0, 1)] * n + [(HISTORICAL_PEAK_MW, None)]

    A_ub = np.zeros((3 * n, 5 * n + 1))
    b_ub = np.zeros(3 * n)

    for t in range(n):
        mode_idx = 4 * n + t

        # 充电功率 <= POWER × 状态
        A_ub[2 * t, n + t] = 1.0
        A_ub[2 * t, mode_idx] = -POWER

        # 放电功率 <= POWER × (1 - 状态)
        A_ub[2 * t + 1, 2 * n + t] = 1.0
        A_ub[2 * t + 1, mode_idx] = POWER
        b_ub[2 * t + 1] = POWER

        # 当前时段购电功率 <= 计费峰值
        A_ub[2 * n + t, t] = 1.0
        A_ub[2 * n + t, peak_idx] = -1.0

    result = linprog(
        cost, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub,
        bounds=bounds, integrality=[0] * (4 * n) + [1] * n + [0],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"{name}: {result.message}")

    grid, charge, discharge, energy = np.split(result.x[:4 * n], 4)
    assert np.max(np.abs(A_eq @ result.x - b_eq)) <= TOL
    assert not np.any((charge > TOL) & (discharge > TOL))

    # 两种策略都从实际购电轨迹复算费用。
    window_peak = float(grid.max())
    energy_cost = float(np.sum(grid * TOU_PRICE * DT))
    demand_cost = DEMAND_RATE_YUAN_PER_MW * max(
        0.0, window_peak - HISTORICAL_PEAK_MW
    )
    throughput_mwh = float(np.sum(charge + discharge) * DT)
    degradation_cost = DEGRADATION_RATE_YUAN_PER_MWH * throughput_mwh
    total = energy_cost + demand_cost + degradation_cost

    print(
        f"{name} | 窗口峰值 {window_peak:.4f} MW"
        f" | 电量费 {energy_cost:,.2f} 元"
        f" | 新增需量费 {demand_cost:,.2f} 元"
        f" | 合计 {total:,.2f} 元"
        f" | 期末 SOC {energy[-1] / CAPACITY:.1%}"
        f" | 退化成本 {degradation_cost:,.2f} 元"
    )
    return total


if __name__ == "__main__":
    before = solve_case("考虑需量费", DEMAND_RATE_YUAN_PER_MW)
    after = solve_case(
        "考虑需量费与退化成本",
        DEMAND_RATE_YUAN_PER_MW,
        DEGRADATION_RATE_YUAN_PER_MWH,
    )
    assert after <= before + 1e-5
    print(f"把退化纳入决策后的综合成本节省：{before - after:,.2f} 元")