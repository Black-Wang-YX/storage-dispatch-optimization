from time import perf_counter

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from compare_demand_24h import (
    DEMAND_RATE_YUAN_PER_MW,
    DEGRADATION_RATE_YUAN_PER_MWH,
)
from day_ahead import ROOT, solve_dispatch
from storage_lp_24h import CAPACITY, POWER, SOC_MIN, SOC_MAX, ETA_CH, ETA_DIS, DT, TOU_PRICE, TOL


COST_TOL_YUAN = 1e-5


def _select_peak_plan(m, solver, price, historical_peak_mw, first):
    """在首层解的费用容差内，降低各场景当前连续峰段的平均最大购电功率。"""
    n = 0
    for tariff in price:
        if tariff != TOU_PRICE.max():
            break
        n += 1
    if n < 2:
        return {**first, "selection": "skipped"}

    count = len(m.S)
    before = sum(max(pyo.value(m.grid[s, t]) for t in range(n)) for s in m.S) / count
    budget = first["expected_cost_yuan"]
    m.cost_limit = pyo.Constraint(expr=m.objective.expr <= budget)
    m.objective.deactivate()
    # 这里单独建峰段变量，避免历史月峰值掩盖当前时段内的差别。
    m.block_peak = pyo.Var(m.S, domain=pyo.NonNegativeReals)
    m.block_limit = pyo.Constraint(
        m.S, range(n), rule=lambda m, s, t: m.grid[s, t] <= m.block_peak[s]
    )
    m.secondary = pyo.Objective(expr=sum(m.block_peak[s] for s in m.S) / count)
    try:
        result = solver.solve(m, load_solutions=False)
    except RuntimeError:
        return {**first, "selection": "solver_error"}
    if not pyo.check_optimal_termination(result):
        return {**first, "selection": "not_optimal"}
    m.solutions.load_from(result)
    # 次目标不直接惩罚月峰值变量，按实际计划购电重算可达到的最小峰值。
    for s in m.S:
        peak = max(pyo.value(m.grid[s, t]) for t in m.T)
        m.peak[s].set_value(max(historical_peak_mw, peak))
    cost = pyo.value(m.objective.expr)
    after = pyo.value(m.secondary)
    if not np.isfinite(cost) or cost > budget + COST_TOL_YUAN:
        return {**first, "selection": "cost_rejected"}
    if not np.isfinite(after) or before - after <= TOL:
        return {**first, "selection": "unchanged"}
    return {
        "charge_mw": pyo.value(m.charge[0, 0]),
        "discharge_mw": pyo.value(m.discharge[0, 0]),
        "expected_cost_yuan": cost,
        "selection": "selected",
        "block_peak_drop_mw": before - after,
    }


def make_scenarios(point_forecast, issued_at, residual_paths, count=7):
    point = np.asarray(point_forecast, dtype=float)
    columns = [f"error_h{lead:02d}_mw" for lead in range(len(point))]
    errors = residual_paths.loc[
        residual_paths["issued_at"].dt.hour == issued_at.hour, columns
    ].to_numpy(dtype=float)

    if len(errors) < count:
        raise ValueError(f"同一发报小时只有 {len(errors)} 条历史轨迹")

    candidates = np.maximum(0.0, point + errors)

    # 按场景峰值排序，从等分区间中各取一条代表轨迹。
    order = np.argsort(candidates.max(axis=1), kind="stable")
    positions = ((np.arange(count) + 0.5) * len(order) / count).astype(int)
    return candidates[order[positions]]


def solve_stochastic(scenarios, price, initial_mwh, historical_peak_mw,
                     terminal_mwh=None, fixed_first=None, *, peak_tiebreak=False):
    started = perf_counter()
    scenario_count, hours = scenarios.shape
    price = np.asarray(price, dtype=float)

    m = pyo.ConcreteModel()
    m.S = pyo.RangeSet(0, scenario_count - 1)
    m.T = pyo.RangeSet(0, hours - 1)
    m.grid = pyo.Var(m.S, m.T, domain=pyo.NonNegativeReals)
    m.charge = pyo.Var(m.S, m.T, bounds=(0, POWER))
    m.discharge = pyo.Var(m.S, m.T, bounds=(0, POWER))
    m.mode = pyo.Var(m.S, m.T, domain=pyo.Binary)
    m.energy = pyo.Var(m.S, m.T, bounds=(CAPACITY * SOC_MIN, CAPACITY * SOC_MAX))
    m.peak = pyo.Var(m.S, bounds=(historical_peak_mw, None))

    @m.Constraint(m.S, m.T)
    def power_balance(m, s, t):
        return m.grid[s, t] + m.discharge[s, t] == (
            float(scenarios[s, t]) + m.charge[s, t]
        )

    @m.Constraint(m.S, m.T)
    def energy_balance(m, s, t):
        previous = initial_mwh if t == 0 else m.energy[s, t - 1]
        return m.energy[s, t] == (
            previous + m.charge[s, t] * ETA_CH * DT
            - m.discharge[s, t] * DT / ETA_DIS
        )

    @m.Constraint(m.S, m.T)
    def charge_limit(m, s, t):
        return m.charge[s, t] <= POWER * m.mode[s, t]

    @m.Constraint(m.S, m.T)
    def discharge_limit(m, s, t):
        return m.discharge[s, t] <= POWER * (1 - m.mode[s, t])

    @m.Constraint(m.S, m.T)
    def demand_peak(m, s, t):
        return m.grid[s, t] <= m.peak[s]

    m.shared_first = pyo.ConstraintList()
    for s in range(1, scenario_count):
        m.shared_first.add(m.charge[s, 0] == m.charge[0, 0])
        m.shared_first.add(m.discharge[s, 0] == m.discharge[0, 0])
        m.shared_first.add(m.mode[s, 0] == m.mode[0, 0])

    if terminal_mwh is not None:
        m.terminal = pyo.Constraint(
            m.S, rule=lambda m, s: m.energy[s, hours - 1] == terminal_mwh
        )

    if fixed_first is not None:
        m.charge[0, 0].fix(max(0.0, float(fixed_first["charge_mw"])))
        m.discharge[0, 0].fix(max(0.0, float(fixed_first["discharge_mw"])))

    total = 0
    for s in m.S:
        total += sum(
            float(price[t]) * DT * m.grid[s, t]
            + DEGRADATION_RATE_YUAN_PER_MWH * DT * (
                m.charge[s, t] + m.discharge[s, t]
            )
            for t in m.T
        )
        total += DEMAND_RATE_YUAN_PER_MW * (m.peak[s] - historical_peak_mw)

    m.objective = pyo.Objective(expr=total / scenario_count, sense=pyo.minimize)
    solver = pyo.SolverFactory("appsi_highs")
    result = solver.solve(m)
    pyo.assert_optimal_termination(result)

    first = {
        "charge_mw": pyo.value(m.charge[0, 0]),
        "discharge_mw": pyo.value(m.discharge[0, 0]),
        "expected_cost_yuan": pyo.value(m.objective),
    }
    plan = first
    if peak_tiebreak:
        plan = _select_peak_plan(m, solver, price, historical_peak_mw, first)
        plan["first_discharge_mw"] = first["discharge_mw"]
        plan["first_cost_yuan"] = first["expected_cost_yuan"]
    plan["solve_seconds"] = perf_counter() - started
    return plan


def main():
    issued_at = pd.Timestamp("2025-04-01 00:00")
    forecasts = pd.read_csv(
        ROOT / "results" / "forecast" / "april_forecasts.csv",
        parse_dates=["issued_at", "target_at"],
    )
    data = pd.read_csv(
        ROOT / "data" / "demo_hourly.csv", parse_dates=["timestamp"]
    ).set_index("timestamp")
    residuals = pd.read_csv(
        ROOT / "results" / "uncertainty" / "march_residual_paths.csv",
        parse_dates=["issued_at"],
    )

    day = forecasts.loc[forecasts["issued_at"] == issued_at].sort_values("target_at")
    assert len(day) == 24
    point = day["forecast_mw"].to_numpy()
    price = data.loc[day["target_at"], "energy_price_yuan_per_mwh"].to_numpy()
    scenarios = make_scenarios(point, issued_at, residuals)

    state = dict(initial_mwh=1.0, historical_peak_mw=0.0, terminal_mwh=1.0)
    deterministic = solve_dispatch(point, price, **state).iloc[0]
    free = solve_stochastic(scenarios, price, **state)
    fixed = solve_stochastic(scenarios, price, fixed_first=deterministic, **state)

    print(f"场景数量：{len(scenarios)}，每条 {scenarios.shape[1]} 小时")
    print("各场景负荷峰值 MW：", np.round(scenarios.max(axis=1), 4))
    for label, result in [("随机指令", free), ("固定为确定性指令", fixed)]:
        print(
            f"{label} | 当前充电 {result['charge_mw']:.4f} MW"
            f" | 当前放电 {result['discharge_mw']:.4f} MW"
            f" | 场景期望成本 {result['expected_cost_yuan']:,.2f} 元"
            f" | 耗时 {result['solve_seconds']:.2f} 秒"
        )


if __name__ == "__main__":
    main()
