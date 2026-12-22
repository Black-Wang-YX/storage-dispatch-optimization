import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

# 公共参数：容量 MWh，功率 MW，电价 元/MWh
DT = 1.0
CAPACITY = 2.0
POWER = 2.0
SOC_MIN, SOC_MAX = 0.20, 0.90
ETA_CH, ETA_DIS = 0.90, 0.90
TOL = 1e-7

LOAD = np.array([
    3.2, 3.0, 2.9, 2.8, 2.9, 3.1, 3.6, 4.2,
    4.8, 5.2, 5.4, 5.3, 5.0, 4.8, 4.9, 5.1,
    5.5, 6.0, 6.3, 6.1, 5.6, 4.8, 4.1, 3.6,
])

TOU_PRICE = np.array(
    [300] * 7 + [600] * 3 + [900] * 3 + [600] * 4
    + [900] * 4 + [600] * 2 + [300],
    dtype=float,
)
FLAT_PRICE = np.full(LOAD.size, 600.0)
OUT_DIR = Path(__file__).resolve().parent / "results" / "boundary_tests"

def solve_lp(cost, A_eq, b_eq, bounds, name):
    res = linprog(cost, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"{name}：{res.message}")
    return res

def build_model(name, load, price, capacity, power_limit, soc_initial):
    n = load.size
    if price.size != n:
        raise ValueError(
            f"{name}：负荷有 {n} 段，但电价有 {price.size} 段，长度必须一致"
        )

    emin, emax = capacity * SOC_MIN, capacity * SOC_MAX
    e0 = capacity * soc_initial  # SOC 比例 → MWh

    if capacity > 0 and not SOC_MIN <= soc_initial <= SOC_MAX:
        raise ValueError(f"{name}：初始 SOC 超出允许范围")
    if capacity == 0:
        power_limit = 0.0

    # 决策变量排列：[购电功率 | 充电功率 | 放电功率 | 段末储能量]
    cost = np.zeros(4 * n)
    cost[:n] = price * DT
    A_eq = np.zeros((2 * n + 1, 4 * n))
    b_eq = np.zeros(2 * n + 1)

    for t in range(n):
        # 功率平衡：购电 + 放电 - 充电 = 负荷
        A_eq[t, t] = 1
        A_eq[t, n + t] = -1
        A_eq[t, 2 * n + t] = 1
        b_eq[t] = load[t]

        # 能量递推：本段末能量 - 上段末能量 - 充电入库量 + 放电出库量 = 0
        row = n + t
        A_eq[row, n + t] = -ETA_CH * DT
        A_eq[row, 2 * n + t] = DT / ETA_DIS
        A_eq[row, 3 * n + t] = 1
        if t == 0:
            b_eq[row] = e0
        else:
            A_eq[row, 3 * n + t - 1] = -1

    # 期末储能量等于初始储能量
    A_eq[-1, -1] = 1
    b_eq[-1] = e0

    bounds = (
        [(0, None)] * n
        + [(0, power_limit)] * (2 * n)
        + [(emin, emax)] * n
    )
    return cost, A_eq, b_eq, bounds, e0, emin, emax
 
def evaluate_result(name, res, load, price, capacity, e0, emin, emax,expect_idle=False):
    grid, charge, discharge, energy = np.split(res.x, 4)

    # 从求解结果独立复算平衡误差和成本
    previous_energy = np.r_[e0, energy[:-1]]
    power_error = np.max(np.abs(grid + discharge - charge - load))
    energy_error = np.max(np.abs(
        energy - previous_energy
        - ETA_CH * charge * DT
        + discharge * DT / ETA_DIS
    ))
    baseline = float(np.sum(load * price * DT))
    total = float(np.sum(grid * price * DT))
    simultaneous = (np.flatnonzero((charge > TOL) & (discharge > TOL)) + 1).tolist()

    assert power_error <= TOL, f"{name}：功率不平衡"
    assert energy_error <= TOL, f"{name}：能量不平衡"
    assert np.all(energy >= emin - TOL) and np.all(energy <= emax + TOL), (
        f"{name}：储能量越界"
    )
    assert abs(energy[-1] - e0) <= TOL, f"{name}：期末储能量不等于初始值"
    assert total <= baseline + TOL, f"{name}：优化成本高于无储能基线"

    # A 和 B 额外检查：成本等于基线，且充电和放电各自为 0
    if expect_idle:
        assert abs(total - baseline) <= TOL, f"{name}：成本没有回到基线"
        assert max(np.max(np.abs(charge)), np.max(np.abs(discharge))) <= TOL, (
            f"{name}：发生了充放电"
        )

    # 零容量时 SOC 不适用：不除以零，CSV 对应列留空
    soc_pct = energy / capacity * 100 if capacity > 0 else None
    return (grid, charge, discharge, energy, soc_pct,baseline, total, power_error, energy_error, simultaneous,)

def run_case(name, load, capacity, power_limit, soc_initial, price, expect_idle=False):
    n = load.size

    cost, A_eq, b_eq, bounds, e0, emin, emax = build_model(
        name, load, price, capacity, power_limit, soc_initial
    )

    res = solve_lp(cost, A_eq, b_eq, bounds, name)
    (
        grid, charge, discharge, energy, soc_pct,
        baseline, total, power_error, energy_error, simultaneous,
    ) = evaluate_result(
        name, res, load, price, capacity, e0, emin, emax, expect_idle
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "时段", "负荷MW", "电价元每MWh", "购电MW",
            "充电MW", "放电MW", "段末储能MWh", "段末SOC百分比",
        ])
        for t in range(n):
            writer.writerow([
                t + 1, load[t], price[t], grid[t], charge[t], discharge[t],
                energy[t], "" if soc_pct is None else soc_pct[t],
            ])

    print(f"\n{name}：通过")
    print(f"无储能成本：{baseline:,.2f} 元；有储能成本：{total:,.2f} 元")
    print(f"最大功率平衡误差：{power_error:.2e} MW")
    print(f"最大电量平衡误差：{energy_error:.2e} MWh")
    if soc_pct is None:
        print("段末SOC范围、期末SOC：不适用（零容量）")
    else:
        print(f"段末SOC范围：{soc_pct.min():.1f}% 到 {soc_pct.max():.1f}%")
        print(f"期末SOC：{soc_pct[-1]:.1f}%")
    print(f"同时充放电时段：{simultaneous}")
    print(f"结果文件：{out}")

def main():
    run_case("A_zero_capacity", LOAD, 0.0, 0.0, 0.0, TOU_PRICE, expect_idle=True)
    run_case("B_flat_price", LOAD, CAPACITY, POWER, 0.50, FLAT_PRICE, expect_idle=True)
    run_case("C_near_min_soc", LOAD, CAPACITY, POWER, 0.21, TOU_PRICE)
    run_case("D_near_max_soc", LOAD, CAPACITY, POWER, 0.89, TOU_PRICE)
    run_case("compare_tou_soc50", LOAD, CAPACITY, POWER, 0.50, TOU_PRICE)

    # 换成 3 小时输入，不改任何模型公式
    test_load = np.array([3.0, 4.0, 5.0])
    test_price = np.array([600.0, 600.0, 600.0])
    run_case("test_custom_3h", test_load, CAPACITY, POWER, 0.50,
             test_price, expect_idle=True)


if __name__ == "__main__":
    main()