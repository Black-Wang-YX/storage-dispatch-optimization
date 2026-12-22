from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog

from storage_lp_24h import (
    LOAD, TOU_PRICE, CAPACITY, POWER, TOL,
    build_model, evaluate_result,
)


def solve_case(name, price, enforce_exclusivity):
    n = LOAD.size
    cost, A_eq, b_eq, bounds, e0, emin, emax = build_model(
        name, LOAD, price, CAPACITY, POWER, soc_initial=0.50
    )

    extra_constraints = {}
    if enforce_exclusivity:
        cost = np.r_[cost, np.zeros(n)]
        A_eq = np.pad(A_eq, ((0, 0), (0, n)))
        bounds = bounds + [(0, 1)] * n

        A_ub = np.zeros((2 * n, 5 * n))
        b_ub = np.zeros(2 * n)

        for t in range(n):
            mode = 4 * n + t
            # 充电功率 <= POWER * 状态
            A_ub[2 * t, n + t] = 1.0
            A_ub[2 * t, mode] = -POWER

            # 放电功率 <= POWER * (1 - 状态)
            A_ub[2 * t + 1, 2 * n + t] = 1.0
            A_ub[2 * t + 1, mode] = POWER
            b_ub[2 * t + 1] = POWER

        extra_constraints = {
            "A_ub": A_ub,
            "b_ub": b_ub,
            "integrality": [0] * (4 * n) + [1] * n,
        }

    result = linprog(
        cost, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        method="highs", **extra_constraints,
    )
    if not result.success:
        raise RuntimeError(f"{name}: {result.message}")

    # 原校验函数接收购电、充电、放电、段末电量四组变量。
    dispatch = SimpleNamespace(x=result.x[:4 * n])
    (
        _, _, _, energy, _, baseline, total,
        power_error, energy_error, simultaneous,
    ) = evaluate_result(
        name, dispatch, LOAD, price, CAPACITY, e0, emin, emax
    )

    if enforce_exclusivity and simultaneous:
        raise RuntimeError(f"{name} 出现同时充放电：{simultaneous}")

    print(
        f"{name} | 基线 {baseline:,.2f} 元 | 成本 {total:,.2f} 元"
        f" | 期末 SOC {energy[-1] / CAPACITY:.1%}"
        f" | 同时充放电 {simultaneous}"
        f" | 功率误差 {power_error:.1e} | 电量误差 {energy_error:.1e}"
    )
    return total, simultaneous


if __name__ == "__main__":
    tou_lp, _ = solve_case("分时电价 LP", TOU_PRICE, False)
    tou_milp, _ = solve_case("分时电价 MILP", TOU_PRICE, True)

    negative_price = TOU_PRICE.copy()
    negative_price[:3] = -300.0
    neg_lp, neg_lp_simultaneous = solve_case("负电价 LP", negative_price, False)
    neg_milp, _ = solve_case("负电价 MILP", negative_price, True)

    assert abs(tou_lp - tou_milp) <= TOL, "常规分时电价成本不一致"
    assert neg_lp_simultaneous, "负电价 LP 未复现同时充放电"
    assert neg_lp <= neg_milp + TOL, "LP 成本高于 MILP，需检查模型"