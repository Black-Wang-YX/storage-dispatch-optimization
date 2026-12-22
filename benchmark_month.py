import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack

from compare_demand_24h import (
    DEMAND_RATE_YUAN_PER_MW,
    DEGRADATION_RATE_YUAN_PER_MWH,
)
from day_ahead import ROOT
from storage_lp_24h import CAPACITY, POWER, DT, TOL, build_model


def main():
    data = pd.read_csv(
        ROOT / "data" / "demo_hourly.csv", parse_dates=["timestamp"]
    ).set_index("timestamp").loc["2025-04"]
    assert len(data) == 720

    load = data["load_mw"].to_numpy()
    price = data["energy_price_yuan_per_mwh"].to_numpy()
    n = len(load)

    cost, A_eq, b_eq, bounds, _, _, _ = build_model(
        "整月全知", load, price, CAPACITY, POWER, soc_initial=0.50
    )
    # 保留模型的期末电量等于期初电量约束。
    cost[n:3 * n] = DEGRADATION_RATE_YUAN_PER_MWH * DT
    cost = np.r_[cost, DEMAND_RATE_YUAN_PER_MW]
    A_eq = hstack(
        [csr_matrix(A_eq), csr_matrix((len(b_eq), 1))], format="csr"
    )
    bounds = bounds + [(0, None)]

    # 每小时购电功率减去月度峰值变量 <= 0。
    rows = np.arange(n)
    A_ub = coo_matrix(
        (
            np.r_[np.ones(n), -np.ones(n)],
            (np.r_[rows, rows], np.r_[rows, np.full(n, 4 * n)]),
        ),
        shape=(n, 4 * n + 1),
    ).tocsr()

    result = linprog(
        cost, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=np.zeros(n),
        bounds=bounds, method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)

    grid, charge, discharge, energy = np.split(result.x[:4 * n], 4)
    simultaneous = int(np.sum((charge > TOL) & (discharge > TOL)))
    peak = float(grid.max())
    energy_bill = float(np.sum(grid * price) * DT)
    demand_bill = peak * DEMAND_RATE_YUAN_PER_MW
    degradation = float(np.sum(charge + discharge) * DT) * DEGRADATION_RATE_YUAN_PER_MWH
    total = energy_bill + demand_bill + degradation

    assert abs(energy[-1] - 1.0) <= TOL
    assert abs(total - result.fun) <= 1e-4

    label = "整月全知最优成本" if simultaneous == 0 else "整月全知成本下界"
    print(f"{label}：{total:,.2f} 元")
    print(f"月度峰值：{peak:.4f} MW")
    print(f"月末电量：{energy[-1]:.4f} MWh")
    print(f"同时充放电：{simultaneous} 小时")


if __name__ == "__main__":
    main()