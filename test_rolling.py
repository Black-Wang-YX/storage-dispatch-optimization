import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from compare_rolling import evening_stress, peak_events
from forecast_demo import make_demo_data, make_forecast_examples
from day_ahead import solve_dispatch
from settlement import settle
from stochastic_dispatch import COST_TOL_YUAN, solve_stochastic


class TestPeakTiebreak(unittest.TestCase):
    def test_equal_peaks_share_available_energy(self):
        # 历史峰值足够高，两个峰价小时可分配的总放电量为 1.26 MWh。
        scenarios = np.array([[6.0, 6.0], [5.8, 5.8]])
        result = solve_stochastic(scenarios, [900, 900], 1.8, 7.0, peak_tiebreak=True)
        self.assertAlmostEqual(result["discharge_mw"], 0.63, places=6)
        self.assertLessEqual(result["expected_cost_yuan"], result["first_cost_yuan"] + COST_TOL_YUAN)

    def test_immediate_peak_still_gets_full_discharge(self):
        result = solve_stochastic(np.array([[7.0, 4.0]]), [900, 900], 1.8, 5.0,
                                  peak_tiebreak=True)
        self.assertAlmostEqual(result["discharge_mw"], 1.26, places=6)

    def test_isolated_peak_skips_second_solve(self):
        result = solve_stochastic(np.array([[6.0, 5.0, 6.0]]), [900, 600, 900],
                                  1.8, 7.0, peak_tiebreak=True)
        self.assertEqual(result["selection"], "skipped")
        self.assertEqual(result["discharge_mw"], result["first_discharge_mw"])

    def test_second_solve_failure_uses_first_plan(self):
        solver = pyo.SolverFactory("appsi_highs")
        solve = solver.solve

        def fail_secondary(model, **kwargs):
            if hasattr(model, "secondary"):
                raise RuntimeError("模拟次目标求解失败")
            return solve(model, **kwargs)

        with patch.object(solver, "solve", side_effect=fail_secondary), \
                patch("stochastic_dispatch.pyo.SolverFactory", return_value=solver):
            result = solve_stochastic(np.array([[6.0, 6.0]]), [900, 900], 1.8, 7.0,
                                      peak_tiebreak=True)
        self.assertEqual(result["selection"], "solver_error")
        self.assertEqual(result["discharge_mw"], result["first_discharge_mw"])
        self.assertEqual(result["expected_cost_yuan"], result["first_cost_yuan"])


class TestRollingComparison(unittest.TestCase):
    def test_peak_events_support_non_forecast_strategies(self):
        log = pd.DataFrame({
            "timestamp": pd.date_range("2025-05-01", periods=2, freq="h"),
            "charge_mw": [0., 0.], "discharge_mw": [0., 0.],
            "actual_load_mw": [4., 5.], "grid_mw": [4., 5.],
            "peak_so_far_mw": [4., 5.], "energy_end_mwh": [1., 1.],
        })
        day = log.assign(forecast_mw=[4.1, 4.7])
        events = peak_events("原预测", {"无储能": log, "规则调度": log, "日前 MILP": day})
        self.assertEqual([r["预测负荷MW"] for r in events], [None, None, 4.7])
        self.assertTrue(all(r["决策前峰值MW"] == 4. for r in events))

    def test_holdout_features_exclude_current_and_future_load(self):
        data = make_demo_data("2025-04-20", "2025-05-03", seed=3)
        issue = pd.Timestamp("2025-05-01")
        def features(frame):
            examples = make_forecast_examples(frame)
            return examples.loc[examples.issued_at == issue].drop(columns="actual_mw")
        before = features(data)
        data.loc[data.timestamp >= issue, "load_mw"] += 10
        self.assertEqual(len(before), 24)
        pd.testing.assert_frame_equal(before, features(data))

    def test_margin_affects_peak_only(self):
        # 平价下可不动，增加 0.2 MW 裕度后第一段需削减 0.1 MW。
        args = dict(load_mw=[5.9, 4.0], price=[600, 600], initial_mwh=1.0,
                    historical_peak_mw=6.0, terminal_mwh=1.0)
        base = solve_dispatch(**args)
        protected = solve_dispatch(**args, peak_margin_mw=0.2)
        self.assertAlmostEqual(base.loc[0, "discharge_mw"], 0.0)
        self.assertAlmostEqual(protected.loc[0, "discharge_mw"], 0.1)
        self.assertAlmostEqual(protected.loc[0, "planned_grid_mw"], 5.8)
        self.assertAlmostEqual(protected.loc[1, "energy_end_mwh"], 1.0)

    def test_stress_uses_target_hour(self):
        frame = pd.DataFrame({
            "issued_at": pd.Timestamp("2025-04-01 15:00"),
            "target_at": pd.date_range("2025-04-01 16:00", periods=6, freq="h"),
            "forecast_mw": [5.0] * 6,
        })
        stressed = evening_stress(frame)
        np.testing.assert_allclose(stressed["forecast_mw"], [5, 4.8, 4.8, 4.8, 4.8, 5])
        self.assertTrue(frame["forecast_mw"].eq(5).all())


class TestSettlement(unittest.TestCase):
    def setUp(self):
        times = pd.date_range("2025-04-01", periods=2, freq="h")
        self.load = pd.Series([3.0, 5.0], index=times)
        self.price = pd.Series([300, 900], index=times)
        self.log = pd.DataFrame({
            "timestamp": times, "actual_load_mw": [3.0, 5.0],
            "charge_mw": [0.5, 0.0], "discharge_mw": [0.0, 0.405],
            "grid_mw": [3.5, 4.595], "energy_end_mwh": [1.45, 1.0],
            "peak_so_far_mw": [3.5, 4.595], "energy_cost_yuan": [1050.0, 4135.5],
            "degradation_cost_yuan": [10.0, 8.1],
        })

    def test_bill_counts_peak_once(self):
        bill = settle(self.log, self.load, self.price)
        self.assertAlmostEqual(bill["综合成本元"], 5185.5 + 4.595 * 30000 + 18.1)

    def test_offsetting_billing_errors(self):
        self.log["energy_cost_yuan"] += [1.0, -1.0]
        with self.assertRaisesRegex(ValueError, "费用复算"):
            settle(self.log, self.load, self.price)

    def test_corrupt_log_is_rejected(self):
        for col, value, reason in [
            ("discharge_mw", 0.1, "同时充放电"),
            ("energy_end_mwh", 1.0, "电量递推"),
            ("grid_mw", np.nan, "无效数值"),
            ("timestamp", self.log.loc[1, "timestamp"], "逐行对齐"),
        ]:
            with self.subTest(col=col):
                broken = self.log.copy()
                broken.loc[0, col] = value
                with self.assertRaisesRegex(ValueError, reason):
                    settle(broken, self.load, self.price)
