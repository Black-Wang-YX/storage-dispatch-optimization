import unittest

import numpy as np
import storage_lp_24h as lp


def solve_case(capacity=lp.CAPACITY, soc=0.50):
    model = lp.build_model(
        "测试", lp.LOAD, lp.TOU_PRICE, capacity, lp.POWER, soc
    )
    cost, A_eq, b_eq, bounds = model[:4]
    res = lp.solve_lp(cost, A_eq, b_eq, bounds, "测试")
    return np.split(res.x, 4)  # 购电、充电、放电、段末能量


class TestStorageLP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 常规场景只求解一次，供多项检查复用
        cls.grid, cls.charge, cls.discharge, cls.energy = solve_case()

    def test_01_zero_capacity(self):
        grid, charge, discharge, energy = solve_case(capacity=0.0)
        np.testing.assert_allclose(grid, lp.LOAD, atol=lp.TOL, rtol=0)
        np.testing.assert_allclose([charge, discharge, energy], 0, atol=lp.TOL)

    def test_02_soc_bounds(self):
        for initial_soc in (0.21, 0.89):
            with self.subTest(initial_soc=initial_soc):
                _, _, _, energy = solve_case(soc=initial_soc)
                soc = energy / lp.CAPACITY
                self.assertTrue(np.all(soc >= lp.SOC_MIN - lp.TOL))
                self.assertTrue(np.all(soc <= lp.SOC_MAX + lp.TOL))

    def test_03_power_limits(self):
        for power in (self.charge, self.discharge):
            self.assertTrue(np.all(power >= -lp.TOL))
            self.assertTrue(np.all(power <= lp.POWER + lp.TOL))

    def test_04_power_balance(self):
        supplied = self.grid + self.discharge - self.charge
        np.testing.assert_allclose(supplied, lp.LOAD, atol=lp.TOL, rtol=0)

    def test_05_energy_balance_from_initial(self):
        e0 = 0.50 * lp.CAPACITY
        previous = np.r_[e0, self.energy[:-1]]
        expected = previous + (
            lp.ETA_CH * self.charge - self.discharge / lp.ETA_DIS
        ) * lp.DT
        np.testing.assert_allclose(self.energy, expected, atol=lp.TOL, rtol=0)

    def test_06_terminal_energy(self):
        self.assertAlmostEqual(
            self.energy[-1], 0.50 * lp.CAPACITY, delta=lp.TOL
        )

    def test_07_invalid_soc(self):
        with self.assertRaises(ValueError):
            solve_case(soc=0.91)

    def test_08_mismatched_price_length(self):
        # 24 段负荷只给了 1 段电价，应该拒绝
        with self.assertRaises(ValueError):
            lp.build_model(
                "电价长度错误", lp.LOAD, np.array([600.0]),
                lp.CAPACITY, lp.POWER, 0.50
            )


if __name__ == "__main__":
    unittest.main(argv=["test_storage_lp"], verbosity=2, exit=False)