"""Unit tests for the privacy accountant + noise-scale formulas.

These tests intentionally avoid importing torch so that they can be run as a
quick sanity check even before installing the heavy dependencies. Anything
involving Tensors lives in `test_shapes.py`.
"""

from __future__ import annotations

import math
import os
import sys
import unittest


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


from dpfl.privacy.accountant import (   # noqa: E402
    SimpleComposition,
    cumulative_budget,
    per_round_budget,
)


# Standalone implementations of the noise-scale formulas so we can verify the
# code without pulling in torch.
def _expected_sigma(eps_round: float, delta_round: float, C2: float) -> float:
    return 2.0 * C2 * math.sqrt(2.0 * math.log(1.25 / delta_round)) / eps_round


def _expected_b(eps_round: float, C1: float) -> float:
    return 2.0 * C1 / eps_round


class TestPerRoundBudget(unittest.TestCase):

    def test_uniform_split(self) -> None:
        out = per_round_budget(epsilon_total=10.0, rounds=5)
        self.assertAlmostEqual(out["epsilon_round"], 2.0)
        self.assertIsNone(out["delta_round"])

    def test_delta_split(self) -> None:
        out = per_round_budget(10.0, 5, delta_total=1e-3)
        self.assertAlmostEqual(out["delta_round"], 2e-4)

    def test_invalid_rounds(self) -> None:
        with self.assertRaises(ValueError):
            per_round_budget(1.0, 0)

    def test_invalid_epsilon(self) -> None:
        with self.assertRaises(ValueError):
            per_round_budget(-1.0, 5)

    def test_invalid_delta(self) -> None:
        with self.assertRaises(ValueError):
            per_round_budget(1.0, 5, delta_total=1.5)


class TestCumulativeBudget(unittest.TestCase):

    def test_cumulative(self) -> None:
        out = cumulative_budget(0.5, 1e-4, 4)
        self.assertAlmostEqual(out["epsilon_spent"], 2.0)
        self.assertAlmostEqual(out["delta_spent"], 4e-4)

    def test_no_delta(self) -> None:
        out = cumulative_budget(1.0, None, 3)
        self.assertAlmostEqual(out["delta_spent"], 0.0)


class TestSimpleCompositionState(unittest.TestCase):

    def test_gaussian_run(self) -> None:
        acc = SimpleComposition(epsilon_total=10.0, rounds=5,
                                mechanism="gaussian", delta_total=1e-4)
        self.assertAlmostEqual(acc.epsilon_round, 2.0)
        self.assertAlmostEqual(acc.delta_round, 2e-5)
        spent = acc.step()
        self.assertAlmostEqual(spent["epsilon_spent"], 2.0)
        self.assertAlmostEqual(spent["delta_spent"], 2e-5)
        for _ in range(4):
            spent = acc.step()
        self.assertAlmostEqual(spent["epsilon_spent"], 10.0)
        self.assertAlmostEqual(spent["delta_spent"], 1e-4)

    def test_laplace_no_delta(self) -> None:
        acc = SimpleComposition(epsilon_total=6.0, rounds=3, mechanism="laplace")
        self.assertAlmostEqual(acc.epsilon_round, 2.0)
        self.assertEqual(acc.delta_round, 0.0)

    def test_none_is_unbounded(self) -> None:
        acc = SimpleComposition(epsilon_total=1.0, rounds=5, mechanism="none")
        self.assertEqual(acc.epsilon_round, float("inf"))
        for _ in range(2):
            spent = acc.step()
        self.assertEqual(spent["epsilon_spent"], float("inf"))

    def test_invalid_mechanism(self) -> None:
        with self.assertRaises(ValueError):
            SimpleComposition(1.0, 1, "rdp")


class TestNoiseFormulas(unittest.TestCase):
    """Verify the closed-form noise scales used by `mechanisms.py`."""

    def test_gaussian_sigma_matches_dwork_roth(self) -> None:
        # Reproduce the expected sigma without importing torch.
        from dpfl.privacy.noise_formulas import gaussian_sigma   # noqa: WPS433
        for eps in [0.1, 0.5, 1.0, 2.0]:
            for delta in [1e-3, 1e-5]:
                for C in [0.5, 1.0, 2.0]:
                    got = gaussian_sigma(eps, delta, C)
                    want = _expected_sigma(eps, delta, C)
                    self.assertAlmostEqual(got, want, places=10,
                                           msg=f"eps={eps} delta={delta} C={C}")

    def test_laplace_scale_matches(self) -> None:
        from dpfl.privacy.noise_formulas import laplace_scale    # noqa: WPS433
        for eps in [0.1, 1.0, 5.0]:
            for C in [0.5, 1.0, 2.0]:
                got = laplace_scale(eps, C)
                want = _expected_b(eps, C)
                self.assertAlmostEqual(got, want, places=10,
                                       msg=f"eps={eps} C={C}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
