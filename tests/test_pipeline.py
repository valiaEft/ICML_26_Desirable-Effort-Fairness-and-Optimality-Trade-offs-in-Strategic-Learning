"""Checks on the code that produces the experiment figures.

    python -m unittest discover tests          (from the repository root)

Covers the causal-matrix orientation, the desirable coordinates, the welfare
coefficient, the units of the squared-l2 budget, and, for every partition and
cost configuration, feasibility, monotonicity, the closed-form optima at
beta = 0, each objective's recovery threshold and the saved loss columns.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from best_response import effort_map
from causal_matrix import contribution_matrix_from_edges
from fairness_defs import discrepancy
from principal import constrained, objective_value, recovery_threshold, unconstrained

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6


def _datasets():
    from experiments.adult import setup as adult
    from experiments.taiwan import setup as taiwan
    return {"ADULT": (adult, ("l1", "l2sq")), "TAIWAN": (taiwan, ("l1",))}


class TestCausalMatrix(unittest.TestCase):
    def test_single_edge(self):
        # an edge 1 -> 2 of weight a: effort on feature 1 moves feature 2 by a
        C = contribution_matrix_from_edges([1, 2], {(1, 2): 0.7})
        np.testing.assert_allclose(C[:, 0], [1.0, 0.7])
        np.testing.assert_allclose(C[:, 1], [0.0, 1.0])

    def test_path_weights_multiply(self):
        C = contribution_matrix_from_edges([1, 2, 3], {(1, 2): 0.5, (2, 3): 0.4})
        np.testing.assert_allclose(C[:, 0], [1.0, 0.5, 0.2])

    def test_cycle_rejected(self):
        with self.assertRaises(ValueError):
            contribution_matrix_from_edges([1, 2], {(1, 2): 1.0, (2, 1): 1.0})


class TestSetups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {name: (mod, kinds, mod.instances()) for name, (mod, kinds) in _datasets().items()}

    def test_desirable_coordinates(self):
        from experiments.adult import setup as adult
        from experiments.taiwan import setup as taiwan
        adult_inst = next(iter(self.data["ADULT"][2].values()))
        np.testing.assert_array_equal(np.flatnonzero(np.diag(adult_inst.PiD)), [4, 5, 6])
        self.assertEqual([adult.NODES[i] for i in (4, 5, 6)], ["edu_num", "workclass", "occupation"])
        tw_inst = next(iter(self.data["TAIWAN"][2].values()))
        self.assertEqual([taiwan.FEATURES[i] for i in np.flatnonzero(np.diag(tw_inst.PiD))],
                         ["PAY_HISTORY", "BILL_PAY", "EDU"])

    def test_model_quantities(self):
        for _, _, insts in self.data.values():
            for I in insts.values():
                I.validate()
                E1, E2 = effort_map(I.C, I.A1, I.Pi1), effort_map(I.C, I.A2, I.Pi2)
                np.testing.assert_allclose(E1, np.linalg.solve(I.A1, I.C.T @ I.Pi1))
                np.testing.assert_allclose(I.M, I.PiD @ (E1 - E2))
                np.testing.assert_allclose(I.w_tilde, (I.C @ E1 + I.C @ E2).T @ I.w_star)
                self.assertLessEqual(np.linalg.norm(I.w_star), 1 + 1e-12)

    def test_adult_pc_orientation(self):
        # the sign of the PC1 scores is fixed; the published Country accuracy losses at
        # beta = 0 change (0.420 / 0.304) if the occupation score is flipped
        from experiments.adult import setup as adult
        df = adult.load()
        X = adult.features(df)
        edu = df["education-num"].to_numpy(float)
        for col in (adult.NODES.index("workclass"), adult.NODES.index("occupation")):
            self.assertGreater(np.corrcoef(X[:, col], edu)[0, 1], 0)
        insts = self.data["ADULT"][2]
        for costs, published in (("uniform", 0.34257), ("nonuniform", 0.38936)):
            I = insts[("Country", costs)]
            r = constrained(I, "acc", "l1", 0.0)
            self.assertAlmostEqual(-r.value, published, delta=5e-5)

    def test_taiwan_score_is_creditworthiness(self):
        # label 1 = default; w* = -r, so more payment delay lowers the score
        I = next(iter(self.data["TAIWAN"][2].values()))
        self.assertLess(I.w_star[0], 0)

    def test_l2sq_budget_units(self):
        # an active squared-l2 constraint satisfies ||Mw||^2 = beta (not ||Mw|| = beta)
        for I in self.data["ADULT"][2].values():
            beta = 0.3 * discrepancy(I.M, I.w_star, "l2sq")
            r = constrained(I, "acc", "l2sq", beta)
            self.assertAlmostEqual(float(np.sum((I.M @ r.w) ** 2)), beta, delta=TOL)

    def test_endpoints(self):
        for name, (_, kinds, insts) in self.data.items():
            for key, I in insts.items():
                P_row = np.linalg.pinv(I.M) @ I.M
                P_ker = np.eye(I.d) - P_row
                for obj in ("acc", "sw"):
                    v_u = objective_value(I, unconstrained(I, obj), obj)
                    for kind in kinds:
                        with self.subTest(data=name, instance=key, obj=obj, kind=kind):
                            th = recovery_threshold(I, obj, kind)
                            betas = sorted({0.0, 0.25 * th, 0.5 * th, 0.99 * th, th, 1.5 * th})
                            vals = []
                            for b in betas:
                                r = constrained(I, obj, kind, b)
                                self.assertEqual(r.status, "optimal")
                                self.assertLessEqual(discrepancy(I.M, r.w, kind), b + TOL)
                                self.assertLessEqual(np.linalg.norm(r.w), 1 + TOL)
                                vals.append(r.value)
                            self.assertGreaterEqual(np.min(np.diff(vals)), -TOL)       # monotone
                            loss0 = v_u - vals[0]                                       # beta = 0
                            if obj == "acc":
                                expected = float(np.sum((P_row @ I.w_star) ** 2))
                            else:
                                expected = np.linalg.norm(I.w_tilde) - np.linalg.norm(P_ker @ I.w_tilde)
                            self.assertAlmostEqual(loss0, expected, delta=TOL)
                            self.assertLessEqual(v_u - vals[betas.index(th)], TOL)      # recovered
                            if th > 0:
                                self.assertGreater(v_u - vals[betas.index(0.99 * th)], 0)


class TestSavedResults(unittest.TestCase):
    def test_loss_columns(self):
        for path in [ROOT / "experiments/adult/results/adult_sweep.csv",
                     ROOT / "experiments/taiwan/results/taiwan_sweep.csv"]:
            with self.subTest(path=path.name):
                df = pd.read_csv(path)
                self.assertTrue((df.status == "optimal").all())
                np.testing.assert_allclose(df.loss, df.unconstrained_value - df.value, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
