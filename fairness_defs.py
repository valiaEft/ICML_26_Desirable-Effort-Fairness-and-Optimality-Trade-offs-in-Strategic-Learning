"""Desirable-effort fairness (Section 2.3, Examples 3.1 and 3.2).

The gap in desirable effort between the two groups under rule w is

    Pi_D (x_e^(1)(w) - x_e^(2)(w)) = M w,
    M = Pi_D (A_1^{-1} C^T Pi_1 - A_2^{-1} C^T Pi_2),

and a rule is beta-fair when Delta(w) <= beta, with

    'l1'   : Delta(w) = ||M w||_1        (Example 3.1)
    'l2sq' : Delta(w) = ||M w||_2^2      (Example 3.2)
"""

from __future__ import annotations

import numpy as np

KINDS = ("l1", "l2sq")


def disparity_matrix(inst) -> np.ndarray:
    """M = Pi_D (A_1^{-1} C^T Pi_1 - A_2^{-1} C^T Pi_2) for a best_response.Instance."""
    return inst.PiD @ (inst.effort_map(1) - inst.effort_map(2))


def discrepancy(M: np.ndarray, w: np.ndarray, kind: str) -> float:
    """Delta(w) for the given discrepancy kind."""
    Mw = np.asarray(M, float) @ np.asarray(w, float)
    if kind == "l1":
        return float(np.abs(Mw).sum())
    if kind == "l2sq":
        return float(Mw @ Mw)
    raise ValueError(f"unknown discrepancy {kind!r}; choose from {KINDS}")


def cvx_constraint(M: np.ndarray, w, kind: str, beta: float):
    """The constraint Delta(w) <= beta as a cvxpy constraint on the variable w.

    'l2sq' is passed to the solver as ||M w||_2 <= sqrt(beta). This is the same
    set as ||M w||_2^2 <= beta, but the solver tolerance then applies to ||M w||
    and not to its square (at beta = 0 the squared form would let ||M w||
    reach about sqrt(tolerance)).
    """
    import cvxpy as cp
    if kind == "l1":
        return cp.norm1(M @ w) <= float(beta)
    if kind == "l2sq":
        return cp.norm(M @ w, 2) <= float(np.sqrt(beta))
    raise ValueError(f"unknown discrepancy {kind!r}; choose from {KINDS}")
