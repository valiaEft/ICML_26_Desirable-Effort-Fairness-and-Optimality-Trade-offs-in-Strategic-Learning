"""The principal's problem (Eqs. (2) and (3), Section 2.3): choose a rule in the unit ball B(1),

    unconstrained :  max_{w in B(1)} OBJ(w)                                    (Eq. (3))
    beta-fair     :  max_{w in B(1)} OBJ(w)   s.t.  Delta(w) <= beta,          (Eq. (2))

for the two objectives

    accuracy       ACC(w) = -||w - w*||_2^2                                  (Section 2.3)
    social welfare SW(w)  = <w_tilde, w>,
                   w_tilde = (C A_1^{-1} C^T Pi_1 + C A_2^{-1} C^T Pi_2)^T w*   (Lemma A.2)

SW drops the constant sum_g E[<x, w*>], which does not depend on w. Both
problems are convex for the discrepancies in fairness_defs, and the
beta-fair problem is solved with cvxpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

import fairness_defs
from best_response import Instance, nullspace

OBJECTIVES = ("acc", "sw")
DEFAULT_SOLVER = "CLARABEL"
_OK = ("optimal", "optimal_inaccurate")


def welfare_coefficient(inst: Instance) -> np.ndarray:
    """w_tilde = (C A_1^{-1} C^T Pi_1 + C A_2^{-1} C^T Pi_2)^T w*  (Lemma A.2)."""
    T = inst.C @ inst.effort_map(1) + inst.C @ inst.effort_map(2)
    return T.T @ inst.w_star


def objective_value(inst: Instance, w: np.ndarray, obj: str) -> float:
    w = np.asarray(w, float)
    if obj == "acc":
        diff = w - inst.w_star
        return -float(diff @ diff)
    if obj == "sw":
        return float(inst.w_tilde @ w)
    raise ValueError(f"unknown objective {obj!r}; choose from {OBJECTIVES}")


def unconstrained(inst: Instance, obj: str) -> np.ndarray:
    """Closed-form optimum over B(1): proj(w*) for ACC, w_tilde/||w_tilde|| for SW."""
    if obj == "acc":
        return inst.w_star / max(1.0, float(np.linalg.norm(inst.w_star)))
    if obj == "sw":
        n = float(np.linalg.norm(inst.w_tilde))
        return np.zeros(inst.d) if n == 0 else inst.w_tilde / n
    raise ValueError(f"unknown objective {obj!r}; choose from {OBJECTIVES}")


@dataclass
class Result:
    w: np.ndarray | None
    value: float
    delta: float
    status: str

    @property
    def ok(self) -> bool:
        return self.status in _OK


def constrained(inst: Instance, obj: str, kind: str, beta: float,
                solver: str = DEFAULT_SOLVER) -> Result:
    """max_{w in B(1)} OBJ(w)  s.t.  Delta(w) <= beta."""
    import cvxpy as cp

    if beta < 0:
        raise ValueError(f"beta must be >= 0, got {beta}")
    w = cp.Variable(inst.d)
    if obj == "acc":
        objective = cp.Minimize(cp.sum_squares(w - inst.w_star))
    elif obj == "sw":
        objective = cp.Maximize(inst.w_tilde @ w)
    else:
        raise ValueError(f"unknown objective {obj!r}; choose from {OBJECTIVES}")
    constraints = [cp.norm(w, 2) <= 1,
                   fairness_defs.cvx_constraint(inst.M, w, kind, beta)]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=solver)

    if prob.status not in _OK or w.value is None:
        return Result(None, float("nan"), float("nan"), prob.status)
    wv = np.asarray(w.value, float)
    return Result(wv, objective_value(inst, wv, obj),
                  fairness_defs.discrepancy(inst.M, wv, kind), prob.status)


def recovery_threshold(inst: Instance, obj: str, kind: str) -> float:
    """Smallest beta at which the unconstrained optimum is beta-fair: Delta(w_u*)."""
    return fairness_defs.discrepancy(inst.M, unconstrained(inst, obj), kind)


def perfect_fairness_optimum(inst: Instance, obj: str) -> np.ndarray:
    """Closed-form optimum at beta = 0, i.e. over ker(M) ∩ B(1) (Appendix A.4.1)."""
    K = nullspace(inst.M)
    if obj == "acc":
        return K @ (K.T @ inst.w_star)  # norm <= ||w*|| <= 1
    v = K @ (K.T @ inst.w_tilde)
    n = float(np.linalg.norm(v))
    return np.zeros(inst.d) if n == 0 else v / n


def sweep(instances: Mapping[str, Instance],
          betas: Iterable[float],
          objectives: Iterable[str] = OBJECTIVES,
          kinds: Iterable[str] = fairness_defs.KINDS,
          solver: str = DEFAULT_SOLVER) -> pd.DataFrame:
    """Solve the beta-fair problem on one shared beta grid.

    Returns one row per (instance, objective, discrepancy, beta).
    """
    betas = np.asarray(list(betas), float)
    if betas.ndim != 1 or betas.size == 0:
        raise ValueError("betas must be a non-empty 1-D grid")
    if np.any(betas < 0) or np.any(np.diff(betas) <= 0):
        raise ValueError("betas must be non-negative and strictly increasing")

    rows = []
    for name, inst in instances.items():
        inst.validate()
        for obj in objectives:
            val_u = objective_value(inst, unconstrained(inst, obj), obj)
            for kind in kinds:
                for beta in betas:
                    r = constrained(inst, obj, kind, float(beta), solver=solver)
                    rows.append({
                        "instance": name,
                        "objective": obj,
                        "discrepancy": kind,
                        "beta": float(beta),
                        "value": r.value,
                        "unconstrained_value": val_u,
                        "loss": val_u - r.value,
                        "delta": r.delta,
                        "status": r.status,
                    })
    return pd.DataFrame(rows)
