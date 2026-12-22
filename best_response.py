"""Agents' best response (Proposition 2.1) and the problem instance.

An agent in group g observes Pi_g w, and pays the cost (1/2) x_e^T A_g x_e for effort x_e.
Its best response is

    x_e^(g)(w) = A_g^{-1} C^T Pi_g w.

`Instance` bundles everything the principal needs: C, the cost matrices A_1, A_2,
the information projectors Pi_1, Pi_2, the desirability matrix Pi_D and the
ground-truth rule w*.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property

import numpy as np

_MATRIX_FIELDS = ("C", "A1", "A2", "Pi1", "Pi2", "PiD")


def numerical_rank(M: np.ndarray, rtol: float = 1e-10) -> int:
    s = np.linalg.svd(np.asarray(M, float), compute_uv=False)
    if s.size == 0 or s[0] == 0:
        return 0
    return int(np.sum(s > rtol * s[0]))


def nullspace(M: np.ndarray, rtol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of ker(M), as columns."""
    M = np.asarray(M, float)
    _, s, Vt = np.linalg.svd(M)
    r = 0 if (s.size == 0 or s[0] == 0) else int(np.sum(s > rtol * s[0]))
    return Vt[r:].T


def effort_map(C: np.ndarray, A_g: np.ndarray, Pi_g: np.ndarray) -> np.ndarray:
    """E_g = A_g^{-1} C^T Pi_g, so that x_e^(g)(w) = E_g w."""
    return np.linalg.solve(np.asarray(A_g, float), np.asarray(C, float).T @ np.asarray(Pi_g, float))


def best_response(w: np.ndarray, C: np.ndarray, A_g: np.ndarray, Pi_g: np.ndarray) -> np.ndarray:
    """Proposition 2.1: x_e^(g)(w) = A_g^{-1} C^T Pi_g w."""
    return effort_map(C, A_g, Pi_g) @ np.asarray(w, float)


@dataclass(frozen=True, eq=False)
class Instance:
    C: np.ndarray       # (d, d) contribution matrix, x' = x + C x_e
    A1: np.ndarray      # (d, d) cost matrix, group 1
    A2: np.ndarray      # (d, d) cost matrix, group 2
    Pi1: np.ndarray     # (d, d) information projector, group 1
    Pi2: np.ndarray     # (d, d) information projector, group 2
    PiD: np.ndarray     # (d, d) diagonal desirability matrix
    w_star: np.ndarray  # (d,)   ground-truth rule, in B(1)
    name: str = ""

    def __post_init__(self):
        for f in fields(self):
            if f.name == "name":
                continue
            arr = np.array(getattr(self, f.name), dtype=float, copy=True)
            arr.setflags(write=False)
            object.__setattr__(self, f.name, arr)
        d = self.w_star.shape[0]
        if self.w_star.shape != (d,):
            raise ValueError(f"w_star must be 1-D, got shape {self.w_star.shape}")
        for k in _MATRIX_FIELDS:
            if getattr(self, k).shape != (d, d):
                raise ValueError(f"{k} must be ({d},{d}), got {getattr(self, k).shape}")

    @property
    def d(self) -> int:
        return self.w_star.shape[0]

    def A(self, g: int) -> np.ndarray:
        return {1: self.A1, 2: self.A2}[g]

    def Pi(self, g: int) -> np.ndarray:
        return {1: self.Pi1, 2: self.Pi2}[g]

    def effort_map(self, g: int) -> np.ndarray:
        return effort_map(self.C, self.A(g), self.Pi(g))

    def effort(self, w: np.ndarray, g: int) -> np.ndarray:
        return self.effort_map(g) @ np.asarray(w, float)

    @cached_property
    def M(self) -> np.ndarray:
        """Desirable-effort gap matrix; see fairness_defs.disparity_matrix."""
        from fairness_defs import disparity_matrix
        return disparity_matrix(self)

    @cached_property
    def w_tilde(self) -> np.ndarray:
        """Welfare coefficient; see principal.welfare_coefficient."""
        from principal import welfare_coefficient
        return welfare_coefficient(self)

    def validate(self, tol: float = 1e-8, strict: bool = True) -> dict:
        """Check the model assumptions and return a report.

        With strict=True, raise ValueError listing every violated assumption.
        Pi_D must be diagonal with non-negative entries; zero entries (features
        whose improvement is not incentivized) are allowed.
        """
        problems = []

        def sym(X):
            return np.allclose(X, X.T, atol=tol)

        if not np.allclose(np.diag(self.C), 1.0, atol=tol):
            problems.append("C: diagonal is not all ones")
        if numerical_rank(self.C) < self.d:
            problems.append("C: singular")
        for g in (1, 2):
            A = self.A(g)
            if not sym(A):
                problems.append(f"A{g}: not symmetric")
            elif np.linalg.eigvalsh(A).min() <= tol:
                problems.append(f"A{g}: not positive definite")
            P = self.Pi(g)
            if not sym(P):
                problems.append(f"Pi{g}: not symmetric")
            if not np.allclose(P @ P, P, atol=tol):
                problems.append(f"Pi{g}: not idempotent")
        if not np.allclose(self.PiD, np.diag(np.diag(self.PiD)), atol=tol):
            problems.append("PiD: not diagonal")
        if np.diag(self.PiD).min() < -tol:
            problems.append("PiD: negative entry")
        norm_w = float(np.linalg.norm(self.w_star))
        if norm_w > 1 + tol:
            problems.append(f"w_star: ||w*|| = {norm_w:.6g} > 1")

        report = {
            "name": self.name,
            "d": self.d,
            "problems": problems,
            "norm_w_star": norm_w,
            "rank_Pi1": numerical_rank(self.Pi1),
            "rank_Pi2": numerical_rank(self.Pi2),
            "rank_M": numerical_rank(self.M),
            "dim_ker_M": self.d - numerical_rank(self.M),
            "norm_w_tilde": float(np.linalg.norm(self.w_tilde)),
        }
        if strict and problems:
            raise ValueError(f"invalid instance {self.name!r}: " + "; ".join(problems))
        return report
