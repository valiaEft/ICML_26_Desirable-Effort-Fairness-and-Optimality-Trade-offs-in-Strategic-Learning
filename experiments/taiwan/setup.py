"""TAIWAN instances (Section 5.2 and Appendix A.5).

Builds, for each population partition (Age, Education, Marriage) and each cost
configuration, a best_response.Instance with
  - C        from a 7-node causal graph (six features and the outcome) with unit
             edge weights, restricted to the six features,
  - Pi_1/2   rank-5 projectors onto each group's principal subspace,
  - Pi_D     desirable features: PAY_HISTORY, BILL_PAY, EDU,
  - w*       minus the logistic-regression coefficients on the standardized
             features (the label is 1 = default, so higher scores mean greater
             creditworthiness), projected onto B(1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from best_response import Instance
from causal_matrix import contribution_matrix_from_edges

DATA = Path(__file__).resolve().parents[2] / "data" / "taiwan" / "UCI_Credit_Card.csv"
LABEL = "default.payment.next.month"

FEATURES = ["PAY_HISTORY", "BILL_PAY", "AGE", "EDU", "SEX_MAR", "LIMIT_BAL"]
NODES = FEATURES + ["DEFAULT"]

# Causal graph adapted from Pitso et al.: every feature affects LIMIT_BAL and
# the outcome, and LIMIT_BAL affects the outcome. All weights are 1.
EDGES = {**{(f, "LIMIT_BAL"): 1.0 for f in FEATURES[:5]},
         **{(f, "DEFAULT"): 1.0 for f in FEATURES}}

DESIRABLE = ["PAY_HISTORY", "BILL_PAY", "EDU"]

SPLITS = ("Age", "Education", "Marriage")
COSTS = ("uniform", "nonuniform", "random")
K = 5  # rank of each group's projector

PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]


def load() -> pd.DataFrame:
    """Engineered features, the outcome and the raw columns used to form groups."""
    raw = pd.read_csv(DATA)
    raw.columns = raw.columns.str.strip()
    raw = raw.drop(columns=["ID"], errors="ignore").apply(pd.to_numeric, errors="coerce").dropna()
    limit = raw["LIMIT_BAL"].replace(0, np.nan)
    bill = raw[BILL].mean(axis=1)
    pay_ratio = (raw[PAYAMT].mean(axis=1) / bill.replace(0, np.nan)).fillna(0.0)
    util_ratio = (bill / limit).fillna(0.0)
    sex_mar, _ = pd.factorize(raw["SEX"].astype(int).astype(str) + "_"
                              + raw["MARRIAGE"].astype(int).astype(str))
    df = pd.DataFrame({
        "PAY_HISTORY": raw[PAY].mean(axis=1).to_numpy(),
        "BILL_PAY": (0.5 * util_ratio + 0.5 * pay_ratio).to_numpy(),
        "AGE": raw["AGE"].to_numpy(float),
        "EDU": raw["EDUCATION"].to_numpy(float),
        "SEX_MAR": sex_mar.astype(float),
        "LIMIT_BAL": raw["LIMIT_BAL"].to_numpy(float),
        LABEL: raw[LABEL].to_numpy(float),
        "AGE_RAW": raw["AGE"].to_numpy(float),
        "EDUCATION_RAW": raw["EDUCATION"].to_numpy(float),
        "MARRIAGE_RAW": raw["MARRIAGE"].to_numpy(float),
    })
    return df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def group_masks(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    young = (df["AGE_RAW"] <= 25).to_numpy()                       # <= 25 vs > 25 years old
    higher = df["EDUCATION_RAW"].isin([1, 2]).to_numpy()          # graduate school or university
    married = (df["MARRIAGE_RAW"] == 1).to_numpy()
    return {"Age": (young, ~young),
            "Education": (higher, ~higher),
            "Marriage": (married, ~married)}


def projector(X: np.ndarray, k: int = K) -> np.ndarray:
    """Pi = V_k V_k^T from the top-k right singular vectors of the rows of X (not centered)."""
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    V = Vt[:k].T
    return V @ V.T


def ground_truth(X_std: np.ndarray, y: np.ndarray) -> np.ndarray:
    clf = LogisticRegression(C=1.0, fit_intercept=True, max_iter=2000, solver="lbfgs",
                             random_state=0)
    clf.fit(X_std, (y >= 0.5).astype(int))
    # The label is 1 = default, so the fitted vector r points toward default risk.
    # Take w* = -r so that higher scores mean greater creditworthiness.
    w = -clf.coef_.reshape(-1).astype(float)
    return w / max(1.0, float(np.linalg.norm(w)))


def cost_matrices(name: str, d: int = len(FEATURES)) -> tuple[np.ndarray, np.ndarray]:
    if name == "uniform":
        return np.eye(d), np.eye(d)
    if name == "nonuniform":
        return 2 * np.eye(d), np.eye(d)                            # A_1 = 2 A_2 = 2I
    if name == "random":
        rng = np.random.default_rng(0)
        draws = [rng.standard_normal((d, d)) for _ in range(2)]
        return tuple(G @ G.T + np.eye(d) for G in draws)
    raise ValueError(f"unknown cost configuration {name!r}; choose from {COSTS}")


def instances() -> dict[tuple[str, str], Instance]:
    """{(split, costs): Instance} for every partition and cost configuration."""
    df = load()
    X = StandardScaler().fit_transform(df[FEATURES].to_numpy(float))
    w_star = ground_truth(X, df[LABEL].to_numpy(float))
    C = contribution_matrix_from_edges(NODES, EDGES, keep=FEATURES)
    PiD = np.diag([1.0 if f in DESIRABLE else 0.0 for f in FEATURES])
    P = {s: (projector(X[m1]), projector(X[m2])) for s, (m1, m2) in group_masks(df).items()}
    out = {}
    for costs in COSTS:
        A1, A2 = cost_matrices(costs)
        for s in SPLITS:
            out[(s, costs)] = Instance(C, A1, A2, P[s][0], P[s][1], PiD, w_star,
                                       name=f"TAIWAN | {s} | {costs}")
    return out
