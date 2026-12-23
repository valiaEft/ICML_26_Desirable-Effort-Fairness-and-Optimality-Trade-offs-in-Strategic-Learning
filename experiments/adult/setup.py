"""ADULT instances (Section 5.1 and Appendix A.4).

Builds, for each population partition (Age, Country, Education) and each cost
configuration, a best_response.Instance with
  - C        from an 8-node causal graph with fixed edge weights,
  - Pi_1/2   rank-5 projectors onto each group's principal subspace,
  - Pi_D     desirable features: education, workclass, occupation,
  - w*       the ground-truth rule (logistic regression, projected onto B(1)).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from best_response import Instance
from causal_matrix import contribution_matrix_from_edges

DATA = Path(__file__).resolve().parents[2] / "data" / "adult" / "adult.csv"

NODES = ["sex", "age", "western", "married", "edu_num", "workclass", "occupation", "hours"]

# Causal graph (edge src -> dst with its weight), following prior work on ADULT.
EDGES = {
    ("sex", "married"): 0.7095693498571635,
    ("sex", "edu_num"): 0.9302044618221774,
    ("sex", "workclass"): 0.6348999931723384,
    ("sex", "hours"): 0.6923080891850031,
    ("age", "edu_num"): 0.685308620613744,
    ("age", "workclass"): 0.9480579390302146,
    ("age", "occupation"): 0.7837243571439553,
    ("age", "hours"): 0.5069420434095068,
    ("western", "married"): 0.8506161913602179,
    ("western", "edu_num"): 0.7835972487871987,
    ("western", "workclass"): 0.8526828432972258,
    ("western", "occupation"): 0.6331689761992734,
    ("western", "hours"): 0.9977679486313689,
    ("married", "hours"): 0.9846682710209841,
    ("edu_num", "workclass"): 0.8859234212700555,
    ("edu_num", "occupation"): 0.7177516092594001,
    ("edu_num", "hours"): 0.7484335875845558,
}

DESIRABLE = ["edu_num", "workclass", "occupation"]

# Ground-truth rule w*, stored as used for the paper's figures. It was fit in the original
# ADULT notebook as follows:
#   - data: UCI adult.data + adult.test, rows with missing values in the eight SCM
#     variables dropped; label 1 = income >50K;
#   - features in NODES order: sex (male = 1), age, western, married (Married-civ-spouse
#     or Married-AF-spouse), education-num, PC1 score of one-hot workclass, PC1 score of
#     one-hot occupation, hours-per-week;
#   - 80/20 train/test split stratified by label (random_state = 0), features
#     standardized with the training mean and standard deviation;
#   - LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=5000), fit on
#     the training split;
#   - w* = coef / ||coef||_2, since ||coef||_2 > 1 (projection onto B(1)).
# Re-running that procedure gives a vector with cosine similarity 0.9997 to this one.
W_STAR = np.array([0.03446963, 0.27042602, 0.08781106, 0.72027963, 0.57990131,
                   -0.05836524, 0.08343161, 0.22916199])

WESTERN = {"United-States", "Outlying-US(Guam-USVI-etc)", "Canada", "England", "Ireland",
           "Scotland", "Germany", "France", "Italy", "Portugal", "Netherlands",
           "Holand-Netherlands"}
EDU_BELOW_HS = {"Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th"}

SPLITS = ("Age", "Country", "Education")
COSTS = ("uniform", "nonuniform", "random")
K = 5  # rank of each group's projector


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.strip()
    return df.dropna(subset=["age", "native-country", "education"]).reset_index(drop=True)


def _first_pc(df: pd.DataFrame, column: str) -> np.ndarray:
    """Standardized first principal-component score of a one-hot encoded categorical column.

    The SVD fixes a singular vector only up to sign, so the score is oriented to
    correlate positively with education-num. This is the orientation used for the
    paper's figures and for fitting W_STAR; with the opposite sign the results change.
    """
    Xb = pd.get_dummies(df[column], dtype=float).sort_index(axis=1).to_numpy()
    Xb = Xb - Xb.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xb, full_matrices=False)
    s = Xb @ Vt[0]
    if np.corrcoef(s, df["education-num"].to_numpy(float))[0, 1] < 0:
        s = -s
    return (s - s.mean()) / (s.std() or 1.0)


def features(df: pd.DataFrame) -> np.ndarray:
    """(n, 8) standardized feature matrix, columns in NODES order."""
    X = np.column_stack([
        (df["sex"] == "Male").to_numpy(float),
        df["age"].to_numpy(float),
        df["native-country"].isin(WESTERN).to_numpy(float),
        df["marital-status"].astype(str).str.startswith("Married").to_numpy(float),
        df["education-num"].to_numpy(float),
        _first_pc(df, "workclass"),
        _first_pc(df, "occupation"),
        df["hours-per-week"].to_numpy(float),
    ])
    sd = X.std(0)
    sd[sd == 0] = 1.0
    return (X - X.mean(0)) / sd


def group_masks(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    age = df["age"].to_numpy(float)
    west = df["native-country"].isin(WESTERN).to_numpy()
    below_hs = df["education"].isin(EDU_BELOW_HS).to_numpy()
    return {"Age": (age <= 35, age > 35),
            "Country": (west, ~west),
            "Education": (~below_hs, below_hs)}


def projector(X: np.ndarray, k: int = K) -> np.ndarray:
    """Pi = V_k V_k^T from the top-k right singular vectors of the centered rows of X."""
    Xc = X - X.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    V = Vt[:k].T
    return V @ V.T


def cost_matrices(name: str, d: int = len(NODES)) -> tuple[np.ndarray, np.ndarray]:
    if name == "uniform":
        return np.eye(d), np.eye(d)
    if name == "nonuniform":
        return np.eye(d), 2 * np.eye(d)
    if name == "random":
        G = np.random.default_rng(42).normal(size=(d, d))
        S = G.T @ G + 0.5 * np.eye(d)
        return S, 2 * S
    raise ValueError(f"unknown cost configuration {name!r}; choose from {COSTS}")


def instances() -> dict[tuple[str, str], Instance]:
    """{(split, costs): Instance} for every partition and cost configuration."""
    df = load()
    X = features(df)
    C = contribution_matrix_from_edges(NODES, EDGES)
    PiD = np.diag([1.0 if n in DESIRABLE else 0.0 for n in NODES])
    w_star = W_STAR / max(1.0, float(np.linalg.norm(W_STAR)))
    P = {s: (projector(X[m1]), projector(X[m2])) for s, (m1, m2) in group_masks(df).items()}
    out = {}
    for costs in COSTS:
        A1, A2 = cost_matrices(costs)
        for s in SPLITS:
            out[(s, costs)] = Instance(C, A1, A2, P[s][0], P[s][1], PiD, w_star,
                                       name=f"ADULT | {s} | {costs}")
    return out
