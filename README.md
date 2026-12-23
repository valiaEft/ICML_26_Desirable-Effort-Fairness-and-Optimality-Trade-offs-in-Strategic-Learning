# Desirable Effort Fairness and Optimality Trade-offs in Strategic Learning

Code for the experiments in *Desirable Effort Fairness and Optimality Trade-offs in Strategic Learning* (ICML 2026, [arXiv:2510.19098](https://arxiv.org/abs/2510.19098)).

A principal deploys a linear scoring rule `w`. Agents in two groups learn about `w` from their peers, then invest effort that propagates through a causal graph. The principal maximizes accuracy or social welfare subject to a fairness constraint `Δ(w) ≤ β` on the gap in *desirable* effort between the groups. For every fairness budget `β`, the code solves the resulting convex program exactly and compares the result with the unconstrained optimum.

## Layout

```text
causal_matrix.py     contribution matrix C = (I - W)^{-1} of a weighted DAG
best_response.py     agents' best response x_e = A_g^{-1} C^T Pi_g w and the Instance container
fairness_defs.py     discrepancy matrix M and the fairness measures (l1, squared l2)
principal.py         the principal's problem: objectives, constrained/unconstrained optima, beta sweeps
bounds.py            upper bounds on the optimality loss (Table 1, first row)
data/adult/          ADULT dataset
data/taiwan/         TAIWAN (default of credit card clients) dataset
experiments/adult/   setup.py (instances), run.py (solve), plot.py (figures), results/, figs/
experiments/taiwan/  same structure
tests/               checks on the model and on every solved instance
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The results were produced with Python 3.13.1 and the pinned versions in `requirements.txt`. The convex programs are solved with CVXPY using the Clarabel solver.

## Reproducing the figures

Run from the repository root:

```bash
python -m experiments.adult.run      # solves every ADULT instance -> experiments/adult/results/
python -m experiments.adult.plot     # -> experiments/adult/figs/
python -m experiments.taiwan.run     # solves every TAIWAN instance -> experiments/taiwan/results/
python -m experiments.taiwan.plot    # -> experiments/taiwan/figs/
```

| Output file | Figure in the paper |
|---|---|
| `experiments/adult/figs/adult_l1_grid.pdf` | ADULT, l1 discrepancy (Section 5.1) |
| `experiments/adult/figs/adult_l2sq_grid.pdf` | ADULT, squared l2 discrepancy (appendix) |
| `experiments/taiwan/figs/taiwan_accuracy_welfare_values.pdf` | TAIWAN, optimal values (Section 5.2) |
| `experiments/taiwan/figs/taiwan_losses_vs_bounds.pdf` | TAIWAN, realized losses vs. upper bounds (appendix) |

The result files used for the paper are included, so the plotting scripts also run without re-solving. Each `run.py` stops with an error if any problem is not solved to optimality.

## Tests

```bash
python -m unittest discover tests
```

The tests check:

- the orientation of the causal matrix;
- the desirable coordinates;
- the welfare coefficient `w~`;
- the units of the squared-l2 budget.

For every partition and cost configuration they also check:

- feasibility and monotonicity in `β`;
- the closed-form optima at `β = 0`;
- each objective's recovery threshold;
- that the saved losses equal the unconstrained value minus the constrained value.

## Experimental setup

**Shared model.** Both experiments use the same modules for the model quantities:

- the contribution matrix `C`;
- the best responses and the discrepancy matrix `M`;
- the welfare coefficient `w~`;
- the objectives and the solver.

**Dataset-specific choices.** These live in each `setup.py` and are described in the paper's appendix:

| | ADULT | TAIWAN |
|---|---|---|
| Features | 8 SCM nodes, standardized; workclass and occupation coded by the first principal component of their one-hot columns | 6 engineered features, standardized |
| Causal graph | 17 weighted edges (fixed in `setup.py`) | unit-weight edges; outcome node removed after computing `C` |
| Desirable features | education, workclass, occupation | PAY_HISTORY, BILL_PAY, EDU |
| Partitions (group 1 first) | age ≤ 35; western country; at least high school | age ≤ 25; graduate school or university; married |
| Group projectors | rank 5, each group centered at its mean | rank 5, global standardization without group centering |
| Reference rule `w*` | logistic regression on the 8 features, projected onto the unit ball (stored in `setup.py`) | minus the logistic-regression coefficients for default, so higher scores mean greater creditworthiness |
| Costs | `A1 = A2 = I`; `A1 = I, A2 = 2I`; random `A2 = 2 A1` (seed 42) | `A1 = A2 = I`; `A1 = 2I, A2 = I`; two random SPD matrices (seed 0) |
| Discrepancies | l1 and squared l2 | l1 |

**ADULT reference rule.** The ADULT `w*` is stored as the vector used for the paper's figures. It was fit with an L2-regularized logistic regression (`C = 1`, lbfgs) on the eight SCM features, with these details:

- the label is income above 50K;
- the model was trained on a stratified 80% training split (`random_state = 0`) of the combined UCI training and test files;
- features were standardized with training-split statistics;
- the coefficient vector was rescaled to unit norm.

Re-running this procedure gives a vector with cosine similarity 0.9997 to the stored one. The comment above `W_STAR` in `experiments/adult/setup.py` lists every step.

## Data

- `data/adult/adult.csv`: the Adult dataset (Becker and Kohavi, 1996), UCI Machine Learning Repository, [doi:10.24432/C5XW20](https://doi.org/10.24432/C5XW20). Licensed under CC BY 4.0. This copy comes from OpenML (`adult`, version 2), which combines the UCI training and test files (48,842 rows).
- `data/taiwan/UCI_Credit_Card.csv`: the Default of Credit Card Clients dataset (Yeh, 2009), UCI Machine Learning Repository, [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H). Licensed under CC BY 4.0. This is a CSV copy of the UCI file (30,000 clients).
