"""Figures 4 and 7 from the saved TAIWAN results (no re-solving).

    python -m experiments.taiwan.plot          (after experiments.taiwan.run)

Writes experiments/taiwan/figs/
  - taiwan_accuracy_welfare_values.pdf (Figure 4): optimal accuracy and social
    welfare in beta-fair equilibria (solid) and unconstrained optima (dashed);
  - taiwan_losses_vs_bounds.pdf (Figure 7): realized losses of the same optima
    (solid) and the Table 1 first-row bounds 4 max(||w*||, 1) and 2 ||w_tilde||
    (dashed).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
COLS = [("uniform", r"Uniform costs  $A_1=A_2=I$"),
        ("nonuniform", r"Non-uniform costs  $A_1=2A_2=2I$"),
        ("random", "Random SPD costs")]
GROUPS = [("Age", "Age groups", "tab:blue", "o"),
          ("Education", "Education groups", "tab:green", "s"),
          ("Marriage", "Marriage groups", "tab:orange", "^")]


def _curve(res, costs, obj, split):
    return res[(res.costs == costs) & (res.objective == obj) & (res.split == split)].sort_values("beta")


def values_figure(res: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.2), sharex=True)
    for j, (costs, title) in enumerate(COLS):
        for i, obj in enumerate(["acc", "sw"]):
            a = ax[i, j]
            for split, _, col, m in GROUPS:
                d = _curve(res, costs, obj, split)
                a.plot(d.beta, d.value, color=col, marker=m, mfc="white", ms=4.5, lw=1.8)
                a.axhline(d.unconstrained_value.iloc[0], color=col, ls="--", lw=1.2)
            a.grid(alpha=.4)
            a.set_xlabel(r"fairness budget $\beta$")
        ax[0, j].set_title(title, fontsize=13)
    ax[0, 0].set_ylabel(r"accuracy  $-\|w-w^\star\|^2$", fontsize=12)
    ax[1, 0].set_ylabel("social welfare", fontsize=12)
    h = [Line2D([], [], color=col, marker=m, mfc="white", lw=1.8, label=lab) for _, lab, col, m in GROUPS]
    h.append(Line2D([], [], color="gray", ls="--", lw=1.2, label="unconstrained"))
    ax[0, 2].legend(handles=h, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def bounds_figure(res: pd.DataFrame, bnds: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.2), sharex=True)
    for j, (costs, title) in enumerate(COLS):
        for i, obj in enumerate(["acc", "sw"]):
            a = ax[i, j]
            for split, _, col, m in GROUPS:
                d = _curve(res, costs, obj, split)
                a.plot(d.beta, d.loss, color=col, marker=m, mfc="white", ms=4.5, lw=1.8)
                if obj == "sw":
                    b = bnds[(bnds.costs == costs) & (bnds.split == split)].iloc[0]
                    a.axhline(b.sw_bound, color=col, ls="--", lw=1.2)
            if obj == "acc":  # identical for all partitions (same w*)
                a.axhline(bnds[bnds.costs == costs].acc_bound.iloc[0], color="0.3", ls="--", lw=1.2)
            a.grid(alpha=.4)
            a.set_xlabel(r"fairness budget $\beta$")
        ax[0, j].set_title(title, fontsize=13)
    ax[0, 0].set_ylabel(r"accuracy loss  $\|w_c^\star-w^\star\|_2^2$", fontsize=11)
    ax[1, 0].set_ylabel(r"welfare loss  $h(w_u^\star)-h(w_c^\star)$", fontsize=11)
    h = [Line2D([], [], color=col, marker=m, mfc="white", lw=1.8, label=lab) for _, lab, col, m in GROUPS]
    h += [Line2D([], [], color="0.3", ls="--", lw=1.2, label=r"bound $4\max(\|w^\star\|_2,1)$"),
          Line2D([], [], color="0.6", ls="--", lw=1.2, label=r"bound $2\|\tilde w\|_2$ (per partition)")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=10, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res = pd.read_csv(HERE / "results" / "taiwan_sweep.csv")
    bnds = pd.read_csv(HERE / "results" / "taiwan_bounds.csv")
    out = HERE / "figs"
    out.mkdir(exist_ok=True)
    values_figure(res, out / "taiwan_accuracy_welfare_values.pdf")
    bounds_figure(res, bnds, out / "taiwan_losses_vs_bounds.pdf")
    print(f"wrote {out / 'taiwan_accuracy_welfare_values.pdf'} and {out / 'taiwan_losses_vs_bounds.pdf'}")


if __name__ == "__main__":
    main()
