"""Figures 3 and 6 from the saved ADULT results (no re-solving).

    python -m experiments.adult.plot          (after experiments.adult.run)

Writes experiments/adult/figs/adult_l1_grid.pdf (Figure 3) and
adult_l2sq_grid.pdf (Figure 6). Rows: accuracy and social welfare; columns:
cost configurations; solid curves: beta-fair optima; dashed lines:
unconstrained optima.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from . import setup

HERE = Path(__file__).resolve().parent
COST_TITLE = {"uniform": "Uniform costs\n" + r"$A_1=A_2=I$",
              "nonuniform": "Nonuniform costs\n" + r"$A_1=I,\;A_2=2I$",
              "random": "Random SPD costs\n" + r"$A_2=2A_1$"}
OBJ_TITLE = {"acc": "Accuracy", "sw": "Social welfare"}
COLORS = dict(zip(setup.SPLITS, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
FIGURES = {"l1": "adult_l1_grid.pdf", "l2sq": "adult_l2sq_grid.pdf"}


def main() -> None:
    res = pd.read_csv(HERE / "results" / "adult_sweep.csv")
    out = HERE / "figs"
    out.mkdir(exist_ok=True)
    for kind, fname in FIGURES.items():
        # drawn at printed size: \linewidth of a 6.5in text block
        fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.6))
        for i, costs in enumerate(setup.COSTS):
            for j, obj in enumerate(("acc", "sw")):
                ax = axes[j, i]
                sub = res[(res.costs == costs) & (res.objective == obj) & (res.discrepancy == kind)]
                for s in setup.SPLITS:
                    g = sub[sub.split == s].sort_values("beta")
                    ax.plot(g.beta, g.value, lw=1.6, color=COLORS[s], label=s)
                    ax.axhline(g.unconstrained_value.iloc[0], color=COLORS[s], ls="--", lw=1.1)
                if j == 0:
                    ax.set_title(COST_TITLE[costs], fontsize=8.5)
                if i == 0:
                    ax.set_ylabel(OBJ_TITLE[obj], fontsize=9)
                ax.set_xlabel(r"$\beta$", fontsize=8.5, labelpad=1)
                ax.tick_params(labelsize=7.5)
                ax.grid(alpha=0.2)
        handles = [Line2D([], [], color=COLORS[s], lw=1.6, label=s) for s in setup.SPLITS]
        handles.append(Line2D([], [], color="gray", ls="--", lw=1.1, label="unconstrained"))
        fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=7.5,
                   handlelength=2.2, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(h_pad=0.6, w_pad=1.0, rect=(0, 0, 1, 0.94))
        fig.savefig(out / fname)
        plt.close(fig)
        print(f"wrote {out / fname}")


if __name__ == "__main__":
    main()
