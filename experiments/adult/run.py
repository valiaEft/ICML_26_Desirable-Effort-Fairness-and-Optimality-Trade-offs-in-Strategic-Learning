"""Solve the ADULT experiment and save every optimal value.

    python -m experiments.adult.run          (from the repository root)

Writes experiments/adult/results/adult_sweep.csv. For each cost configuration
and discrepancy, all three partitions share one beta grid: 61 uniform points on
[0, 1.15 * largest recovery threshold], 40 geometric points near 0, and the
recovery thresholds themselves.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import fairness_defs
from principal import OBJECTIVES, recovery_threshold, sweep

from . import setup

OUT = Path(__file__).resolve().parent / "results"


def beta_grid(insts, kind: str) -> np.ndarray:
    ths = [recovery_threshold(i, o, kind) for i in insts for o in OBJECTIVES]
    bmax = 1.15 * max(ths)
    return np.unique(np.concatenate([np.linspace(0, bmax, 61),
                                     np.geomspace(1e-4 * bmax, 0.15 * bmax, 40), ths]))


def main() -> None:
    insts = setup.instances()
    frames = []
    for costs in setup.COSTS:
        group = {s: insts[(s, costs)] for s in setup.SPLITS}
        for kind in fairness_defs.KINDS:
            df = sweep(group, beta_grid(group.values(), kind), kinds=[kind])
            df = df.rename(columns={"instance": "split"})
            df.insert(1, "costs", costs)
            df["recovery_threshold"] = [recovery_threshold(group[s], o, kind)
                                        for s, o in zip(df["split"], df["objective"])]
            frames.append(df)
            print(f"solved {costs:10s} {kind:4s}  ({len(df)} problems)")
    res = pd.concat(frames, ignore_index=True)
    bad = res[~res["status"].isin(["optimal", "optimal_inaccurate"])]
    if len(bad):
        raise RuntimeError(f"{len(bad)} problems were not solved to optimality")
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "adult_sweep.csv", index=False)
    print(f"wrote {OUT / 'adult_sweep.csv'}")


if __name__ == "__main__":
    main()
