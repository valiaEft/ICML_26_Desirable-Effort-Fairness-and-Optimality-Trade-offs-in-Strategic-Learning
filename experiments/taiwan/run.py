"""Solve the TAIWAN experiment and save every optimal value.

    python -m experiments.taiwan.run          (from the repository root)

Writes experiments/taiwan/results/taiwan_sweep.csv (optimal values under the
l1 discrepancy on beta = 0, 3/19, ..., 3) and taiwan_bounds.csv (the bounds of
Table 1, first row, for each partition and cost configuration).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bounds import basic_bounds
from principal import recovery_threshold, sweep

from . import setup

OUT = Path(__file__).resolve().parent / "results"
BETAS = np.linspace(0.0, 3.0, 20)
KIND = "l1"


def main() -> None:
    insts = setup.instances()
    frames, bounds = [], []
    for costs in setup.COSTS:
        group = {s: insts[(s, costs)] for s in setup.SPLITS}
        df = sweep(group, BETAS, kinds=[KIND])
        df = df.rename(columns={"instance": "split"})
        df.insert(1, "costs", costs)
        df["recovery_threshold"] = [recovery_threshold(group[s], o, KIND)
                                    for s, o in zip(df["split"], df["objective"])]
        frames.append(df)
        for s, inst in group.items():
            b = basic_bounds(inst)
            bounds.append({"split": s, "costs": costs, "acc_bound": b["acc"], "sw_bound": b["sw"],
                           "norm_w_star": float(np.linalg.norm(inst.w_star)),
                           "norm_w_tilde": float(np.linalg.norm(inst.w_tilde))})
        print(f"solved {costs:10s} {KIND}  ({len(df)} problems)")
    res = pd.concat(frames, ignore_index=True)
    bad = res[~res["status"].isin(["optimal", "optimal_inaccurate"])]
    if len(bad):
        raise RuntimeError(f"{len(bad)} problems were not solved to optimality")
    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "taiwan_sweep.csv", index=False)
    pd.DataFrame(bounds).to_csv(OUT / "taiwan_bounds.csv", index=False)
    print(f"wrote {OUT / 'taiwan_sweep.csv'} and {OUT / 'taiwan_bounds.csv'}")


if __name__ == "__main__":
    main()
