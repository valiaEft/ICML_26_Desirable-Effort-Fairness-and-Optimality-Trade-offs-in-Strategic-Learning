"""Worst-case upper bounds on the optimality loss (Table 1, first row).

For any convex feasible region (no further assumptions):

    accuracy loss        ACC(w_u*) - ACC(w_c*) <= 4 max(||w*||_2, 1)
    social welfare loss  SW(w_u*)  - SW(w_c*)  <= 2 ||w_tilde||_2

Both bounds hold for every beta, so they do not depend on beta.
"""

from __future__ import annotations

import numpy as np

from best_response import Instance


def basic_bounds(inst: Instance) -> dict:
    return {"acc": 4.0 * max(float(np.linalg.norm(inst.w_star)), 1.0),
            "sw": 2.0 * float(np.linalg.norm(inst.w_tilde))}
