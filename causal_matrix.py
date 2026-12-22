"""Contribution matrix C of a causal DAG (Definition 2.1).

Convention
----------
W[dst, src] is the weight of the edge src -> dst.

C[i, j] is the sum, over all directed paths j -> ... -> i, of the product of
the edge weights along the path, with C[i, i] = 1. Equivalently

    C = (I - W)^{-1} = I + W + W^2 + ...      (a finite sum, since W is nilpotent on a DAG)

Column j of C is the total effect on every feature of one unit of effort on
feature j, so that an agent who exerts effort x_e moves from x to x + C x_e.
"""

from __future__ import annotations

from typing import Hashable, Mapping, Sequence

import numpy as np


def adjacency(nodes: Sequence[Hashable],
              edges: Mapping[tuple[Hashable, Hashable], float]) -> np.ndarray:
    """Weighted adjacency matrix W from named edges.

    nodes : ordered node names; node k is row/column k.
    edges : {(src, dst): weight}.
    Returns W with W[dst, src] = weight.
    """
    idx = {n: k for k, n in enumerate(nodes)}
    if len(idx) != len(nodes):
        raise ValueError("duplicate node names")
    W = np.zeros((len(nodes), len(nodes)))
    for (src, dst), w in edges.items():
        if src not in idx or dst not in idx:
            raise KeyError(f"edge ({src!r}, {dst!r}) uses an unknown node")
        if src == dst:
            raise ValueError(f"self-loop on {src!r}")
        W[idx[dst], idx[src]] = float(w)
    return W


def is_acyclic(W: np.ndarray) -> bool:
    """True iff the support of W (edge src -> dst when W[dst, src] != 0) is a DAG."""
    W = np.asarray(W, float)
    remaining = set(range(W.shape[0]))
    while remaining:
        # a source of the remaining subgraph has no incoming edge from it
        sources = [i for i in remaining if not any(W[i, j] != 0 for j in remaining)]
        if not sources:
            return False
        remaining -= set(sources)
    return True


def contribution_matrix(W: np.ndarray) -> np.ndarray:
    """C = (I - W)^{-1} for a weighted DAG with W[dst, src] = weight."""
    W = np.asarray(W, float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"W must be square, got shape {W.shape}")
    if not is_acyclic(W):
        raise ValueError("graph has a directed cycle; Definition 2.1 needs a DAG")
    return np.linalg.inv(np.eye(W.shape[0]) - W)


def contribution_matrix_from_edges(nodes: Sequence[Hashable],
                                   edges: Mapping[tuple[Hashable, Hashable], float],
                                   keep: Sequence[Hashable] | None = None) -> np.ndarray:
    """C for a named graph, optionally restricted to the nodes in `keep` (in that order).

    Restricting after inversion keeps every path that passes through the
    dropped nodes; for a dropped sink (e.g. the outcome node) nothing is lost.
    """
    C = contribution_matrix(adjacency(nodes, edges))
    if keep is None:
        return C
    idx = {n: k for k, n in enumerate(nodes)}
    sel = [idx[n] for n in keep]
    return C[np.ix_(sel, sel)]
