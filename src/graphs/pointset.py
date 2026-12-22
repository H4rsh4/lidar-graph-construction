"""Graph builders for one point set of any size.

Real LiDAR objects reach cases ModelNet never produces: one to three points, or returns
that all lie on one or two scan lines. Each builder here handles those cases explicitly
and returns a status, so a degenerate graph is counted rather than hidden.

Edges follow PyTorch Geometric's convention: ``edge_index[0]`` is the source (neighbour)
and ``edge_index[1]`` the target that aggregates its messages.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.spatial.distance import cdist

OK = "ok"
TOO_FEW_POINTS = "too_few_points"  # Delaunay: fewer than 4 points
FLAT = "flat"  # Delaunay: all points on one plane (or qhull could not start)
EMPTY = "empty"  # k-NN / radius: no edge at all (single point, or nothing within epsilon)

_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _empty() -> np.ndarray:
    return np.zeros((2, 0), dtype=np.int64)


def knn_edges(pos: np.ndarray, k: int) -> tuple[np.ndarray, str]:
    """Directed k-NN graph (each point gathers from its k nearest others).

    With n <= k points every point uses its n - 1 others, so the graph only vanishes
    for a single point.
    """
    n = len(pos)
    if n < 2:
        return _empty(), EMPTY
    k_eff = min(k, n - 1)
    _, idx = cKDTree(pos).query(pos, k=k_eff + 1)
    idx = idx.reshape(n, k_eff + 1)
    not_self = idx != np.arange(n)[:, None]
    # Duplicate points can push "self" out of the first k+1 hits, so pick the first
    # k_eff non-self entries per row instead of dropping column 0.
    order = np.argsort(~not_self, axis=1, kind="stable")[:, :k_eff]
    src = np.take_along_axis(idx, order, axis=1).reshape(-1)
    dst = np.repeat(np.arange(n), k_eff)
    return np.stack([src, dst]).astype(np.int64), OK


def radius_edges(pos: np.ndarray, eps: float, max_neighbors: int | None = 64) -> tuple[np.ndarray, str]:
    """Epsilon-ball graph with a fixed epsilon; optionally keep only the nearest
    ``max_neighbors`` inside the ball (as PyG's radius_graph does) to bound memory."""
    n = len(pos)
    if n < 2:
        return _empty(), EMPTY
    d = cdist(pos, pos)
    np.fill_diagonal(d, np.inf)
    within = d < eps
    if max_neighbors is not None and n - 1 > max_neighbors:
        kth = np.partition(d, max_neighbors - 1, axis=1)[:, max_neighbors - 1]
        within &= d <= kth[:, None]
    dst, src = np.nonzero(within)
    if len(src) == 0:
        return _empty(), EMPTY
    return np.stack([src, dst]).astype(np.int64), OK


def delaunay_edges(pos: np.ndarray, joggle: bool = False) -> tuple[np.ndarray, str]:
    """1-skeleton of the 3D Delaunay triangulation, both directions.

    A 3D triangulation needs at least 4 points that are not all on one plane. Without
    ``joggle`` such inputs return no edges and a status saying why. ``joggle=True``
    (qhull "QJ") perturbs the input so a triangulation always exists, but on flat input
    that triangulation is made of slivers.
    """
    n = len(pos)
    if n < 4:
        return _empty(), TOO_FEW_POINTS
    pos = np.asarray(pos, dtype=np.float64)
    if not joggle:
        sv = np.linalg.svd(pos - pos.mean(axis=0), compute_uv=False)
        if sv[0] == 0 or sv[2] <= 1e-9 * sv[0]:
            return _empty(), FLAT
    try:
        tri = Delaunay(pos, qhull_options="QJ" if joggle else None)
    except QhullError:
        return _empty(), FLAT
    s = tri.simplices
    pairs = np.concatenate([s[:, [i, j]] for i, j in _TET_EDGES])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    edges = np.concatenate([pairs, pairs[:, ::-1]]).T
    return edges.astype(np.int64), OK


def build_edges(pos: np.ndarray, graph: dict) -> tuple[np.ndarray, str]:
    """Dispatch on ``graph['type']`` in {knn, radius, delaunay}."""
    kind = graph["type"]
    if kind == "knn":
        return knn_edges(pos, int(graph.get("k", 20)))
    if kind == "radius":
        return radius_edges(pos, float(graph["epsilon"]), graph.get("max_neighbors", 64))
    if kind == "delaunay":
        return delaunay_edges(pos, bool(graph.get("joggle", False)))
    raise ValueError(f"unknown graph type {kind!r}")


def calibrate_radius(point_sets: list[np.ndarray], k: int = 20) -> float:
    """Epsilon that gives a mean degree of about k: the mean distance to each point's
    k-th nearest neighbour, over the given (well-sampled) point sets."""
    kth = []
    for pos in point_sets:
        if len(pos) > k:
            d, _ = cKDTree(pos).query(pos, k=k + 1)
            kth.append(d[:, k])
    if not kth:
        raise ValueError("no point set has more than k points; cannot calibrate epsilon")
    return float(np.concatenate(kth).mean())
