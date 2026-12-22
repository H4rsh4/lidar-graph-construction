"""Graph builders on the small and degenerate point sets that sparse LiDAR objects produce."""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.graphs.pointset import (  # noqa: E402
    EMPTY, FLAT, OK, TOO_FEW_POINTS, build_edges, calibrate_radius, delaunay_edges, knn_edges, radius_edges,
)
from src.models.dgcnn import DGCNNBackbone  # noqa: E402

RNG = np.random.default_rng(0)


def test_knn_degree_and_no_self_loops():
    pos = RNG.normal(size=(50, 3))
    e, status = knn_edges(pos, 20)
    assert status == OK and e.shape == (2, 50 * 20)
    assert not np.any(e[0] == e[1])
    assert np.all(np.bincount(e[1], minlength=50) == 20)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_knn_with_fewer_points_than_k(n):
    e, status = knn_edges(RNG.normal(size=(n, 3)), 20)
    assert status == OK and e.shape[1] == n * (n - 1)


def test_knn_single_point_and_duplicates():
    assert knn_edges(np.zeros((1, 3)), 20)[1] == EMPTY
    pos = np.zeros((6, 3))  # all identical
    e, status = knn_edges(pos, 3)
    assert status == OK and not np.any(e[0] == e[1]) and e.shape[1] == 18


def test_radius_matches_brute_force_and_caps():
    pos = RNG.uniform(size=(80, 3))
    e, _ = radius_edges(pos, 0.3, max_neighbors=None)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    expected = int(((d < 0.3) & ~np.eye(80, dtype=bool)).sum())
    assert e.shape[1] == expected
    capped, _ = radius_edges(pos, 10.0, max_neighbors=5)
    assert np.bincount(capped[1], minlength=80).max() == 5


def test_radius_empty_when_sparse():
    pos = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0]], dtype=float)
    e, status = radius_edges(pos, 1.0)
    assert status == EMPTY and e.shape == (2, 0)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_delaunay_needs_four_points(n):
    e, status = delaunay_edges(RNG.normal(size=(n, 3)))
    assert status == TOO_FEW_POINTS and e.shape == (2, 0)


def test_delaunay_flat_input_fails_without_joggle():
    flat = np.c_[RNG.uniform(size=(30, 2)), np.zeros(30)]
    assert delaunay_edges(flat)[1] == FLAT
    line = np.c_[np.linspace(0, 1, 10), np.zeros(10), np.zeros(10)]
    assert delaunay_edges(line)[1] == FLAT
    e, status = delaunay_edges(flat, joggle=True)  # joggle always triangulates
    assert status == OK and e.shape[1] > 0


def test_delaunay_tetrahedron_and_symmetry():
    tet = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    e, status = delaunay_edges(tet)
    assert status == OK and e.shape[1] == 12  # 6 undirected edges, both directions
    pos = RNG.normal(size=(100, 3))
    e, _ = delaunay_edges(pos)
    fwd = set(map(tuple, e.T))
    assert all((b, a) in fwd for a, b in fwd)


def test_calibrate_radius_hits_target_degree():
    sets = [RNG.uniform(size=(300, 3)) for _ in range(5)]
    eps = calibrate_radius(sets, k=20)
    degrees = [radius_edges(s, eps, max_neighbors=None)[0].shape[1] / len(s) for s in sets]
    assert 12 < np.mean(degrees) < 28


@pytest.mark.parametrize("graph", [{"type": "knn", "k": 20}, {"type": "radius", "epsilon": 0.4},
                                   {"type": "delaunay"}])
def test_backbone_handles_tiny_and_empty_graphs(graph):
    """Batch of objects with 1, 3 and 200 points: forward pass works, no NaNs."""
    from torch_geometric.data import Batch, Data

    data = []
    for n in (1, 3, 200):
        pos = RNG.normal(size=(n, 3)).astype(np.float32)
        e, _ = build_edges(pos, graph)
        data.append(Data(pos=torch.from_numpy(pos), edge_index=torch.from_numpy(e), y=torch.tensor([0])))
    model = DGCNNBackbone(num_classes=3).eval()
    out = model(Batch.from_data_list(data))
    assert out.shape == (3, 3) and torch.isfinite(out).all()
    # a batch where no object has any edge
    lone = Batch.from_data_list([Data(pos=torch.zeros(1, 3), edge_index=torch.zeros(2, 0, dtype=torch.long))] * 2)
    assert torch.isfinite(model(lone)).all()
