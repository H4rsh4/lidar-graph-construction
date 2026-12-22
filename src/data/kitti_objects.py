"""KITTI object point clouds as a graph-classification dataset.

Splits follow KITTI's standard frame split: ``ImageSets/train.txt`` is divided by frame
into ``train`` (90%) and ``select`` (10%, used only to pick the checkpoint), and
``ImageSets/val.txt`` is the held-out ``test`` set, so no scan contributes objects to both
training and testing.

Each object is preprocessed once, deterministically:
  1. points are in the GT box frame (centre at the box centre, +X along its heading),
  2. objects with more than ``max_points`` points are randomly subsampled (seeded per object),
  3. ``normalize: unit_sphere`` re-centres on the point centroid and scales to radius 1,
     as for ModelNet, so the classifier must use shape rather than absolute size.

Graphs are built once per object and cached on disk. Training augmentations are
restricted to mirrors and small rotations about the vertical axis; these preserve all
pairwise distances, so every cached graph stays exact under augmentation.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from src.data.kitti import CLASSES
from src.graphs.pointset import build_edges, calibrate_radius

META_KEYS = (
    "frame", "label_index", "split", "cls", "occluded", "truncated", "difficulty",
    "bbox_height", "range_m", "num_points", "h", "w", "l", "rotation_y",
)
SPLIT_CODE = {"train": 0, "val": 1}


class ObjectCache:
    """Memory view of the ``.npz`` written by ``scripts/extract_kitti_objects.py``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        z = np.load(self.path)
        self.points = z["points"]
        self.elevation = z["elevation"]
        self.offsets = z["offsets"]
        self.meta = {k: z[k] for k in META_KEYS}

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def raw_points(self, i: int) -> np.ndarray:
        return self.points[self.offsets[i] : self.offsets[i + 1]]

    def raw_elevation(self, i: int) -> np.ndarray:
        return self.elevation[self.offsets[i] : self.offsets[i + 1]]


def split_indices(cache: ObjectCache, split: str, select_fraction: float = 0.1,
                  min_points: int = 1, seed: int = 0) -> np.ndarray:
    """Object indices for ``train`` / ``select`` / ``test`` (see module docstring)."""
    m = cache.meta
    keep = m["num_points"] >= min_points
    if split == "test":
        return np.nonzero(keep & (m["split"] == SPLIT_CODE["val"]))[0]
    train_frames = np.unique(m["frame"][m["split"] == SPLIT_CODE["train"]])
    rng = np.random.default_rng(seed)
    select_frames = rng.choice(train_frames, int(round(select_fraction * len(train_frames))), replace=False)
    in_select = np.isin(m["frame"], select_frames)
    base = keep & (m["split"] == SPLIT_CODE["train"])
    if split == "select":
        return np.nonzero(base & in_select)[0]
    if split == "train":
        return np.nonzero(base & ~in_select)[0]
    raise ValueError(f"unknown split {split!r}")


def preprocess(cache: ObjectCache, i: int, max_points: int, normalize: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (points, kept point indices) for object ``i`` after capping and normalising."""
    return prepare_points(cache.raw_points(i), max_points, normalize, seed=int(i))


def prepare_points(points: np.ndarray, max_points: int, normalize: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cap an object's box-frame points at ``max_points`` (seeded subsample) and normalise them.

    Shared by training and by anything that classifies new objects, so both see identical input.
    """
    pts = np.asarray(points, dtype=np.float64)
    keep = np.arange(len(pts))
    if len(pts) > max_points:
        keep = np.sort(np.random.default_rng(seed).choice(len(pts), max_points, replace=False))
        pts = pts[keep]
    if normalize == "unit_sphere":
        pts = pts - pts.mean(axis=0)
        scale = np.linalg.norm(pts, axis=1).max() if len(pts) else 0.0
        if scale > 0:
            pts = pts / scale
    elif normalize != "metric":
        raise ValueError(f"unknown normalize {normalize!r}")
    return pts.astype(np.float32), keep


def _build_one(args):
    pts, graph = args
    return build_edges(pts, graph)


def build_graphs(point_sets: list[np.ndarray], graph: dict, workers: int = 0):
    """Edges and status for every point set; Delaunay runs in a process pool."""
    jobs = [(p, graph) for p in point_sets]
    if workers and graph["type"] == "delaunay":
        with ProcessPoolExecutor(workers) as pool:
            return list(pool.map(_build_one, jobs, chunksize=256))
    return [_build_one(j) for j in jobs]


def resolve_graph(cfg: dict, cache: ObjectCache) -> dict:
    """Return the graph spec, calibrating radius epsilon on dense training objects if asked.

    Epsilon is set once from training objects that hit the ``max_points`` cap (so they all
    have the same sampling density after normalisation) to give a mean degree of about k.
    Sparser objects then get fewer neighbours, which is the radius graph's defining trait.
    """
    graph = dict(cfg["graph"])
    if graph["type"] == "radius" and graph.get("epsilon", "auto") == "auto":
        idx = split_indices(cache, "train", cfg.get("select_fraction", 0.1), cfg.get("min_points", 1))
        dense = idx[cache.meta["num_points"][idx] >= cfg["max_points"]][:200]
        sets = [preprocess(cache, int(i), cfg["max_points"], cfg["normalize"])[0] for i in dense]
        graph["epsilon"] = calibrate_radius(sets, int(graph.get("k", 20)))
    return graph


class KittiObjectGraphs(Dataset):
    """One split of KITTI objects with a fixed, precomputed graph per object."""

    def __init__(self, cache: ObjectCache, split: str, cfg: dict, graph: dict,
                 augment: bool = False, graph_cache_dir: str | Path | None = "from_config"):
        self.cache = cache
        self.split = split
        self.augment = augment
        self.graph = graph
        self.indices = split_indices(cache, split, cfg.get("select_fraction", 0.1), cfg.get("min_points", 1))
        self.rotate_deg = float(cfg.get("augment_rotate_deg", 15.0))

        processed = [preprocess(cache, int(i), cfg["max_points"], cfg["normalize"]) for i in self.indices]
        self.pos = [p for p, _ in processed]
        self.kept = [k for _, k in processed]
        self.labels = cache.meta["cls"][self.indices].astype(np.int64)

        # Self-loops are added when an item is loaded, so they share the cached graph.
        self.self_loops = bool(graph.get("self_loops", False))
        cached_graph = {k: v for k, v in graph.items() if k != "self_loops"}
        key = json.dumps({"graph": cached_graph, "split": split, "max_points": cfg["max_points"],
                          "normalize": cfg["normalize"], "min_points": cfg.get("min_points", 1),
                          "select_fraction": cfg.get("select_fraction", 0.1),
                          "cache": [cache.path.name, os.path.getsize(cache.path)]}, sort_keys=True)
        digest = hashlib.sha1(key.encode()).hexdigest()[:12]
        if graph_cache_dir == "from_config":
            graph_cache_dir = cfg.get("graph_cache_dir", "data/graphs")
        path = Path(graph_cache_dir) / f"{graph['type']}_{split}_{digest}.npz" if graph_cache_dir else None
        if path is not None and path.exists():
            z = np.load(path)
            edges, offsets, self.status = z["edges"], z["offsets"], list(z["status"])
            self.edges = [edges[:, offsets[j] : offsets[j + 1]] for j in range(len(self.indices))]
        else:
            built = build_graphs(self.pos, graph, workers=int(cfg.get("graph_workers", os.cpu_count() or 1)))
            self.edges = [e for e, _ in built]
            self.status = [s for _, s in built]
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                offsets = np.concatenate([[0], np.cumsum([e.shape[1] for e in self.edges])])
                np.savez(path, edges=np.concatenate(self.edges, axis=1), offsets=offsets,
                         status=np.array(self.status))

    def __len__(self) -> int:
        return len(self.indices)

    def class_counts(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=len(CLASSES))

    def __getitem__(self, j: int) -> Data:
        pos = torch.from_numpy(self.pos[j])
        if self.augment:
            pos = _random_isometry(pos, self.rotate_deg)
        edge_index = torch.from_numpy(self.edges[j])
        if self.self_loops:
            # Each point also messages itself (as in the original DGCNN, whose k-NN includes the
            # point), so an object with no edges degrades to a per-point MLP + max-pool (PointNet)
            # instead of a constant output.
            loops = torch.arange(len(pos)).repeat(2, 1)
            edge_index = torch.cat([edge_index, loops], dim=1)
        return Data(pos=pos, edge_index=edge_index,
                    y=torch.tensor([self.labels[j]]), obj=torch.tensor([int(self.indices[j])]))


def _random_isometry(pos: torch.Tensor, max_deg: float) -> torch.Tensor:
    """Random mirror in X and Y plus a rotation about Z: distances are preserved."""
    sx = 1.0 if torch.rand(()) < 0.5 else -1.0
    sy = 1.0 if torch.rand(()) < 0.5 else -1.0
    theta = float(np.radians((torch.rand(()).item() * 2 - 1) * max_deg))
    c, s = np.cos(theta), np.sin(theta)
    rot = torch.tensor([[c * sx, -s * sy, 0.0], [s * sx, c * sy, 0.0], [0.0, 0.0, 1.0]], dtype=pos.dtype)
    return pos @ rot.T
