"""End-to-end check of the KITTI object pipeline on a tiny synthetic object cache."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_objects import KittiObjectGraphs, ObjectCache, resolve_graph, split_indices  # noqa: E402

META = ("frame", "label_index", "split", "cls", "occluded", "truncated", "difficulty",
        "bbox_height", "range_m", "num_points", "h", "w", "l", "rotation_y")


def scan_line_object(rng, n, size):
    """Points on a few horizontal scan lines across a box, like a LiDAR return."""
    rings = max(1, min(6, n // 8))
    z = rng.choice(np.linspace(-size[2] / 2, size[2] / 2, rings), n)
    xy = rng.uniform(-0.5, 0.5, (n, 2)) * size[:2]
    return np.c_[xy, z].astype(np.float32), (z * 2).astype(np.float32)


def write_cache(path, n_frames=40, seed=0):
    rng = np.random.default_rng(seed)
    sizes = {0: np.array([4.0, 1.6, 1.5]), 1: np.array([0.6, 0.8, 1.7]), 2: np.array([1.8, 0.6, 1.7])}
    metas, pts, elev = [], [], []
    for f in range(n_frames):
        for k in range(4):
            cls = int(rng.choice(3, p=[0.6, 0.25, 0.15]))
            n = int(rng.choice([1, 2, 3, 6, 15, 40, 120, 700]))
            p, e = scan_line_object(rng, n, sizes[cls])
            pts.append(p); elev.append(e)
            metas.append({"frame": f, "label_index": k, "split": int(f >= 30), "cls": cls,
                          "occluded": int(rng.integers(0, 3)), "truncated": 0.0, "difficulty": 1,
                          "bbox_height": 30.0, "range_m": float(rng.uniform(5, 60)), "num_points": n,
                          "h": sizes[cls][2], "w": sizes[cls][1], "l": sizes[cls][0], "rotation_y": 0.0})
    offsets = np.concatenate([[0], np.cumsum([m["num_points"] for m in metas])])
    np.savez(path, points=np.concatenate(pts), elevation=np.concatenate(elev), offsets=offsets,
             **{k: np.array([m[k] for m in metas]) for k in META})


@pytest.fixture(scope="module")
def cache_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("kitti") / "objects.npz"
    write_cache(path)
    return path


def base_cfg(cache_path, tmp):
    cfg = yaml.safe_load(open(ROOT / "configs" / "kitti.yaml"))
    cfg.update(object_cache=str(cache_path), outputs_dir=str(tmp / "outputs"), epochs=1, batch_size=8,
               graph_workers=0, graph_cache_dir=str(tmp / "graphs"))
    return cfg


def test_splits_are_disjoint_by_frame(cache_path, tmp_path):
    cache = ObjectCache(cache_path)
    parts = {s: split_indices(cache, s) for s in ("train", "select", "test")}
    frames = {s: set(cache.meta["frame"][i]) for s, i in parts.items()}
    assert not (frames["train"] & frames["select"]) and not (frames["train"] & frames["test"])
    assert sum(len(i) for i in parts.values()) == len(cache)


@pytest.mark.parametrize("graph_type", ["knn", "radius", "delaunay"])
def test_dataset_graphs_and_cache(cache_path, tmp_path, graph_type):
    cfg = base_cfg(cache_path, tmp_path)
    cfg["graph"]["type"] = graph_type
    cache = ObjectCache(cache_path)
    graph = resolve_graph(cfg, cache)
    ds = KittiObjectGraphs(cache, "train", cfg, graph, augment=True, graph_cache_dir=tmp_path / "g")
    again = KittiObjectGraphs(cache, "train", cfg, graph, graph_cache_dir=tmp_path / "g")  # from disk
    assert len(list((tmp_path / "g").iterdir())) == 1
    for j in range(len(ds)):
        assert np.array_equal(ds.edges[j], again.edges[j]) and ds.status[j] == again.status[j]
        n = len(ds.pos[j])
        assert n == min(cache.meta["num_points"][ds.indices[j]], cfg["max_points"])
        assert np.linalg.norm(ds.pos[j], axis=1).max() <= 1 + 1e-5
        if graph_type == "delaunay" and n < 4:
            assert ds.status[j] == "too_few_points"
    item = ds[0]
    assert item.pos.shape[1] == 3 and item.edge_index.max() < len(item.pos) if item.edge_index.numel() else True


def test_augmentation_preserves_distances(cache_path, tmp_path):
    cfg = base_cfg(cache_path, tmp_path)
    cache = ObjectCache(cache_path)
    ds = KittiObjectGraphs(cache, "train", cfg, resolve_graph(cfg, cache), augment=True, graph_cache_dir=None)
    j = int(np.argmax([len(p) for p in ds.pos]))
    a = ds[j].pos.numpy()
    d0 = np.linalg.norm(ds.pos[j][:, None] - ds.pos[j][None], axis=-1)
    d1 = np.linalg.norm(a[:, None] - a[None], axis=-1)
    assert np.allclose(d0, d1, atol=1e-5)


@pytest.mark.parametrize("graph_type", ["knn", "radius", "delaunay"])
def test_train_script_runs(cache_path, tmp_path, graph_type):
    cfg = base_cfg(cache_path, tmp_path)
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    subprocess.run([sys.executable, "src/train_kitti.py", "--config", str(cfg_path), "--graph", graph_type,
                    "--device", "cpu"], cwd=ROOT, check=True, capture_output=True)
    run = Path(cfg["outputs_dir"]) / graph_type / "seed0"
    summary = json.load(open(run / "run.json"))
    assert summary["test_objects"] == len(split_indices(ObjectCache(cache_path), "test"))
    preds = np.genfromtxt(run / "test_predictions.csv", delimiter=",", names=True)
    assert len(preds) == summary["test_objects"]
