"""Classify every tracked object of a KITTI raw drive with each graph's trained model.

For each frame, every Car / Pedestrian / Cyclist track is cut out of the scan, prepared exactly as
in training (``prepare_points``), given a k-NN, radius and Delaunay graph, and classified by the
model trained on that graph. The models, the radius epsilon and every preprocessing setting come
from the training run's ``run.json``, so the demo shows the same models the results describe.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch_geometric.data import Batch, Data

from src.data.kitti import CLASSES
from src.data.kitti_objects import prepare_points
from src.data.kitti_raw import FrameObject, RawDrive
from src.graphs.pointset import build_edges
from src.models.dgcnn import DGCNNBackbone

GRAPH_TYPES = ("knn", "radius", "delaunay")
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}


@dataclass
class GraphResult:
    pred: int | None  # predicted class id; None when the object has no points at all
    probs: list[float]
    status: str  # ok / empty / too_few_points / flat
    edges: np.ndarray = field(repr=False)  # (2, E) undirected, on ``points``
    components: int = 0


@dataclass
class ObjectResult:
    frame: int
    obj: FrameObject
    points: np.ndarray = field(repr=False)  # kept box-frame points (metres), the model's input before normalising
    graphs: dict[str, GraphResult] = field(default_factory=dict)

    @property
    def label(self) -> int | None:
        return CLASS_ID.get(self.obj.cls)


class GraphModels:
    """The trained model, graph spec and preprocessing config for each graph type."""

    def __init__(self, outputs_dir: str | Path = "outputs/kitti", seed: int = 0, device: str = "cpu"):
        self.device = torch.device(device)
        self.models, self.specs, self.cfgs = {}, {}, {}
        for g in GRAPH_TYPES:
            run = Path(outputs_dir) / g / f"seed{seed}"
            rj = json.loads((run / "run.json").read_text())
            model = DGCNNBackbone(num_classes=len(CLASSES)).to(self.device)
            model.load_state_dict(torch.load(run / "best_model.pt", map_location=self.device, weights_only=True))
            self.models[g] = model.eval()
            self.specs[g] = rj["graph"]
            self.cfgs[g] = rj["config"]
        cfg = self.cfgs["knn"]
        self.max_points, self.normalize = cfg["max_points"], cfg["normalize"]
        assert all(c["max_points"] == self.max_points and c["normalize"] == self.normalize for c in self.cfgs.values())


def _undirected(e: np.ndarray) -> np.ndarray:
    if e.size == 0:
        return e
    return np.unique(np.sort(e, axis=0), axis=1)


@torch.no_grad()
def classify_frame(drive: RawDrive, frame: int, models: GraphModels) -> list[ObjectResult]:
    results = []
    for o in drive.objects(frame):
        if o.cls not in CLASS_ID:
            continue
        seed = zlib.crc32(f"{o.track_id}:{frame}".encode())
        pos, keep = prepare_points(o.points, models.max_points, models.normalize, seed=seed)
        results.append(ObjectResult(frame=frame, obj=o, points=o.points[keep]))
        results[-1]._pos = pos  # normalised model input
    for g in GRAPH_TYPES:
        data, idx = [], []
        for k, r in enumerate(results):
            e, status = build_edges(r._pos, models.specs[g])
            n = len(r._pos)
            comps = connected_components(coo_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(n, n)),
                                         directed=False)[0] if n else 0
            r.graphs[g] = GraphResult(pred=None, probs=[], status=status, edges=_undirected(e), components=int(comps))
            if n:
                data.append(Data(pos=torch.from_numpy(r._pos), edge_index=torch.from_numpy(e)))
                idx.append(k)
        if data:
            batch = Batch.from_data_list(data).to(models.device)
            probs = torch.softmax(models.models[g](batch).float(), dim=-1).cpu().numpy()
            for k, p in zip(idx, probs):
                results[k].graphs[g].pred = int(p.argmax())
                results[k].graphs[g].probs = [round(float(v), 4) for v in p]
    for r in results:
        del r._pos
    return results


def classify_drive(drive: RawDrive, models: GraphModels, frames=None) -> dict[int, list[ObjectResult]]:
    return {f: classify_frame(drive, f, models) for f in (drive.frames if frames is None else frames)}


def summary_rows(results: dict[int, list[ObjectResult]]) -> list[dict]:
    """Flat, JSON-friendly table: one row per (frame, object)."""
    rows = []
    for f, objs in results.items():
        for r in objs:
            o = r.obj
            row = {"frame": f, "track": o.track_id, "cls": o.cls, "range_m": round(o.range_m, 2),
                   "points": int(len(o.points)), "occlusion": o.occlusion, "truncation": o.truncation}
            for g, gr in r.graphs.items():
                row[f"{g}_pred"] = None if gr.pred is None else CLASSES[gr.pred]
                row[f"{g}_conf"] = max(gr.probs) if gr.probs else None
                row[f"{g}_status"] = gr.status
                row[f"{g}_edges"] = int(gr.edges.shape[1])
                row[f"{g}_components"] = gr.components
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------- shared by video and viewer
RARITY = {"Cyclist": 3.0, "Pedestrian": 2.0, "Car": 1.0}


def frame_score(r) -> float:
    """How worth featuring one object is in one frame: rare classes, sparse-but-visible, disagreement."""
    n = len(r.points)
    if n < 3 or r.obj.truncation not in (0, -1):
        return 0.0
    preds = {gr.pred for gr in r.graphs.values()}
    no_graph = any(gr.status != "ok" for gr in r.graphs.values())
    sparse = 1.0 if 4 <= n <= 150 else 0.3
    return RARITY.get(r.obj.cls, 0.5) * sparse * (1.0 + 1.5 * (len(preds) > 1) + 0.5 * no_graph)


def choose_focus(results: dict, horizon: int = 40, max_hold: int = 70, min_hold: int = 25) -> dict[int, int | None]:
    """Pick a featured track per frame, holding each for a while so the right panel is watchable."""
    frames = sorted(results)
    score = {f: {r.obj.track_id: frame_score(r) for r in results[f]} for f in frames}
    focus, current, held = {}, None, 0
    for i, f in enumerate(frames):
        visible = current is not None and score[f].get(current, 0) > 0
        rare_waiting = None
        if visible and held >= min_hold:
            cur_cls = next(r.obj.cls for r in results[f] if r.obj.track_id == current)
            for r in results[f]:
                ahead = sum(score[g].get(r.obj.track_id, 0) > 0 for g in frames[i:i + horizon])
                if RARITY.get(r.obj.cls, 0) > RARITY.get(cur_cls, 0) and ahead >= horizon // 2:
                    rare_waiting = r.obj.track_id
        if not visible or held >= max_hold or rare_waiting is not None:
            window = frames[i:i + horizon]
            totals = {}
            for g in window:
                for tid, s in score[g].items():
                    totals[tid] = totals.get(tid, 0) + s
            if rare_waiting is not None:
                current = rare_waiting
            else:
                # among tracks visible now, the one most worth watching over the next `horizon` frames
                now = {tid: totals.get(tid, 0) for tid, sc in score[f].items() if sc > 0}
                current = max(now, key=now.get) if now else None
            held = 0
        focus[f] = current
        held += 1
    return focus


def running_scores(results: dict) -> dict[int, dict[str, float]]:
    """Share of object-frames classified correctly up to and including each frame."""
    hits = {g: 0 for g in GRAPH_TYPES}
    n, out = 0, {}
    for f in sorted(results):
        for r in results[f]:
            if len(r.points) == 0:
                continue
            n += 1
            for g in GRAPH_TYPES:
                hits[g] += r.graphs[g].pred == r.label
        out[f] = {g: hits[g] / n if n else 0.0 for g in GRAPH_TYPES}
    return out
