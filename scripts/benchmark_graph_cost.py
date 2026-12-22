"""Measure what each graph costs to train on: edges, EdgeConv messages, and time per training step.

    python scripts/benchmark_graph_cost.py        # -> results/kitti/graph_cost.{json,md}
    python scripts/benchmark_graph_cost.py --report-only   # rewrite the .md from the saved .json

Every graph is timed on the same 4,096 training objects with the same model, batch size, bf16
autocast and Adam step, one graph at a time on an otherwise idle GPU: one warm-up pass, then the
median of three timed passes. The graphs are the ones each training run used (its run.json).
EdgeConv computes one message per directed edge, so messages, not undirected edges, set the cost.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti import CLASSES  # noqa: E402
from src.data.kitti_objects import KittiObjectGraphs, ObjectCache  # noqa: E402
from src.models.dgcnn import DGCNNBackbone  # noqa: E402

GRAPHS = ("knn", "radius", "delaunay")
LABEL = {"knn": "k-NN", "radius": "Radius", "delaunay": "Delaunay"}
N_OBJECTS, PASSES = 4096, 3


def graph_counts(ds: KittiObjectGraphs, idx) -> dict:
    """Per-point means over objects with more than k=20 points, and totals over all of `idx`."""
    und, msg, nodes_all, msg_all = [], [], 0, 0
    for j in idx:
        e, n = ds.edges[j], len(ds.pos[j])
        nodes_all += n
        msg_all += e.shape[1]
        if n > 20:
            und.append(np.unique(np.sort(e, axis=0), axis=1).shape[1] / n)
            msg.append(e.shape[1] / n)
    return {"undirected_edges_per_point": round(float(np.mean(und)), 2),
            "messages_per_point": round(float(np.mean(msg)), 2),
            "messages_per_point_all_objects": round(msg_all / nodes_all, 2)}


def train_pass(model, opt, loss_fn, loader, device) -> None:
    """One pass of real training steps (forward, backward, Adam) over the loader, GPU-synchronised."""
    for batch in loader:
        batch = batch.to(device)
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(batch).float(), batch.y)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()


def main() -> None:
    cfg = yaml.safe_load(open(ROOT / "configs" / "kitti.yaml"))
    cache = ObjectCache(ROOT / cfg["object_cache"])
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.7, torch.cuda.current_device())
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "objects": N_OBJECTS,
           "batch_size": cfg["batch_size"], "passes": PASSES, "graphs": {}}

    for g in GRAPHS:
        run = json.load(open(ROOT / "results" / "kitti" / "runs" / g / "seed0" / "run.json"))
        ds = KittiObjectGraphs(cache, "train", run["config"], run["graph"])
        idx = np.random.default_rng(0).choice(len(ds), N_OBJECTS, replace=False)
        loader = DataLoader(Subset(ds, idx), batch_size=cfg["batch_size"], shuffle=False)
        torch.manual_seed(0)
        model = DGCNNBackbone(num_classes=len(CLASSES)).to(device).train()
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        loss_fn = torch.nn.CrossEntropyLoss()

        train_pass(model, opt, loss_fn, loader, device)  # warm-up
        times = []
        for _ in range(PASSES):
            t0 = time.perf_counter()
            train_pass(model, opt, loss_fn, loader, device)
            times.append(time.perf_counter() - t0)
        out["graphs"][g] = {"seconds_per_pass": [round(t, 2) for t in times],
                            "median_seconds": round(statistics.median(times), 2), **graph_counts(ds, idx)}
        print(g, out["graphs"][g], flush=True)
        del model, opt
        torch.cuda.empty_cache()

    write_report(out)


def write_report(out: dict) -> None:
    base = out["graphs"]["knn"]
    lines = ["# What each graph costs to train on\n",
             f"Same {out['objects']:,} KITTI training objects for every graph, batch {out['batch_size']}, bf16, one "
             f"training step per batch (forward, backward, Adam), {out['gpu']}, PyTorch {out['torch']}. Median of "
             f"{out['passes']} passes after one warm-up.\n",
             "EdgeConv computes one message per directed edge, so **messages per point** (all messages over all "
             "points of the 4,096 objects) is what sets the cost. Undirected edges per point is the mean over "
             "objects with more than 20 points, for reference: it understates radius, whose dense objects get up "
             "to 64 neighbours per point while sparse ones get almost none.\n",
             "| Graph | Messages per point | Messages vs k-NN | Time per pass | Time vs k-NN | Undirected edges per point |",
             "|---|---|---|---|---|---|"]
    for g in GRAPHS:
        r = out["graphs"][g]
        m, mb = r["messages_per_point_all_objects"], base["messages_per_point_all_objects"]
        lines.append(f"| {LABEL[g]} | {m:.1f} | {100 * (m / mb - 1):+.0f}% | {r['median_seconds']:.1f} s | "
                     f"{100 * (r['median_seconds'] / base['median_seconds'] - 1):+.0f}% | "
                     f"{r['undirected_edges_per_point']:.1f} |")
    lines.append("\nRadius is slower than its message count alone suggests; its very uneven degree is the "
                 "likely reason (that part is not measured here).")
    (ROOT / "results" / "kitti" / "graph_cost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "results" / "kitti" / "graph_cost.json").write_text(json.dumps(out, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    if "--report-only" in sys.argv:  # rewrite the tables from the saved measurements
        write_report(json.load(open(ROOT / "results" / "kitti" / "graph_cost.json")))
    else:
        main()
