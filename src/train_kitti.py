"""Train the shared DGCNN backbone on KITTI objects with one graph construction.

    python src/train_kitti.py --config configs/kitti.yaml --graph delaunay --seed 0

Writes to ``outputs/kitti/<graph>/seed<seed>/``: ``train_log.csv``, ``best_model.pt``,
``run.json`` (config, calibrated epsilon, timings, scores) and ``test_predictions.csv``
(one row per KITTI-val object: true class, predicted class, class probabilities).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

# Batches vary in size (objects have 1 to 512 points), which fragments PyTorch's CUDA cache.
# On Windows the driver then spills to shared system memory and an epoch gets ~8x slower.
# Not splitting large blocks plus a memory cap (set in main) keeps the cache inside VRAM.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.7")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402
from torch.optim.lr_scheduler import CosineAnnealingLR  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.kitti import CLASSES  # noqa: E402
from src.data.kitti_objects import KittiObjectGraphs, ObjectCache, resolve_graph  # noqa: E402
from src.models.dgcnn import DGCNNBackbone  # noqa: E402


def balanced_accuracy(y: np.ndarray, pred: np.ndarray, num_classes: int = len(CLASSES)) -> float:
    """Mean per-class recall over the classes present (chance = 1 / #classes)."""
    recalls = [np.mean(pred[y == c] == c) for c in range(num_classes) if np.any(y == c)]
    return float(np.mean(recalls)) if recalls else float("nan")


def autocast(device, enabled):
    """bf16 autocast on CUDA: EdgeConv runs an MLP on every edge (~55M per epoch here), and
    bf16 makes an epoch about 10x faster than fp32 on an RTX 4060 with half the memory."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled and device.type == "cuda")


@torch.no_grad()
def predict(model, loader, device, amp=False):
    model.eval()
    objs, ys, probs = [], [], []
    for batch in loader:
        batch = batch.to(device)
        with autocast(device, amp):
            logits = model(batch)
        p = torch.softmax(logits.float(), dim=-1)
        objs.append(batch.obj.cpu()); ys.append(batch.y.cpu()); probs.append(p.cpu())
    return torch.cat(objs).numpy(), torch.cat(ys).numpy(), torch.cat(probs).numpy()


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/kitti.yaml")
    parser.add_argument("--graph", help="override graph.type: knn | radius | delaunay")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-objects", type=int, help="debug: cap objects per split")
    parser.add_argument("--tag", default="", help="suffix for the run directory (ablations)")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config entries, e.g. graph.joggle=true")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.graph:
        cfg["graph"]["type"] = args.graph
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    for item in args.set:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(value)

    seed_everything(cfg["seed"])
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(cfg.get("cuda_memory_fraction", 0.7)), torch.cuda.current_device())
    out_dir = Path(cfg["outputs_dir"]) / f"{cfg['graph']['type']}{args.tag}" / f"seed{cfg['seed']}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = ObjectCache(cfg["object_cache"])
    graph = resolve_graph(cfg, cache)
    print(f"graph: {graph}")

    t0 = time.time()
    datasets = {s: KittiObjectGraphs(cache, s, cfg, graph, augment=(s == "train")) for s in ("train", "select", "test")}
    graph_build_s = time.time() - t0
    if args.max_objects:
        for ds in datasets.values():
            keep = slice(0, args.max_objects)
            for attr in ("indices", "pos", "kept", "labels", "edges", "status"):
                setattr(ds, attr, getattr(ds, attr)[keep])
    for s, ds in datasets.items():
        degenerate = sum(st != "ok" for st in ds.status)
        print(f"{s:>6}: {len(ds):>6} objects  class counts {ds.class_counts().tolist()}  "
              f"degenerate graphs {degenerate} ({degenerate / max(len(ds), 1):.1%})")

    loaders = {
        "train": DataLoader(datasets["train"], batch_size=cfg["batch_size"], shuffle=True, drop_last=True),
        "select": DataLoader(datasets["select"], batch_size=cfg["batch_size"] * 2),
        "test": DataLoader(datasets["test"], batch_size=cfg["batch_size"] * 2),
    }

    model = DGCNNBackbone(num_classes=len(CLASSES)).to(device)
    counts = datasets["train"].class_counts().astype(np.float64)
    weight = None
    if cfg.get("class_weighting") == "inverse_frequency":
        weight = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    amp = bool(cfg.get("amp", False))
    best, best_epoch, epoch_times = -1.0, 0, []
    with open(out_dir / "train_log.csv", "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "select_balanced_acc", "seconds"])
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t_epoch = time.time()
        total_loss, correct, seen = 0.0, 0, 0
        for batch in loaders["train"]:
            batch = batch.to(device)
            optimizer.zero_grad()
            with autocast(device, amp):
                out = model(batch)
                loss = criterion(out.float(), batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs
            correct += (out.argmax(-1) == batch.y).sum().item()
            seen += batch.num_graphs
        scheduler.step()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _, y_sel, p_sel = predict(model, loaders["select"], device, amp)
        sel_bacc = balanced_accuracy(y_sel, p_sel.argmax(1))
        epoch_times.append(time.time() - t_epoch)
        with open(out_dir / "train_log.csv", "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{total_loss / seen:.4f}", f"{correct / seen:.4f}", f"{sel_bacc:.4f}", f"{epoch_times[-1]:.1f}"])
        flag = ""
        if sel_bacc > best:
            best, best_epoch = sel_bacc, epoch
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            flag = "  *"
        print(f"epoch {epoch:3d}  loss {total_loss / seen:.4f}  train acc {correct / seen:.4f}  "
              f"select bal-acc {sel_bacc:.4f}  {epoch_times[-1]:.0f}s{flag}", flush=True)

    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device, weights_only=True))
    obj, y, probs = predict(model, loaders["test"], device, amp)
    pred = probs.argmax(1)
    with open(out_dir / "test_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["obj", "y", "pred"] + [f"p_{c}" for c in CLASSES])
        for row in zip(obj, y, pred, *probs.T):
            w.writerow([int(row[0]), int(row[1]), int(row[2])] + [f"{v:.5f}" for v in row[3:]])

    summary = {
        "config": cfg, "graph": graph, "device": str(device),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "graph_build_seconds": round(graph_build_s, 1),
        "mean_epoch_seconds": round(float(np.mean(epoch_times)), 1),
        "best_epoch": best_epoch, "select_balanced_acc": round(best, 4),
        "test_balanced_acc": round(balanced_accuracy(y, pred), 4),
        "test_acc": round(float(np.mean(pred == y)), 4),
        "test_objects": int(len(y)),
    }
    json.dump(summary, open(out_dir / "run.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()
