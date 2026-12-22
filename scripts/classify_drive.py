"""Classify every tracked object in a KITTI raw drive with the k-NN, radius and Delaunay models.

    python scripts/classify_drive.py --raw-root data/kitti_raw --date 2011_09_26 --drive 93

Writes ``data/demo/drive_<NNNN>.pkl`` (full results, used by the video and viewer) and
``results/demo/drive_<NNNN>_objects.csv`` (one row per object per frame) plus a JSON summary.
Use a drive from KITTI's validation split, so the models have never seen it.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti_raw import RawDrive  # noqa: E402
from src.drive_classify import GRAPH_TYPES, GraphModels, classify_drive, summary_rows  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default="data/kitti_raw")
    parser.add_argument("--date", default="2011_09_26")
    parser.add_argument("--drive", type=int, default=93)
    parser.add_argument("--outputs", default="outputs/kitti", help="training runs with best_model.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    drive = RawDrive(ROOT / args.raw_root, args.date, args.drive)
    models = GraphModels(ROOT / args.outputs, seed=args.seed, device=args.device)
    results = classify_drive(drive, models)

    name = f"drive_{args.drive:04d}"
    cache = ROOT / "data" / "demo" / f"{name}.pkl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump({"date": args.date, "drive": args.drive, "seed": args.seed, "results": results}, f)

    rows = pd.DataFrame(summary_rows(results))
    out = ROOT / "results" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / f"{name}_objects.csv", index=False)

    scored = rows[rows.points > 0]
    summary = {"drive": f"{args.date}_drive_{args.drive:04d}", "frames": len(results), "object_frames": len(rows),
               "classes": scored.cls.value_counts().to_dict(), "models": f"seed {args.seed}", "graphs": {}}
    for g in GRAPH_TYPES:
        ok = scored[f"{g}_pred"] == scored.cls
        summary["graphs"][g] = {
            "accuracy": round(float(ok.mean()), 4),
            "balanced_accuracy": round(float(np.mean([ok[scored.cls == c].mean() for c in scored.cls.unique()])), 4),
            "no_graph_fraction": round(float(np.mean(scored[f"{g}_status"] != "ok")), 4),
        }
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
