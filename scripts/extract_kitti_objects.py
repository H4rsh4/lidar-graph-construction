"""Cut Car / Pedestrian / Cyclist point clouds out of KITTI Velodyne scans.

Reads ``training/{velodyne,label_2,calib}`` and ``ImageSets/{train,val}.txt`` under a
KITTI object-benchmark root and writes one ``.npz`` holding every object's points (in its
z-up box frame, metres, uncapped) plus per-object metadata: class, KITTI occlusion and
truncation labels, difficulty, range, box size and point count.

    python scripts/extract_kitti_objects.py --kitti-root /path/to/kitti \
        --out data/kitti_objects.npz

Reading from a network-mounted drive is I/O-bound, so frames are read by a thread pool.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.kitti import (  # noqa: E402
    CLASS_TO_ID,
    elevation_deg,
    kitti_difficulty,
    points_in_box,
    read_calib,
    read_labels,
    read_velodyne,
)

SPLIT_IDS = {"train": 0, "val": 1}
META_FIELDS = (
    "frame", "label_index", "split", "cls", "occluded", "truncated", "difficulty",
    "bbox_height", "range_m", "num_points", "h", "w", "l", "rotation_y",
)


def process_frame(root: Path, frame: str, split: str):
    label_path = root / "training" / "label_2" / f"{frame}.txt"
    labels = [(i, lab) for i, lab in enumerate(read_labels(label_path)) if lab.cls in CLASS_TO_ID]
    if not labels:
        return []
    calib = read_calib(root / "training" / "calib" / f"{frame}.txt")
    scan = read_velodyne(root / "training" / "velodyne" / f"{frame}.bin")
    rect = calib.velo_to_rect(scan[:, :3])
    elev = elevation_deg(scan[:, :3])

    objects = []
    for label_index, lab in labels:
        mask, local = points_in_box(rect, lab)
        meta = {
            "frame": int(frame),
            "label_index": label_index,
            "split": SPLIT_IDS[split],
            "cls": CLASS_TO_ID[lab.cls],
            "occluded": lab.occluded,
            "truncated": lab.truncated,
            "difficulty": kitti_difficulty(lab.bbox_height, lab.occluded, lab.truncated),
            "bbox_height": lab.bbox_height,
            "range_m": lab.range_m,
            "num_points": int(mask.sum()),
            "h": lab.h, "w": lab.w, "l": lab.l,
            "rotation_y": lab.rotation_y,
        }
        objects.append((meta, local.astype(np.float32), elev[mask].astype(np.float32)))
    return objects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kitti-root", required=True, type=Path)
    parser.add_argument("--out", default=Path("data/kitti_objects.npz"), type=Path)
    parser.add_argument("--workers", default=16, type=int)
    parser.add_argument("--limit", default=None, type=int, help="first N frames per split (debug)")
    args = parser.parse_args()

    jobs = []
    for split in SPLIT_IDS:
        frames = (args.kitti_root / "ImageSets" / f"{split}.txt").read_text().split()
        jobs += [(f, split) for f in frames[: args.limit]]
    print(f"{len(jobs)} frames from {args.kitti_root}")

    start = time.time()
    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process_frame, args.kitti_root, f, s) for f, s in jobs]
        for i, fut in enumerate(futures, 1):
            results.extend(fut.result())
            if i % 500 == 0 or i == len(futures):
                rate = i / (time.time() - start)
                print(f"  {i}/{len(futures)} frames  {len(results)} objects  {rate:.1f} frames/s", flush=True)

    metas = [m for m, _, _ in results]
    counts = np.array([m["num_points"] for m in metas], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    points = np.concatenate([p for _, p, _ in results]) if results else np.zeros((0, 3), np.float32)
    elev = np.concatenate([e for _, _, e in results]) if results else np.zeros(0, np.float32)

    arrays = {k: np.array([m[k] for m in metas]) for k in META_FIELDS}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, points=points, elevation=elev, offsets=offsets, **arrays)

    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=META_FIELDS)
        writer.writeheader()
        writer.writerows(metas)

    print(f"wrote {len(metas)} objects, {len(points)} points to {args.out} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
