"""Build the static web viewer for a classified KITTI raw drive.

    python scripts/classify_drive.py --drive 93
    python scripts/export_drive_viewer.py --drive 93 --out data/demo/site

The site is ``viewer/`` (HTML, JS, CSS) plus ``data/``:

* ``manifest.json``: per frame, every tracked object with its projected camera box, bird's-eye box,
  each graph's prediction / confidence / status / pieces, the featured track and running scores.
* ``frames/<frame>.bin.gz``: each classified object's points (int16 mm, box frame) and its k-NN,
  radius and Delaunay edges (sorted, delta-encoded uint16), then a thinned LiDAR scan (int16 cm).
* ``img/<frame>.jpg``: the camera image.

Serve it with any static server, e.g. ``python -m http.server -d data/demo/site``.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import pickle
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti import CLASSES  # noqa: E402
from src.data.kitti_raw import RawDrive, box_corners  # noqa: E402
from src.drive_classify import GRAPH_TYPES, choose_focus, running_scores  # noqa: E402

BEV_X, BEV_Y, BEV_POINTS = (-4.0, 82.0), 24.0, 7000


def encode_edges(e: np.ndarray) -> bytes:
    """Undirected edges (a < b), sorted, as uint32 count + uint16 deltas of a + uint16 (b - a)."""
    if e.size == 0:
        return struct.pack("<I", 0)
    e = e[:, np.lexsort((e[1], e[0]))].astype(np.int64)
    d0 = np.diff(e[0], prepend=0)
    d1 = e[1] - e[0]
    assert d0.min() >= 0 and d1.min() > 0 and max(d0.max(), d1.max()) < 65536
    return struct.pack("<I", e.shape[1]) + d0.astype("<u2").tobytes() + d1.astype("<u2").tobytes()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default="data/kitti_raw")
    parser.add_argument("--date", default="2011_09_26")
    parser.add_argument("--drive", type=int, default=93)
    parser.add_argument("--out", default="data/demo/site")
    parser.add_argument("--image-width", type=int, default=960)
    parser.add_argument("--jpeg-quality", type=int, default=72)
    args = parser.parse_args()

    name = f"drive_{args.drive:04d}"
    payload = pickle.load(open(ROOT / "data" / "demo" / f"{name}.pkl", "rb"))
    results = payload["results"]
    drive = RawDrive(ROOT / args.raw_root, args.date, args.drive)
    focus = choose_focus(results)
    scores = running_scores(results)
    summary = json.loads((ROOT / "results" / "demo" / f"{name}_summary.json").read_text())

    out = ROOT / args.out
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(ROOT / "viewer", out)
    (out / "data" / "frames").mkdir(parents=True)
    (out / "data" / "img").mkdir(parents=True)
    rng = np.random.default_rng(0)
    frames_meta, img_size, total = [], None, 0

    for f in sorted(results):
        objs = results[f]
        by_track = {r.obj.track_id: r for r in objs}
        tracks = []
        for t in drive.tracks:
            pose = t.pose_at(f)
            if pose is None:
                continue
            corners = box_corners(pose[:3], pose[5], t.l, t.w, t.h)
            uv, depth = drive.calib.project(corners)
            entry = {"track": t.track_id, "cls": t.cls,
                     "bev": np.round(corners[[0, 1, 2, 3], :2], 2).tolist(),
                     "cam": None if (depth < 0.5).any() else np.round(uv, 1).tolist()}
            r = by_track.get(t.track_id)
            if r is not None:
                entry.update(range=round(r.obj.range_m, 1), points=int(len(r.points)),
                             occlusion=r.obj.occlusion, truncation=r.obj.truncation, graphs={})
                for g in GRAPH_TYPES:
                    gr = r.graphs[g]
                    entry["graphs"][g] = {"pred": None if gr.pred is None else CLASSES[gr.pred],
                                          "conf": round(max(gr.probs), 3) if gr.probs else None,
                                          "status": gr.status, "edges": int(gr.edges.shape[1]),
                                          "pieces": gr.components}
            tracks.append(entry)

        buf = io.BytesIO()
        classified = [e["track"] for e in tracks if "graphs" in e]
        buf.write(struct.pack("<H", len(classified)))
        for tid in classified:
            r = by_track[tid]
            pts = np.round(r.points * 1000).astype("<i2")
            buf.write(struct.pack("<H", len(pts)) + pts.tobytes())
            for g in GRAPH_TYPES:
                buf.write(encode_edges(r.graphs[g].edges))
        scan = drive.scan(f)
        keep = (scan[:, 0] > BEV_X[0]) & (scan[:, 0] < BEV_X[1]) & (np.abs(scan[:, 1]) < BEV_Y)
        bev = scan[keep, :3]
        if len(bev) > BEV_POINTS:
            bev = bev[rng.choice(len(bev), BEV_POINTS, replace=False)]
        buf.write(struct.pack("<I", len(bev)) + np.round(bev * 100).astype("<i2").tobytes())
        blob = gzip.compress(buf.getvalue(), 9)
        (out / "data" / "frames" / f"{f:05d}.bin.gz").write_bytes(blob)

        img = Image.open(drive.image_path(f)).convert("RGB")
        img_size = img.size
        h = round(img.size[1] * args.image_width / img.size[0])
        img.resize((args.image_width, h), Image.LANCZOS).save(out / "data" / "img" / f"{f:05d}.jpg",
                                                               quality=args.jpeg_quality, optimize=True)
        total += len(blob)
        frames_meta.append({"frame": f, "focus": focus[f], "order": classified, "tracks": tracks,
                            "score": {g: round(v, 4) for g, v in scores[f].items()}})

    video = ROOT / "results" / "demo" / f"{name}.mp4"  # from scripts/render_drive_video.py, if rendered
    if video.exists():
        (out / "video").mkdir()
        shutil.copy2(video, out / "video" / video.name)
    manifest = {"drive": f"{args.date}_drive_{args.drive:04d}", "fps": 10, "image_size": img_size,
                "video": f"video/{video.name}" if video.exists() else None,
                "bev": {"x": BEV_X, "y": [-BEV_Y, BEV_Y]}, "graphs": list(GRAPH_TYPES),
                "summary": summary, "frames": frames_meta}
    (out / "data" / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out}: {len(frames_meta)} frames, graph data {total / 1e6:.1f} MB, site {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
