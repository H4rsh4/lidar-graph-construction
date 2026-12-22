"""Render an annotated video of a KITTI raw drive: camera, LiDAR and the three graphs, frame by frame.

    python scripts/classify_drive.py --drive 93          # once, caches the classifications
    python scripts/render_drive_video.py --drive 93      # -> results/demo/drive_0093.mp4

Each frame shows the camera image with every tracked object's ground-truth box and, above it, one
marker per graph (filled: classified correctly, ring: wrong, cross: the graph has no edges, so the
model gave its fixed fallback answer); a bird's-eye view of the LiDAR scan; and one featured object
drawn with its k-NN, radius and Delaunay graphs and each model's prediction.
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti import CLASSES  # noqa: E402
from src.drive_classify import choose_focus, running_scores  # noqa: E402

GRAPHS = ("knn", "radius", "delaunay")
LABEL = {"knn": "k-NN", "radius": "Radius", "delaunay": "Delaunay"}
SHORT = {"Car": "Car", "Pedestrian": "Ped", "Cyclist": "Cyc"}
# Dark-mode steps of the validated categorical palette (same slot per graph as the figures)
COLOR = {"knn": "#338ced", "radius": "#e76624", "delaunay": "#00a888"}
BG, INK, INK2, GRID, AXIS = "#191919", "#efefef", "#9c9c9c", "#303030", "#474747"
FOCUS = "#ffffff"
W, H, DPI = 1920, 1080, 100


# ----------------------------------------------------------------------------- drawing
def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": AXIS,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    return plt


def marker_style(gr, label):
    """(marker, filled) for one graph's verdict on one object."""
    if gr.status != "ok":
        return "x", True
    return "o", gr.pred == label


def draw_camera(ax, img, drive, objs, focus_tid, all_tracks):
    ax.imshow(img, extent=(0, img.shape[1], img.shape[0], 0))
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0); ax.axis("off")
    from src.data.kitti_raw import box_corners
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    placed = []
    by_track = {r.obj.track_id: r for r in objs}
    for t, pose in all_tracks:
        corners = box_corners(pose[:3], pose[5], t.l, t.w, t.h)
        uv, depth = drive.calib.project(corners)
        if (depth < 0.5).any() or uv[:, 0].max() < 0 or uv[:, 0].min() > img.shape[1]:
            continue
        r = by_track.get(t.track_id)
        is_focus = t.track_id == focus_tid
        col = FOCUS if is_focus else ("#d0d0d0" if r is not None else "#7a7a7a")
        lw = 2.4 if is_focus else (1.1 if r is not None else 0.7)
        for a, b in edges:
            ax.plot(uv[[a, b], 0], uv[[a, b], 1], color=col, linewidth=lw, alpha=0.95 if r is not None else 0.6,
                    solid_capstyle="round")
        if r is None or len(r.points) == 0:
            continue
        # tag above the box: three verdict markers + class and range
        x0 = float(np.clip(uv[:, 0].mean(), 26, img.shape[1] - 110))  # keep the tag inside the image
        y0 = max(uv[:, 1].min() - 6, 30)
        while any(abs(x0 - px) < 125 and abs(y0 - py) < 17 for px, py in placed):
            y0 -= 17
        placed.append((x0, y0))
        ax.text(x0 + 30, y0, f"{SHORT[r.obj.cls]} {r.obj.range_m:.0f} m", fontsize=8.5, color=INK, va="center",
                ha="left", clip_on=True, bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none", alpha=0.72))
        for k, g in enumerate(GRAPHS):
            m, filled = marker_style(r.graphs[g], r.label)
            xs = x0 - 18 + 15 * k
            if m == "x":
                ax.scatter([xs], [y0], marker="x", s=46, c=COLOR[g], linewidths=2.2, zorder=5)
            else:
                ax.scatter([xs], [y0], marker="o", s=58, c=COLOR[g] if filled else "none", edgecolors=COLOR[g],
                           linewidths=2.0, zorder=5)


def draw_bev(ax, scan, objs, focus_tid, all_tracks):
    from src.data.kitti_raw import box_corners
    ax.set_facecolor(BG)
    keep = (scan[:, 0] > -4) & (scan[:, 0] < 82) & (np.abs(scan[:, 1]) < 24)
    pts = scan[keep]
    if len(pts) > 45000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 45000, replace=False)]
    ax.scatter(pts[:, 0], pts[:, 1], s=0.35, c=np.clip(pts[:, 2], -2.0, 1.5), cmap="Blues", vmin=-2.6, vmax=1.5,
               linewidths=0, rasterized=True)
    for rr in (20, 40, 60, 80):
        a = np.linspace(-np.pi / 3.2, np.pi / 3.2, 100)
        ax.plot(rr * np.cos(a), rr * np.sin(a), color=GRID, linewidth=1)
        ax.text(rr + 0.5, -23.2, f"{rr} m", color=INK2, fontsize=8.5)
    by_track = {r.obj.track_id: r for r in objs}
    for t, pose in all_tracks:
        c = box_corners(pose[:3], pose[5], t.l, t.w, t.h)[[0, 1, 2, 3, 0], :2]
        is_focus = t.track_id == focus_tid
        known = t.track_id in by_track
        ax.plot(c[:, 0], c[:, 1], color=FOCUS if is_focus else ("#d0d0d0" if known else "#6a6a6a"),
                linewidth=2.2 if is_focus else 1.0)
    ax.scatter([0], [0], marker="^", s=60, c=INK, zorder=5)
    ax.set_xlim(-4, 82); ax.set_ylim(-24, 24); ax.set_aspect("equal"); ax.axis("off")


def draw_focus(fig, rect, r, frame):
    """Three stacked 3D panels: the featured object with each graph."""
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    left, bottom, width, height = rect
    if r is None:
        fig.text(left + width / 2, bottom + height / 2, "no featured object in this frame",
                 color=INK2, ha="center", fontsize=11)
        return
    pts = r.points
    lo, hi = pts.min(0), pts.max(0)
    c, rad = (lo + hi) / 2, max((hi - lo).max() / 2 * (0.62 if len(pts) < 60 else 0.8), 0.12)
    ph = height / 3
    for k, g in enumerate(GRAPHS):
        gr = r.graphs[g]
        ax = fig.add_axes([left, bottom + height - (k + 1) * ph + 0.012, width * 0.62, ph - 0.02], projection="3d")
        ax.set_facecolor(BG)
        e = gr.edges
        if e.size:
            segs = np.stack([pts[e[0]], pts[e[1]]], axis=1)
            ax.add_collection3d(Line3DCollection(segs, colors=COLOR[g], linewidths=0.8, alpha=0.8))
        ax.scatter(*pts.T, s=6 if len(pts) > 150 else 12, c=INK, depthshade=False, linewidths=0)
        ax.set_xlim(c[0] - rad, c[0] + rad); ax.set_ylim(c[1] - rad, c[1] + rad); ax.set_zlim(c[2] - rad, c[2] + rad)
        ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=14, azim=-70 + 0.8 * frame); ax.set_axis_off()
        # caption to the right of the panel
        tx, ty = left + width * 0.62, bottom + height - k * ph - 0.03
        fig.text(tx, ty, LABEL[g], color=INK, fontsize=15, fontweight="bold", va="top")
        fig.lines.append(Line2D([tx, tx + 0.03], [ty - 0.034, ty - 0.034],
                                                                 color=COLOR[g], linewidth=4, transform=fig.transFigure))
        n_e, comp = gr.edges.shape[1], gr.components
        if gr.status == "ok":
            verdict = "✓ correct" if gr.pred == r.label else "✗ wrong"
            lines = [f"{n_e} edges · {comp} piece{'s' if comp != 1 else ''}",
                     f"says {SHORT[CLASSES[gr.pred]]} "
                     f"{100 * max(gr.probs):.0f}%",
                     verdict]
        else:
            why = {"too_few_points": "fewer than 4 points", "empty": "no point within ε",
                   "flat": "all points on one plane"}.get(gr.status, gr.status)
            fixed = SHORT[CLASSES[gr.pred]] if gr.pred is not None else "–"
            lines = [f"no graph: {why}", "same answer for every", f"empty graph: {fixed}"]
        for j, line in enumerate(lines):
            fig.text(tx, ty - 0.06 - 0.03 * j, line, va="top", fontsize=11.5,
                     color=INK if j < 2 else INK2)


def render_frame(args):
    frame, drive_spec, focus_tid, score, out_path = args
    plt = _setup_matplotlib()
    from PIL import Image
    from src.data.kitti_raw import RawDrive
    global _CACHE
    if "_CACHE" not in globals() or _CACHE[0] != drive_spec:
        raw_root, date, drive_no, pkl = drive_spec
        drive = RawDrive(raw_root, date, drive_no)
        with open(pkl, "rb") as f:
            results = pickle.load(f)["results"]
        _CACHE = (drive_spec, drive, results)
    _, drive, results = _CACHE
    objs = results[frame]
    all_tracks = [(t, t.pose_at(frame)) for t in drive.tracks if t.pose_at(frame) is not None]
    img = np.asarray(Image.open(drive.image_path(frame)).convert("RGB"))
    scan = drive.scan(frame)

    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    cam_w = 0.655
    cam_h = cam_w * W * img.shape[0] / img.shape[1] / H
    ax_cam = fig.add_axes([0.012, 0.935 - cam_h, cam_w, cam_h])
    draw_camera(ax_cam, img, drive, objs, focus_tid, all_tracks)
    ax_bev = fig.add_axes([0.012, 0.075, cam_w, 0.925 - cam_h - 0.1])
    draw_bev(ax_bev, scan, objs, focus_tid, all_tracks)
    focus = next((r for r in objs if r.obj.track_id == focus_tid), None)

    # header
    fig.text(0.012, 0.968, "k-NN vs radius vs Delaunay graphs on a KITTI LiDAR drive", fontsize=19, color=INK,
             fontweight="bold", va="center")
    fig.text(0.667, 0.968, f"frame {frame:3d} / {max(results)}   ·   10 Hz", fontsize=12, color=INK2,
             va="center", ha="right")
    # featured-object column
    fx = 0.69
    if focus is not None:
        o = focus.obj
        fig.text(fx, 0.968, f"{o.cls} · {o.range_m:.0f} m · {len(o.points)} LiDAR point{'s' if len(o.points) != 1 else ''}",
                 fontsize=16, color=INK, va="center", fontweight="bold")
    else:
        fig.text(fx, 0.968, "Featured object", fontsize=16, color=INK, va="center", fontweight="bold")
    fig.text(fx, 0.935, "same points, three ways to connect them", fontsize=11, color=INK2, va="center")
    draw_focus(fig, (fx, 0.085, 0.3, 0.83), focus, frame)

    # footer: legend + running score
    ly = 0.035
    fig.text(0.012, ly, "Above each box, one marker per graph:", fontsize=11, color=INK2, va="center")
    for lx, sym, txt in ((0.172, "o_filled", "correct"), (0.226, "o_ring", "wrong"),
                         (0.272, "x", "no graph (the model's fixed answer for an empty graph)")):
        ax_m = fig.add_axes([lx, ly - 0.012, 0.012, 0.024]); ax_m.axis("off"); ax_m.set_xlim(-1, 1); ax_m.set_ylim(-1, 1)
        if sym == "x":
            ax_m.scatter([0], [0], marker="x", s=46, c=INK, linewidths=2.2)
        else:
            ax_m.scatter([0], [0], marker="o", s=58, c=INK if sym == "o_filled" else "none", edgecolors=INK, linewidths=2)
        fig.text(lx + 0.014, ly, txt, fontsize=11, color=INK2, va="center")
    tx = 0.69
    fig.text(tx, ly + 0.012, "Correct so far on this drive:", fontsize=11, color=INK2, va="center")
    for k, g in enumerate(GRAPHS):
        x = tx + 0.105 * k
        fig.lines.append(Line2D([x, x + 0.012], [ly - 0.015, ly - 0.015], color=COLOR[g],
                                                                 linewidth=4, transform=fig.transFigure))
        fig.text(x + 0.016, ly - 0.015, f"{LABEL[g]} {100 * score[g]:.1f}%", fontsize=12, color=INK, va="center")
    fig.text(0.012, 0.008, "KITTI raw drive 2011_09_26_0093, from the validation split: none of these scans was used "
             "in training.  Boxes: KITTI ground truth.  Classes: DGCNN models trained on each graph.",
             fontsize=9, color=INK2, va="bottom")
    fig.savefig(out_path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default="data/kitti_raw")
    parser.add_argument("--date", default="2011_09_26")
    parser.add_argument("--drive", type=int, default=93)
    parser.add_argument("--frames", default=None, help="first:last (inclusive) to render a clip")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    name = f"drive_{args.drive:04d}"
    pkl = ROOT / "data" / "demo" / f"{name}.pkl"
    with open(pkl, "rb") as f:
        results = pickle.load(f)["results"]
    focus = choose_focus(results)
    scores = running_scores(results)
    frames = sorted(results)
    if args.frames:
        a, b = (int(x) for x in args.frames.split(":"))
        frames = [f for f in frames if a <= f <= b]

    tmp = ROOT / "data" / "demo" / f"{name}_frames"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    spec = (str(ROOT / args.raw_root), args.date, args.drive, str(pkl))
    jobs = [(f, spec, focus[f], scores[f], str(tmp / f"{i:05d}.png")) for i, f in enumerate(frames)]
    with ProcessPoolExecutor(args.workers) as pool:
        for k, _ in enumerate(pool.map(render_frame, jobs, chunksize=4), 1):
            if k % 50 == 0 or k == len(jobs):
                print(f"  rendered {k}/{len(jobs)}", flush=True)

    import imageio_ffmpeg
    out = Path(args.out) if args.out else ROOT / "results" / "demo" / f"{name}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(args.fps),
                    "-i", str(tmp / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    "-preset", "slow", "-movflags", "+faststart", str(out)], check=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames at {args.fps:g} fps)")


if __name__ == "__main__":
    main()
