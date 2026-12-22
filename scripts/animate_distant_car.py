"""Render figure 2 (one distant car, three graphs) as a looping turntable GIF.

    python scripts/animate_distant_car.py          # -> results/kitti/distant_car_graphs.gif
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze_kitti import distant_car_figure, load_test_graphs  # noqa: E402
from src.data.kitti_objects import ObjectCache  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/kitti.yaml")
    parser.add_argument("--out", default="results/kitti/distant_car_graphs.gif")
    parser.add_argument("--frames", type=int, default=72)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--dpi", type=int, default=90)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config))
    cache = ObjectCache(ROOT / cfg["object_cache"])
    datasets = load_test_graphs(cfg, cache)
    import pandas as pd

    meta = pd.DataFrame({k: cache.meta[k] for k in ("cls", "occluded", "truncated", "range_m", "num_points")})
    meta["obj"] = np.arange(len(meta))

    frames = []
    for i in range(args.frames):
        azim = -62 + 360 * i / args.frames
        fig = distant_car_figure(datasets, cache, meta, azim=azim, figsize=(12, 4.2), caption=False, top=0.80)
        buf = io.BytesIO()
        fig.savefig(buf, dpi=args.dpi, facecolor="white", format="png")
        plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))
    # one shared adaptive palette keeps colours stable between frames
    palette = frames[0].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    # median-cut averages white with the light edge colours; pin the lightest entry to pure white
    pal = palette.getpalette()[: 128 * 3]
    lightest = int(np.argmax([sum(pal[i:i + 3]) for i in range(0, len(pal), 3)]))
    pal[3 * lightest : 3 * lightest + 3] = [255, 255, 255]
    palette.putpalette(pal)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(out, save_all=True, append_images=quantized[1:], duration=int(1000 / args.fps),
                      loop=0, optimize=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
