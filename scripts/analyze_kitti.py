"""Score the KITTI runs by points per object, occlusion, range and difficulty; draw the figures.

    python scripts/analyze_kitti.py            # reads outputs/kitti/*/seed*/

Writes ``results/kitti/``: ``summary.json``, ``tables.md``, ``graph_diagnostics.csv``,
``accuracy_vs_points.png`` and ``distant_car_graphs.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kitti import CLASSES, OCCLUSION_NAMES  # noqa: E402
from src.data.kitti_objects import KittiObjectGraphs, ObjectCache  # noqa: E402

GRAPHS = ("knn", "radius", "delaunay")
GRAPH_LABEL = {"knn": "k-NN", "radius": "Radius", "delaunay": "Delaunay"}
# Default categorical slots 1-3 (validated all-pairs, light surface); fixed per entity.
GRAPH_COLOR = {"knn": "#257de0", "radius": "#f47230", "delaunay": "#00b894"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

POINT_BINS = [1, 4, 10, 20, 50, 100, 200, 500, np.inf]
POINT_LABELS = ["1–3", "4–9", "10–19", "20–49", "50–99", "100–199", "200–499", "500+"]
RANGE_BINS = [0, 10, 20, 30, 40, 50, np.inf]
RANGE_LABELS = ["0–10 m", "10–20 m", "20–30 m", "30–40 m", "40–50 m", "50+ m"]
RING_GAP_DEG = 0.2  # HDL-64E lasers sit ~0.33–0.5 deg apart


MIN_CLASS_COUNT = 20  # a class enters a cell's balanced accuracy only with this many objects


def balanced_accuracy(y, pred, min_count: int = MIN_CLASS_COUNT) -> float:
    """Mean recall over classes with at least ``min_count`` objects in this cell."""
    recalls = [np.mean(pred[y == c] == c) for c in range(len(CLASSES)) if np.sum(y == c) >= min_count]
    return float(np.mean(recalls)) if recalls else np.nan


def classes_scored(y, min_count: int = MIN_CLASS_COUNT) -> int:
    return int(sum(np.sum(y == c) >= min_count for c in range(len(CLASSES))))


def load_runs(out_root: Path, tag: str = "") -> dict[str, list[pd.DataFrame]]:
    runs = {}
    for g in GRAPHS:
        frames = []
        for run_dir in sorted((out_root / f"{g}{tag}").glob("seed*")):
            if (run_dir / "test_predictions.csv").exists():
                df = pd.read_csv(run_dir / "test_predictions.csv")
                df["seed"] = run_dir.name
                frames.append(df)
        if frames:
            runs[g] = frames
    return runs


def graph_diagnostics(ds: KittiObjectGraphs, cache: ObjectCache) -> pd.DataFrame:
    """Per-object structure of one graph type on one split."""
    rows = []
    for j, obj in enumerate(ds.indices):
        n = len(ds.pos[j])
        e = ds.edges[j]
        und = e[:, e[0] < e[1]] if ds.graph["type"] != "knn" else np.unique(np.sort(e, axis=0), axis=1)
        if n > 0:
            adj = coo_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(n, n))
            n_comp, comp = connected_components(adj, directed=False)
            largest = np.bincount(comp).max() / n
            isolated = np.mean(np.bincount(e.reshape(-1), minlength=n) == 0) if e.size else 1.0
        else:
            n_comp, largest, isolated = 0, 0.0, 1.0
        elev = cache.raw_elevation(int(obj))[ds.kept[j]]
        cross = np.mean(np.abs(elev[und[0]] - elev[und[1]]) > RING_GAP_DEG) if und.shape[1] else np.nan
        rows.append({"obj": int(obj), "graph": ds.graph["type"], "status": ds.status[j], "nodes": n,
                     "edges": int(und.shape[1]), "components": int(n_comp), "largest_component": largest,
                     "isolated": isolated, "cross_ring_edges": cross})
    return pd.DataFrame(rows)


def count_rings(elev: np.ndarray) -> int:
    if len(elev) == 0:
        return 0
    s = np.sort(elev)
    return int(1 + np.sum(np.diff(s) > RING_GAP_DEG))


def grouped_scores(preds: list[pd.DataFrame], meta: pd.DataFrame, by: str) -> pd.DataFrame:
    """Balanced accuracy per group for each seed, then mean and std across seeds."""
    per_seed = []
    for df in preds:
        m = df.merge(meta, on="obj")
        s = m.groupby(by, observed=True).apply(
            lambda g: pd.Series({"bacc": balanced_accuracy(g.y.values, g.pred.values),
                                 "acc": float(np.mean(g.y.values == g.pred.values)), "n": len(g),
                                 "classes": classes_scored(g.y.values)}),
            include_groups=False)
        per_seed.append(s)
    cat = pd.concat(per_seed, keys=range(len(per_seed)))
    out = cat.groupby(level=1, observed=True).agg(bacc=("bacc", "mean"), bacc_std=("bacc", "std"),
                                                  acc=("acc", "mean"), n=("n", "first"),
                                                  classes=("classes", "first"))
    out["seeds"] = len(per_seed)
    return out


MATCH_BINS = [1, 20, 100, np.inf]
MATCH_LABELS = ["1–19", "20–99", "100+"]


def matched_scores(preds: list[pd.DataFrame], meta: pd.DataFrame, by: str, levels: list) -> pd.DataFrame:
    """Balanced accuracy per level of ``by``, raw and standardised to one points-per-object mix.

    Within each coarse points stratum the level's balanced accuracy is computed, then the
    strata are averaged with weights from the whole test set. If the standardised numbers
    are flat across levels, the raw drop is explained by those objects having fewer points.
    """
    rows = []
    for df in preds:
        m = df.merge(meta, on="obj")
        m["stratum"] = pd.cut(m.num_points, MATCH_BINS, right=False, labels=MATCH_LABELS)
        weights = m.stratum.value_counts(normalize=True)
        for lv in levels:
            sub = m[m[by] == lv]
            raw = balanced_accuracy(sub.y.values, sub.pred.values)
            per = {s: balanced_accuracy(g.y.values, g.pred.values) for s, g in sub.groupby("stratum", observed=True)}
            ok = {s: v for s, v in per.items() if not np.isnan(v)}
            std = sum(weights[s] * v for s, v in ok.items()) / sum(weights[s] for s in ok) if ok else np.nan
            rows.append({"level": lv, "raw": raw, "matched": std, "n": len(sub),
                         "median_points": float(sub.num_points.median())})
    r = pd.DataFrame(rows)
    return r.groupby("level", sort=False).agg(raw=("raw", "mean"), raw_std=("raw", "std"),
                                              matched=("matched", "mean"), matched_std=("matched", "std"),
                                              n=("n", "first"), median_points=("median_points", "first"))


def fmt(mean, std) -> str:
    if np.isnan(mean):
        return "–"
    return f"{100 * mean:.1f}" + (f" ± {100 * std:.1f}" if not np.isnan(std) and std > 0 else "")


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/kitti.yaml")
    parser.add_argument("--out", default="results/kitti")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config))
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = ObjectCache(ROOT / cfg["object_cache"])
    runs = load_runs(ROOT / cfg["outputs_dir"])
    if not runs:
        raise SystemExit("no finished runs found")

    meta = pd.DataFrame({k: cache.meta[k] for k in ("cls", "occluded", "truncated", "difficulty", "range_m", "num_points")})
    meta["obj"] = np.arange(len(meta))
    meta["points_bin"] = pd.cut(meta.num_points, POINT_BINS, right=False, labels=POINT_LABELS)
    meta["range_bin"] = pd.cut(meta.range_m, RANGE_BINS, right=False, labels=RANGE_LABELS)
    meta["occlusion"] = meta.occluded.map(dict(enumerate(OCCLUSION_NAMES)))
    meta["difficulty_name"] = meta.difficulty.map({0: "easy", 1: "moderate", 2: "hard", -1: "below hard"})

    # ---- graph diagnostics on the test split (model-independent) ----
    datasets = {g: ds for g, ds in load_test_graphs(cfg, cache).items() if g in runs}
    diags = [graph_diagnostics(ds, cache) for ds in datasets.values()]
    diag = pd.concat(diags)
    test_objs = datasets[next(iter(datasets))].indices
    rings = pd.DataFrame({"obj": test_objs, "rings": [count_rings(cache.raw_elevation(int(i))) for i in test_objs]})
    diag = diag.merge(rings, on="obj").merge(meta[["obj", "points_bin", "range_bin", "cls"]], on="obj")
    diag.to_csv(out_dir / "graph_diagnostics.csv", index=False)

    summary = {"graphs": {}, "test_objects": int(len(test_objs))}
    tables = ["# KITTI object classification: graph construction under real sparsity\n",
              f"Test set: KITTI val split, {len(test_objs)} Car / Pedestrian / Cyclist objects with at least one "
              "LiDAR return. Balanced accuracy = mean per-class recall (chance 33.3%). "
              "Mean ± std over seeds.\n"]

    # ---- overall ----
    tables.append("## Overall\n\n| Graph | Seeds | Balanced acc. | Accuracy | Degenerate graphs |\n|---|---|---|---|---|")
    for g, preds in runs.items():
        b = [balanced_accuracy(p.y.values, p.pred.values) for p in preds]
        a = [float(np.mean(p.y.values == p.pred.values)) for p in preds]
        degen = float(np.mean(diag[diag.graph == g].status != "ok"))
        summary["graphs"][g] = {"seeds": len(preds), "balanced_acc": float(np.mean(b)), "balanced_acc_std": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
                                "acc": float(np.mean(a)), "degenerate_fraction": degen}
        tables.append(f"| {GRAPH_LABEL[g]} | {len(preds)} | {fmt(np.mean(b), np.std(b, ddof=1) if len(b) > 1 else np.nan)} | "
                      f"{100 * np.mean(a):.1f} | {100 * degen:.1f}% |")

    # ---- grouped tables ----
    groupings = [("points_bin", "Points per object"), ("range_bin", "Range"),
                 ("occlusion", "KITTI occlusion label"), ("difficulty_name", "KITTI difficulty")]
    grouped = {}
    for col, title in groupings:
        res = {g: grouped_scores(p, meta, col) for g, p in runs.items()}
        grouped[col] = res
        levels = [lv for lv in next(iter(res.values())).index]
        if col == "occlusion":
            levels = [lv for lv in OCCLUSION_NAMES if lv in levels]
        tables.append(f"\n## By {title.lower()}\n\n| {title} | Objects | " + " | ".join(GRAPH_LABEL[g] for g in res) + " |")
        tables.append("|---|---|" + "---|" * len(res))
        for lv in levels:
            first = next(iter(res.values())).loc[lv]
            n, mark = int(first.n), ("†" if first.classes < len(CLASSES) else "")
            cells = [fmt(res[g].loc[lv, "bacc"], res[g].loc[lv, "bacc_std"]) for g in res]
            tables.append(f"| {lv}{mark} | {n} | " + " | ".join(cells) + " |")
        summary[col] = {g: {str(k): {"bacc": float(v.bacc), "bacc_std": float(v.bacc_std) if not np.isnan(v.bacc_std) else None,
                                     "n": int(v.n), "classes_scored": int(v.classes)}
                            for k, v in r.iterrows()} for g, r in res.items()}
    tables.append(f"\n† Fewer than {MIN_CLASS_COUNT} objects of some class: balanced accuracy averages only the "
                  "classes that reach that count (for 1–3 points, Car alone).")

    # ---- is occlusion (or range) just fewer points? ----
    # (Range is not matched the same way: a nearby object with few points is almost always heavily
    # occluded or truncated, so within a range bin the point strata hold very different objects.)
    for col, title, levels in [("occlusion", "occlusion", list(OCCLUSION_NAMES[:3]))]:
        tables.append(f"\n## Is {title} just fewer points?\n")
        tables.append(f"Balanced accuracy per {title} level, raw and re-weighted to the test set's mix of points per "
                      f"object (strata {', '.join(MATCH_LABELS)} points). A flat 'matched' column means the raw drop "
                      "is explained by sparsity alone.\n")
        tables.append(f"| {title.capitalize()} | Objects | Median points | " +
                      " | ".join(f"{GRAPH_LABEL[g]} raw | {GRAPH_LABEL[g]} matched" for g in runs) + " |")
        tables.append("|---|---|---|" + "---|---|" * len(runs))
        matched = {g: matched_scores(p, meta, col, levels) for g, p in runs.items()}
        for lv in levels:
            f0 = next(iter(matched.values())).loc[lv]
            cells = []
            for g in runs:
                r = matched[g].loc[lv]
                cells += [fmt(r.raw, r.raw_std), fmt(r.matched, r.matched_std)]
            tables.append(f"| {lv} | {int(f0.n)} | {f0.median_points:.0f} | " + " | ".join(cells) + " |")
        summary[f"{col}_matched"] = {g: {str(k): {kk: (None if pd.isna(vv) else float(vv)) for kk, vv in v.items()}
                                          for k, v in r.iterrows()} for g, r in matched.items()}

    # ---- what happens to objects with no graph ----
    tables.append("\n## Objects with no graph\n")
    tables.append("Without self-loops, an object whose graph has no edges gives the same output whatever its "
                  "points, so each trained model sends all of them to one class. Which class is arbitrary per "
                  "seed. Accuracy on objects that do have a graph isolates the graph's quality from that lottery.\n")
    tables.append("| Graph | Objects with no graph | Predicted class for them, per seed | "
                  "Balanced acc. on objects with a graph |")
    tables.append("|---|---|---|---|")
    summary["empty_graphs"] = {}
    for g, preds in runs.items():
        d = diag[diag.graph == g]
        empty = set(d.obj[d.status != "ok"])
        per_seed, with_graph = [], []
        for p in preds:
            e = p[p.obj.isin(empty)]
            if len(e):
                top = e.pred.value_counts(normalize=True)
                per_seed.append(f"{CLASSES[int(top.index[0])]} {100 * top.iloc[0]:.0f}%")
            ok = p[~p.obj.isin(empty)]
            with_graph.append(balanced_accuracy(ok.y.values, ok.pred.values))
        summary["empty_graphs"][g] = {"objects": len(empty), "predicted": per_seed,
                                      "bacc_with_graph": float(np.mean(with_graph))}
        tables.append(f"| {GRAPH_LABEL[g]} | {len(empty)} ({100 * len(empty) / len(d):.1f}%) | "
                      f"{', '.join(per_seed) or '–'} | "
                      f"{fmt(np.mean(with_graph), np.std(with_graph, ddof=1) if len(with_graph) > 1 else np.nan)} |")

    # ---- per-class recall ----
    tables.append("\n## Recall per class\n")
    tables.append("| Graph | " + " | ".join(f"{c} (all)" for c in CLASSES) + " | "
                  + " | ".join(f"{c} (<20 points)" for c in CLASSES) + " |")
    tables.append("|---|" + "---|" * (2 * len(CLASSES)))
    summary["recall"] = {}
    for g, preds in runs.items():
        cells, rec = [], {}
        for subset, mask_fn in (("all", lambda m: np.ones(len(m), bool)), ("lt20", lambda m: m.num_points.values < 20)):
            for c, name in enumerate(CLASSES):
                vals = []
                for p in preds:
                    m = p.merge(meta[["obj", "num_points"]], on="obj")
                    sel = mask_fn(m) & (m.y.values == c)
                    vals.append(float(np.mean(m.pred.values[sel] == c)) if sel.any() else np.nan)
                rec[f"{name}_{subset}"] = float(np.mean(vals))
                cells.append(fmt(np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else np.nan))
        summary["recall"][g] = rec
        tables.append(f"| {GRAPH_LABEL[g]} | " + " | ".join(cells) + " |")

    # ---- ablation: self-loops ----
    loops = load_runs(ROOT / cfg["outputs_dir"], tag="_selfloop")
    if loops:
        tables.append("\n## Ablation: add a self-loop to every point\n")
        tables.append("Without self-loops a point with no neighbours contributes nothing, so an object whose graph "
                      "has no edges gets a constant prediction. With them, such an object falls back to a per-point "
                      "MLP + max-pool (PointNet). Balanced accuracy; seeds per cell in the header.\n")
        cols = [(g, runs, "") for g in runs if g in loops] + [(g, loops, " + self-loops") for g in runs if g in loops]
        cols = sorted(cols, key=lambda c: (GRAPHS.index(c[0]), c[2]))
        tables.append("| Points | " + " | ".join(f"{GRAPH_LABEL[g]}{suffix} ({len(src[g])})" for g, src, suffix in cols) + " |")
        tables.append("|---|" + "---|" * len(cols))
        abl = {(g, suffix): grouped_scores(src[g], meta, "points_bin") for g, src, suffix in cols}
        for lv in POINT_LABELS:
            cells = [fmt(abl[(g, sfx)].loc[lv, "bacc"], abl[(g, sfx)].loc[lv, "bacc_std"]) for g, _, sfx in cols]
            tables.append(f"| {lv} | " + " | ".join(cells) + " |")
        overall = [fmt(np.mean([balanced_accuracy(p.y.values, p.pred.values) for p in src[g]]),
                       np.std([balanced_accuracy(p.y.values, p.pred.values) for p in src[g]], ddof=1) if len(src[g]) > 1 else np.nan)
                   for g, src, _ in cols]
        tables.append("| **all** | " + " | ".join(overall) + " |")
        summary["ablation_self_loops"] = {f"{g}{sfx.strip().replace(' ', '')}": {str(k): float(v.bacc) for k, v in r.iterrows()}
                                          for (g, sfx), r in abl.items()}

    # ---- structure table ----
    tables.append("\n## Graph structure by points per object (test split)\n")
    tables.append("Degenerate = no edges at all (Delaunay: fewer than 4 points or all on one plane). "
                  "Components and cross-ring share are medians over objects with at least one edge.\n")
    tables.append("| Points | " + " | ".join(f"{GRAPH_LABEL[g]} degenerate" for g in runs) + " | "
                  + " | ".join(f"{GRAPH_LABEL[g]} components" for g in runs) + " | "
                  + " | ".join(f"{GRAPH_LABEL[g]} cross-ring edges" for g in runs) + " |")
    tables.append("|---|" + "---|" * (3 * len(runs)))
    structure = {}
    for lv in POINT_LABELS:
        sub = diag[diag.points_bin == lv]
        if sub.empty:
            continue
        cells_d, cells_c, cells_r = [], [], []
        for g in runs:
            s = sub[sub.graph == g]
            ok = s[s.edges > 0]
            d = float(np.mean(s.status != "ok"))
            c = float(ok.components.median()) if len(ok) else np.nan
            r = float(ok.cross_ring_edges.median()) if len(ok) else np.nan
            structure.setdefault(g, {})[lv] = {"degenerate": d, "median_components": c, "median_cross_ring": r,
                                               "delaunay_status": s.status.value_counts().to_dict()}
            cells_d.append(f"{100 * d:.0f}%")
            cells_c.append("–" if np.isnan(c) else f"{c:.0f}")
            cells_r.append("–" if np.isnan(r) else f"{100 * r:.0f}%")
        tables.append(f"| {lv} | " + " | ".join(cells_d + cells_c + cells_r) + " |")
    summary["structure"] = structure

    # provenance: each run's config, timings and training curve (small) next to the tables
    import shutil
    for run_json in sorted((ROOT / cfg["outputs_dir"]).glob("*/seed*/run.json")):
        dest = out_dir / "runs" / run_json.parent.parent.name / run_json.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("run.json", "train_log.csv"):
            if (run_json.parent / name).exists():
                shutil.copy2(run_json.parent / name, dest / name)

    (out_dir / "tables.md").write_text("\n".join(tables) + "\n", encoding="utf-8")
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2, default=str)
    print("\n".join(tables))

    plot_accuracy_vs_points(grouped["points_bin"], diag, runs, out_dir / "accuracy_vs_points.png")
    plot_distant_car(datasets, cache, meta, out_dir / "distant_car_graphs.png")


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plot_accuracy_vs_points(res, diag, runs, path):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True,
                                  gridspec_kw={"height_ratios": [2.6, 1], "hspace": 0.12})
    x = np.arange(len(POINT_LABELS))
    # Share of objects per bin whose graph has no edges. Where that is almost all of them, the model's
    # output there is one fixed class chosen arbitrarily per seed, so the bin is not scored for that graph.
    no_graph = {g: np.array([np.mean(diag[(diag.graph == g) & (diag.points_bin == lv)].status != "ok")
                             if ((diag.graph == g) & (diag.points_bin == lv)).any() else np.nan
                             for lv in POINT_LABELS]) for g in runs}
    curves = {}
    for g in runs:
        r = res[g].reindex(POINT_LABELS)
        m, s = r.bacc.values * 100, np.nan_to_num(r.bacc_std.values * 100)
        m = np.where(no_graph[g] > 0.9, np.nan, m)
        curves[g] = m
        ax.fill_between(x, m - s, m + s, color=GRAPH_COLOR[g], alpha=0.15, linewidth=0)
        ax.plot(x, m, color=GRAPH_COLOR[g], linewidth=2, solid_capstyle="round", label=GRAPH_LABEL[g])
        full = (r.classes.values == len(CLASSES)) & ~np.isnan(m)
        part = (r.classes.values != len(CLASSES)) & ~np.isnan(m)
        ax.scatter(x[full], m[full], s=34, color=GRAPH_COLOR[g], edgecolors="white", linewidths=1.5, zorder=3)
        ax.scatter(x[part], m[part], s=34, facecolors="white", edgecolors=GRAPH_COLOR[g], linewidths=1.8, zorder=3)
    stack = np.array(list(curves.values()))
    spread = [np.nan if np.isnan(stack[:, i]).any() else np.min(np.diff(np.sort(stack[:, i]))) if len(stack) > 1 else 0
              for i in range(len(x))]
    at = int(np.nanargmax(spread)) if not np.all(np.isnan(spread)) else len(x) - 1
    if np.nanmax(spread) >= 3.5:  # enough room for 9pt labels; otherwise the legend alone carries identity
        top = max(curves, key=lambda g: curves[g][at])
        for g, m in curves.items():
            # lines rise to the right: the top label sits above-left of its point, the others below-right
            off, ha = ((-8, 7), "right") if g == top else ((9, -9), "left")
            ax.annotate(GRAPH_LABEL[g], (x[at], m[at]), xytext=off, textcoords="offset points",
                        ha=ha, va="center", fontsize=9, color=INK)
    ax.axhline(100 / 3, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(len(x) - 1.2, 100 / 3 + 1.5, "chance 33%", fontsize=8.5, color=INK2, ha="right")
    ax.set_ylabel("Balanced accuracy (%)", color=INK2, fontsize=9.5)
    ax.set_ylim(-3, 103)
    unscored = [g for g in runs if no_graph[g][0] > 0.9]
    if unscored:
        names = " and ".join(GRAPH_LABEL[g] for g in unscored)
        ax.annotate(f"{names}: no graph for\nalmost every object here,\nso not scored (lower panel)",
                    xy=(0, 8), xytext=(0.25, 8), fontsize=8.5, color=INK2, va="center")
    ax.set_xlim(-0.4, len(x) - 0.2)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1.0, 0.56), labelcolor=INK)
    ax.set_title("Accuracy against LiDAR points per object (KITTI val)", loc="left", fontsize=11.5, color=INK, pad=10)

    for g in runs:
        sub = diag[diag.graph == g]
        frac = [100 * np.mean(sub[sub.points_bin == lv].status != "ok") if (sub.points_bin == lv).any() else np.nan
                for lv in POINT_LABELS]
        ax2.plot(x, frac, color=GRAPH_COLOR[g], linewidth=2, marker="o", markersize=5,
                 markeredgecolor="white", markeredgewidth=1.5)
    ax2.set_ylabel("Objects with\nno graph (%)", color=INK2, fontsize=9.5)
    ax2.set_ylim(-5, 105)
    _style(ax2)
    counts = diag[diag.graph == next(iter(runs))].groupby("points_bin", observed=False).size().reindex(POINT_LABELS)
    ax2.set_xticks(x, [f"{lv}\nn={int(c):,}" for lv, c in zip(POINT_LABELS, counts)])
    ax2.set_xlabel("LiDAR points on the object", color=INK2, fontsize=9.5)
    fig.text(0.0, -0.005, f"Balanced accuracy = mean recall over Car, Pedestrian, Cyclist. Hollow marker: the bin has "
             f"fewer than {MIN_CLASS_COUNT} objects of some class, so only the\nremaining classes are averaged "
             "(1–3 points: Car only). Bands: ± 1 std over 3 seeds. Lower panel: objects whose graph has no edges at all.",
             fontsize=8, color=INK2, ha="left", va="top", transform=fig.transFigure)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def pick_distant_car(meta: pd.DataFrame, test_objs: np.ndarray) -> int:
    """A clearly labelled car 40-50 m away with 40-80 returns: the regime where graphs disagree."""
    m = meta.set_index("obj").loc[test_objs]
    cand = m[(m.cls == 0) & m.range_m.between(40, 50) & m.num_points.between(40, 80)
             & (m.occluded == 0) & (m.truncated == 0)]
    return int((cand.num_points - 60).abs().sort_values(kind="stable").index[0])


def distant_car_figure(datasets, cache, meta, azim: float = -62.0, figsize=(12, 3.9), caption: bool = True,
                       top: float = 0.84):
    """Figure 2: one distant test car drawn with each graph. Returns the matplotlib figure."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    any_ds = next(iter(datasets.values()))
    obj = pick_distant_car(meta, any_ds.indices)
    j = int(np.nonzero(any_ds.indices == obj)[0][0])
    pts = cache.raw_points(obj)[any_ds.kept[j]]  # metres, box frame
    row = meta.set_index("obj").loc[obj]

    fig = plt.figure(figsize=figsize)
    for k, (g, ds) in enumerate(datasets.items()):
        ax = fig.add_subplot(1, len(datasets), k + 1, projection="3d")
        e = ds.edges[j]
        und = np.unique(np.sort(e, axis=0), axis=1)
        if und.shape[1]:
            segs = np.stack([pts[und[0]], pts[und[1]]], axis=1)
            ax.add_collection3d(Line3DCollection(segs, colors=GRAPH_COLOR[g], linewidths=0.9, alpha=0.75))
        ax.scatter(*pts.T, s=9, color=INK, depthshade=False, linewidths=0)
        n_comp = connected_components(coo_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(len(pts),) * 2),
                                      directed=False)[0] if e.size else len(pts)
        ax.set_title(f"{GRAPH_LABEL[g]}\n{und.shape[1]} edges · {n_comp} component{'s' if n_comp != 1 else ''}",
                     fontsize=10.5, color=INK, pad=0)
        lo, hi = pts.min(0), pts.max(0)
        c, r = (lo + hi) / 2, (hi - lo).max() / 2 * 0.78
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=18, azim=azim)
        ax.set_axis_off()
    fig.suptitle(f"One car, {row.range_m:.0f} m away, {int(row.num_points)} LiDAR points (KITTI val frame "
                 f"{int(cache.meta['frame'][obj]):06d})", fontsize=11.5, color=INK, x=0.02, ha="left")
    if caption:
        fig.text(0.02, 0.025, "Same points in every panel. Radius uses one epsilon, calibrated on dense objects: on a "
                 "distant object it only links points along a scan line,\nso the car falls apart into pieces. k-NN and "
                 "Delaunay both reach across scan lines; Delaunay needs at least 4 points that are not all on one plane.",
                 fontsize=8.5, color=INK2, ha="left", va="bottom")
    fig.subplots_adjust(left=0, right=1, top=top, bottom=0.04 if caption else 0, wspace=-0.05)
    return fig


def plot_distant_car(datasets, cache, meta, path):
    import matplotlib.pyplot as plt

    fig = distant_car_figure(datasets, cache, meta)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def load_test_graphs(cfg: dict, cache: ObjectCache) -> dict:
    """Test-split datasets for each trained graph type, built with each run's own config."""
    out = {}
    for g in GRAPHS:
        runs = sorted((ROOT / cfg["outputs_dir"] / g).glob("seed*/run.json"))
        if runs:
            rj = json.load(open(runs[0]))
            out[g] = KittiObjectGraphs(cache, "test", rj["config"], rj["graph"])
    return out


if __name__ == "__main__":
    main()
