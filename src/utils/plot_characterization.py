import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


GRAPH_ORDER = ["knn", "radius", "delaunay", "alpha"]
GRAPH_LABELS = {
    "knn": "k-NN",
    "radius": "Radius",
    "delaunay": "Delaunay",
    "alpha": "Alpha-Complex",
}
GRAPH_COLORS = {
    "knn": "#2563eb",
    "radius": "#059669",
    "delaunay": "#dc2626",
    "alpha": "#d97706",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Plot graph characterization diagnostics.")
    parser.add_argument(
        "--results",
        type=str,
        default=os.path.join("results", "modelnet40", "characterization_results.json"),
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join("results", "modelnet40", "figures"),
    )
    return parser.parse_args()


def plot_edge_length_distributions(results, out_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    for graph_type in GRAPH_ORDER:
        distribution = results["graphs"][graph_type]["edge_length_distribution"]
        bin_edges = np.asarray(distribution["bin_edges"], dtype=float)
        if bin_edges[0] <= 0.0 and bin_edges.shape[0] > 1:
            bin_edges[0] = max(bin_edges[1] * 1e-3, 1e-6)
        label = (
            f"{GRAPH_LABELS[graph_type]} "
            f"(mu={distribution['pooled_mean']:.3f}, "
            f"sigma={distribution['pooled_std']:.3f}, "
            f"max={distribution['pooled_max']:.3f})"
        )
        ax.stairs(
            distribution["counts"],
            bin_edges,
            label=label,
            linewidth=2,
            color=GRAPH_COLORS[graph_type],
            fill=False,
        )

    ax.set_title("Edge Length Distributions")
    ax.set_xlabel("Edge Length (log scale)")
    ax.set_ylabel("Count (log scale)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out_path = os.path.join(out_dir, "edge_length_distributions.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_quantile_sweep(results, out_dir):
    sweep = results["alpha_quantile_sweep"]
    quantiles = np.asarray(sweep["quantiles"], dtype=float)
    panels = [
        ("edge_count_mean", "Edge Count"),
        ("mean_degree_mean", "Mean Degree"),
        ("max_edge_length_mean", "Max Edge Length"),
        ("largest_component_percent_mean", "Largest Component (%)"),
        ("isolated_nodes_mean", "Isolated Nodes"),
        ("clustering_coefficient_mean", "Clustering Coefficient"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
    for axis, (key, title) in zip(axes.flat, panels):
        axis.plot(quantiles, sweep[key], color=GRAPH_COLORS["alpha"], linewidth=2)
        axis.set_title(title)
        axis.set_xlabel("Alpha Quantile q")
        axis.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("Alpha-Complex Quantile Sweep", fontsize=14)
    fig.tight_layout()
    out_path = os.path.join(out_dir, "alpha_quantile_sweep.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_spectral_diagnostics(results, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    lambda2_means = [
        results["graphs"][graph_type]["aggregate"]["algebraic_connectivity"]["mean"]
        for graph_type in GRAPH_ORDER
    ]
    lambda2_stds = [
        results["graphs"][graph_type]["aggregate"]["algebraic_connectivity"]["std"]
        for graph_type in GRAPH_ORDER
    ]
    axes[0].bar(
        [GRAPH_LABELS[name] for name in GRAPH_ORDER],
        lambda2_means,
        yerr=lambda2_stds,
        color=[GRAPH_COLORS[name] for name in GRAPH_ORDER],
        alpha=0.85,
        capsize=4,
    )
    axes[0].set_title("Algebraic Connectivity (lambda_2)")
    axes[0].set_ylabel("lambda_2")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.3)

    eigenvalue_index = np.arange(1, 1 + len(results["graphs"]["knn"]["aggregate"]["laplacian_eigenvalues_mean"]))
    for graph_type in GRAPH_ORDER:
        eigenvalues = results["graphs"][graph_type]["aggregate"]["laplacian_eigenvalues_mean"]
        axes[1].plot(
            eigenvalue_index,
            eigenvalues,
            label=GRAPH_LABELS[graph_type],
            color=GRAPH_COLORS[graph_type],
            linewidth=2,
        )

    axes[1].set_title("Smallest 30 Laplacian Eigenvalues")
    axes[1].set_xlabel("Eigenvalue Index")
    axes[1].set_ylabel("lambda_i")
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "spectral_diagnostics.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_graph_construction_comparison(results, out_dir):
    sample = results["comparison_sample"]
    positions = np.asarray(sample["positions_2d"], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    for axis, graph_type in zip(axes.flat, GRAPH_ORDER):
        edges = np.asarray(sample["graphs"][graph_type]["edges"], dtype=int)
        if edges.size > 0:
            segments = positions[edges]
            line_collection = LineCollection(
                segments,
                colors=GRAPH_COLORS[graph_type],
                linewidths=0.3,
                alpha=0.35,
            )
            axis.add_collection(line_collection)

        axis.scatter(positions[:, 0], positions[:, 1], s=6, c="#111827", alpha=0.8)
        axis.set_title(GRAPH_LABELS[graph_type])
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_aspect("equal", adjustable="box")

    fig.suptitle(
        f"Graph Construction Comparison (sample {sample['sample_index']}, label {sample['label']})",
        fontsize=14,
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, "graph_construction_comparison.png")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.results, "r", encoding="utf-8") as handle:
        results = json.load(handle)

    plot_edge_length_distributions(results, args.out_dir)
    plot_quantile_sweep(results, args.out_dir)
    plot_spectral_diagnostics(results, args.out_dir)
    plot_graph_construction_comparison(results, args.out_dir)


if __name__ == "__main__":
    main()
