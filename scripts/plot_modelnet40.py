"""
Regenerate the ModelNet40-C figures in results/modelnet40/figures/.
Reads training runs from outputs/<graph>/ and results/modelnet40/characterization_results.json.
"""
import json
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(PROJECT, "results", "modelnet40")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Colour palette (matching existing figures) ─────────────────────────
COLORS = {
    "knn":      "#3B6FA0",   # dark blue
    "radius":   "#5CB85C",   # green
    "delaunay": "#C0392B",   # red
    "alpha":    "#D4A017",   # gold
}
LABELS = {
    "knn":      "k-NN",
    "radius":   "Radius",
    "delaunay": "Delaunay",
    "alpha":    "α-complex",
}

# ── Helpers ────────────────────────────────────────────────────────────
def load_corruption(name):
    path = os.path.join(PROJECT, "outputs", name, "corruption_results.json")
    with open(path) as f:
        return json.load(f)

def load_train_log(name):
    path = os.path.join(PROJECT, "outputs", name, "train_log.csv")
    epochs, train_loss, train_acc, test_acc = [], [], [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            train_acc.append(float(row["train_acc"]))
            test_acc.append(float(row["test_acc"]))
    return epochs, train_loss, train_acc, test_acc


# ══════════════════════════════════════════════════════════════════════
# 1. ROBUSTNESS CURVES  (CRITICAL FIX — now includes Delaunay)
# ══════════════════════════════════════════════════════════════════════
def plot_robustness_curves():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), dpi=150)

    for name in ["knn", "radius", "delaunay"]:
        cr = load_corruption(name)

        # ── Dropout ──
        sev = [0, 1, 2, 3, 4, 5]
        acc = [cr["clean"]["0"]] + [cr["dropout"][str(s)] for s in range(1, 6)]
        axes[0].plot(sev, acc, "o-", color=COLORS[name], label=LABELS[name],
                     linewidth=2, markersize=7)

        # ── Gaussian ──
        acc_g = [cr["clean"]["0"]] + [cr["gaussian"][str(s)] for s in range(1, 6)]
        axes[1].plot(sev, acc_g, "o-", color=COLORS[name], label=LABELS[name],
                     linewidth=2, markersize=7)

    for ax, title in zip(axes, ["Point Dropout", "Additive Gaussian Noise"]):
        ax.set_xlabel("Severity", fontsize=12)
        ax.set_ylabel("Accuracy", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylim(0.55, 0.92)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle("ModelNet40-C Robustness Curves", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "robustness_curves.png"), bbox_inches="tight")
    plt.close(fig)
    print("  [OK] robustness_curves.png (with Delaunay)")


# ══════════════════════════════════════════════════════════════════════
# 2. OCCLUSION BAR CHART  (updated with Delaunay)
# ══════════════════════════════════════════════════════════════════════
def plot_occlusion_bar():
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    names = ["knn", "radius", "delaunay"]
    accs = []
    for name in names:
        cr = load_corruption(name)
        accs.append(cr["occlusion"]["1"])

    bars = ax.bar([LABELS[n] for n in names], accs,
                  color=[COLORS[n] for n in names], width=0.5, edgecolor="white")
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.1%}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Occlusion (Half-Space, Severity 1)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 0.55)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "occlusion_bar.png"), bbox_inches="tight")
    plt.close(fig)
    print("  [OK] occlusion_bar.png (all 3 graphs)")


# ══════════════════════════════════════════════════════════════════════
# 3. TRAINING CONVERGENCE CURVES
# ══════════════════════════════════════════════════════════════════════
def plot_training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), dpi=150)

    for name in ["knn", "radius", "delaunay"]:
        epochs, train_loss, train_acc, test_acc = load_train_log(name)
        axes[0].plot(epochs, train_loss, color=COLORS[name], label=LABELS[name],
                     linewidth=1.5, alpha=0.85)
        axes[1].plot(epochs, test_acc, color=COLORS[name], label=LABELS[name],
                     linewidth=1.5, alpha=0.85)

    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Training Loss", fontsize=12)
    axes[0].set_title("Training Loss", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)
    axes[0].set_yscale("log")

    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Test Accuracy", fontsize=12)
    axes[1].set_title("Test Accuracy", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)
    axes[1].set_ylim(0.5, 0.92)

    fig.suptitle("Training Convergence", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "training_convergence.png"), bbox_inches="tight")
    plt.close(fig)
    print("  [OK] training_convergence.png")


# ══════════════════════════════════════════════════════════════════════
# 4. GROUPED CORRUPTION COMPARISON BAR CHART
# ══════════════════════════════════════════════════════════════════════
def plot_corruption_comparison():
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)

    corruption_labels = ["Clean", "Gauss. S5", "Drop. S5", "Occl. S1"]
    names = ["knn", "radius", "delaunay"]
    n_groups = len(corruption_labels)
    n_bars = len(names)
    bar_width = 0.22
    x = np.arange(n_groups)

    for i, name in enumerate(names):
        cr = load_corruption(name)
        vals = [
            cr["clean"]["0"],
            cr["gaussian"]["5"],
            cr["dropout"]["5"],
            cr["occlusion"]["1"],
        ]
        bars = ax.bar(x + i * bar_width, vals, bar_width,
                      color=COLORS[name], label=LABELS[name],
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                    f"{val:.1%}", ha="center", va="bottom", fontsize=8,
                    fontweight="bold", rotation=0)

    ax.set_xticks(x + bar_width)
    ax.set_xticklabels(corruption_labels, fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Corruption Comparison Across Graph Constructions", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "corruption_comparison.png"), bbox_inches="tight")
    plt.close(fig)
    print("  [OK] corruption_comparison.png")


# ══════════════════════════════════════════════════════════════════════
# 5. RELATIVE DEGRADATION HEATMAP
# ══════════════════════════════════════════════════════════════════════
def plot_degradation_heatmap():
    fig, ax = plt.subplots(figsize=(8, 2.5), dpi=150)

    names = ["knn", "radius", "delaunay"]
    corruption_types = ["Gaussian S1", "Gaussian S3", "Gaussian S5",
                        "Dropout S1", "Dropout S3", "Dropout S5", "Occlusion S1"]
    
    data = []
    for name in names:
        cr = load_corruption(name)
        clean = cr["clean"]["0"]
        row = [
            (cr["gaussian"]["1"] - clean) / clean * 100,
            (cr["gaussian"]["3"] - clean) / clean * 100,
            (cr["gaussian"]["5"] - clean) / clean * 100,
            (cr["dropout"]["1"] - clean) / clean * 100,
            (cr["dropout"]["3"] - clean) / clean * 100,
            (cr["dropout"]["5"] - clean) / clean * 100,
            (cr["occlusion"]["1"] - clean) / clean * 100,
        ]
        data.append(row)
    
    data = np.array(data)
    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=-65, vmax=0)
    
    ax.set_xticks(range(len(corruption_types)))
    ax.set_xticklabels(corruption_types, fontsize=9, rotation=30, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([LABELS[n] for n in names], fontsize=11)
    
    for i in range(len(names)):
        for j in range(len(corruption_types)):
            text_color = "white" if data[i, j] < -30 else "black"
            ax.text(j, i, f"{data[i,j]:.1f}%", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=text_color)
    
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Relative Accuracy Change (%)", fontsize=10)
    ax.set_title("Relative Degradation From Clean Baseline", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "degradation_heatmap.png"), bbox_inches="tight")
    plt.close(fig)
    print("  [OK] degradation_heatmap.png")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating figures...")
    plot_robustness_curves()
    plot_occlusion_bar()
    plot_training_curves()
    plot_corruption_comparison()
    plot_degradation_heatmap()
    print("\nAll figures saved to:", FIG_DIR)
