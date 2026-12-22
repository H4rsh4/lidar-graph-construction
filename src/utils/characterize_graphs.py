import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import yaml
from torch_geometric.utils import degree
from tqdm import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.modelnet40 import get_loaders
from src.graphs import build_graph_transform
from src.graphs.alpha_graph import AlphaComplexTransform
from src.utils.diagnostics import (
    compute_average_clustering_coefficient,
    compute_connected_components,
    compute_edge_lengths,
    compute_laplacian_spectrum,
    to_simple_undirected_edge_index,
)


GRAPH_TYPES = ["knn", "radius", "delaunay", "alpha"]
SPECTRUM_K = 30
HISTOGRAM_BINS = 60


def parse_args():
    parser = argparse.ArgumentParser(description="Characterize ModelNet40 graph constructions.")
    parser.add_argument("--config", type=str, default="configs/modelnet40.yaml")
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("results", "modelnet40", "characterization_results.json"),
    )
    return parser.parse_args()


def summarize(values):
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def clone_data(data):
    return data.clone() if hasattr(data, "clone") else copy.deepcopy(data)


def project_to_2d(points):
    centered = points - points.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T


def compute_sample_metrics(pos, edge_index):
    num_nodes = pos.size(0)
    simple_edge_index = to_simple_undirected_edge_index(edge_index, num_nodes=num_nodes)
    edge_lengths = compute_edge_lengths(pos, simple_edge_index).detach().cpu().numpy()

    if simple_edge_index.numel() > 0:
        degree_sources = torch.cat([simple_edge_index[0], simple_edge_index[1]], dim=0)
        node_degrees = degree(degree_sources, num_nodes=num_nodes, dtype=torch.float).cpu().numpy()
    else:
        node_degrees = np.zeros(num_nodes, dtype=np.float64)

    components = compute_connected_components(simple_edge_index, num_nodes)
    spectrum = compute_laplacian_spectrum(simple_edge_index, num_nodes, k=SPECTRUM_K)
    algebraic_connectivity = float(spectrum[1]) if spectrum.shape[0] > 1 else 0.0
    clustering = compute_average_clustering_coefficient(simple_edge_index, num_nodes)

    sample_metrics = {
        "edge_count": int(simple_edge_index.shape[1]),
        "edge_length_mean": float(edge_lengths.mean()) if edge_lengths.size else 0.0,
        "edge_length_std": float(edge_lengths.std()) if edge_lengths.size else 0.0,
        "edge_length_max": float(edge_lengths.max()) if edge_lengths.size else 0.0,
        "degree_min": float(node_degrees.min()) if node_degrees.size else 0.0,
        "degree_mean": float(node_degrees.mean()) if node_degrees.size else 0.0,
        "degree_max": float(node_degrees.max()) if node_degrees.size else 0.0,
        "num_components": int(components["num_components"]),
        "largest_component_size": int(components["largest_component_size"]),
        "largest_component_fraction": (
            float(components["largest_component_size"]) / float(num_nodes) if num_nodes else 0.0
        ),
        "isolated_nodes": int(components["isolated_nodes"]),
        "algebraic_connectivity": algebraic_connectivity,
        "clustering_coefficient": float(clustering),
        "laplacian_eigenvalues": spectrum.tolist(),
    }
    return sample_metrics, edge_lengths, simple_edge_index, spectrum


def finalize_graph_results(accumulator, histogram_bin_edges):
    sample_stats = accumulator["sample_stats"]
    pooled_edge_lengths = (
        np.concatenate(accumulator["edge_lengths"]) if accumulator["edge_lengths"] else np.array([], dtype=np.float64)
    )

    if pooled_edge_lengths.size > 0:
        histogram_counts, _ = np.histogram(pooled_edge_lengths, bins=histogram_bin_edges)
    else:
        histogram_counts = np.zeros(len(histogram_bin_edges) - 1, dtype=np.int64)

    if accumulator["spectra"]:
        spectrum_matrix = np.vstack(accumulator["spectra"])
    else:
        spectrum_matrix = np.zeros((0, SPECTRUM_K), dtype=np.float64)

    return {
        "aggregate": {
            "edge_count": summarize([entry["edge_count"] for entry in sample_stats]),
            "edge_length_mean": summarize([entry["edge_length_mean"] for entry in sample_stats]),
            "edge_length_std": summarize([entry["edge_length_std"] for entry in sample_stats]),
            "edge_length_max": summarize([entry["edge_length_max"] for entry in sample_stats]),
            "degree_min": summarize([entry["degree_min"] for entry in sample_stats]),
            "degree_mean": summarize([entry["degree_mean"] for entry in sample_stats]),
            "degree_max": summarize([entry["degree_max"] for entry in sample_stats]),
            "num_components": summarize([entry["num_components"] for entry in sample_stats]),
            "largest_component_size": summarize([entry["largest_component_size"] for entry in sample_stats]),
            "largest_component_fraction": summarize(
                [entry["largest_component_fraction"] for entry in sample_stats]
            ),
            "isolated_nodes": summarize([entry["isolated_nodes"] for entry in sample_stats]),
            "algebraic_connectivity": summarize(
                [entry["algebraic_connectivity"] for entry in sample_stats]
            ),
            "clustering_coefficient": summarize(
                [entry["clustering_coefficient"] for entry in sample_stats]
            ),
            "laplacian_eigenvalues_mean": (
                spectrum_matrix.mean(axis=0).tolist() if spectrum_matrix.size else []
            ),
            "laplacian_eigenvalues_std": (
                spectrum_matrix.std(axis=0).tolist() if spectrum_matrix.size else []
            ),
        },
        "edge_length_distribution": {
            "bin_edges": histogram_bin_edges.tolist(),
            "counts": histogram_counts.tolist(),
            "pooled_mean": float(pooled_edge_lengths.mean()) if pooled_edge_lengths.size else 0.0,
            "pooled_std": float(pooled_edge_lengths.std()) if pooled_edge_lengths.size else 0.0,
            "pooled_max": float(pooled_edge_lengths.max()) if pooled_edge_lengths.size else 0.0,
        },
        "sample_stats": sample_stats,
    }


def main():
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_loader, test_loader = get_loaders(cfg)
    dataset = train_loader.dataset if args.split == "train" else test_loader.dataset
    num_samples = min(args.num_samples, len(dataset))

    transforms = {}
    for graph_type in GRAPH_TYPES:
        graph_cfg = dict(cfg)
        graph_cfg["graph_type"] = graph_type
        transforms[graph_type] = build_graph_transform(
            graph_cfg,
            dataloader=train_loader if graph_type == "radius" else None,
        )

    alpha_quantiles = np.linspace(0.05, 1.0, 20)
    alpha_sweep_transform = AlphaComplexTransform(
        alpha_quantile=cfg.get("alpha_quantile", 0.75),
        fallback_to_delaunay=False,
    )

    graph_accumulators = {
        graph_type: {"sample_stats": [], "edge_lengths": [], "spectra": []}
        for graph_type in GRAPH_TYPES
    }
    sweep_accumulator = {
        float(q): {
            "edge_count": [],
            "mean_degree": [],
            "max_edge_length": [],
            "largest_component_percent": [],
            "isolated_nodes": [],
            "clustering_coefficient": [],
        }
        for q in alpha_quantiles
    }

    comparison_sample = None
    q1_matches = []
    alpha_shorter_than_delaunay = []

    for sample_idx in tqdm(range(num_samples), desc="Characterizing graphs"):
        sample = dataset[sample_idx]
        label_value = int(sample.y.item()) if hasattr(sample, "y") else -1
        pos = sample.pos.detach().cpu()

        per_graph_edges = {}
        delaunay_simple_edge_index = None
        delaunay_max_edge = 0.0

        for graph_type in GRAPH_TYPES:
            transformed = transforms[graph_type](clone_data(sample))
            sample_metrics, edge_lengths, simple_edge_index, spectrum = compute_sample_metrics(
                transformed.pos.detach().cpu(),
                transformed.edge_index.detach().cpu(),
            )
            sample_metrics["sample_index"] = sample_idx
            sample_metrics["label"] = label_value

            graph_accumulators[graph_type]["sample_stats"].append(sample_metrics)
            graph_accumulators[graph_type]["edge_lengths"].append(edge_lengths)
            graph_accumulators[graph_type]["spectra"].append(spectrum)

            per_graph_edges[graph_type] = simple_edge_index
            if graph_type == "delaunay":
                delaunay_simple_edge_index = simple_edge_index
                delaunay_max_edge = sample_metrics["edge_length_max"]
            elif graph_type == "alpha":
                alpha_shorter_than_delaunay.append(sample_metrics["edge_length_max"] < delaunay_max_edge)

        artifacts = alpha_sweep_transform.compute_alpha_artifacts(pos.numpy())
        if artifacts is None:
            raise RuntimeError(f"Alpha-complex artifact construction failed for sample {sample_idx}.")

        for q in alpha_quantiles:
            alpha_edge_index = alpha_sweep_transform.filter_artifacts(
                artifacts,
                alpha_quantile=float(q),
                fallback_to_delaunay=False,
            )
            metrics, _, simple_edge_index, _ = compute_sample_metrics(pos, torch.tensor(alpha_edge_index))

            sweep_accumulator[float(q)]["edge_count"].append(metrics["edge_count"])
            sweep_accumulator[float(q)]["mean_degree"].append(metrics["degree_mean"])
            sweep_accumulator[float(q)]["max_edge_length"].append(metrics["edge_length_max"])
            sweep_accumulator[float(q)]["largest_component_percent"].append(
                metrics["largest_component_fraction"] * 100.0
            )
            sweep_accumulator[float(q)]["isolated_nodes"].append(metrics["isolated_nodes"])
            sweep_accumulator[float(q)]["clustering_coefficient"].append(metrics["clustering_coefficient"])

            if np.isclose(q, 1.0):
                q1_matches.append(torch.equal(simple_edge_index, delaunay_simple_edge_index))

        if comparison_sample is None:
            projected = project_to_2d(pos.numpy())
            comparison_sample = {
                "sample_index": sample_idx,
                "label": label_value,
                "positions_2d": projected.tolist(),
                "graphs": {
                    graph_type: {
                        "edges": per_graph_edges[graph_type].T.tolist(),
                    }
                    for graph_type in GRAPH_TYPES
                },
            }

    if not all(q1_matches):
        raise RuntimeError("Alpha-complex q=1.0 did not match Delaunay edge sets for every sample.")

    pooled_lengths = [
        lengths
        for accumulator in graph_accumulators.values()
        for lengths in accumulator["edge_lengths"]
        if lengths.size > 0
    ]
    pooled_max_length = max((float(lengths.max()) for lengths in pooled_lengths), default=1.0)
    pooled_min_positive = min(
        (float(lengths[lengths > 0].min()) for lengths in pooled_lengths if np.any(lengths > 0)),
        default=1e-6,
    )
    histogram_bin_edges = np.geomspace(
        max(pooled_min_positive * 0.95, 1e-6),
        pooled_max_length,
        HISTOGRAM_BINS + 1,
    )

    output = {
        "meta": {
            "config": args.config,
            "split": args.split,
            "num_samples": num_samples,
            "num_points": int(cfg.get("num_points", 1024)),
            "alpha_quantile_default": float(cfg.get("alpha_quantile", 0.75)),
        },
        "graphs": {
            graph_type: finalize_graph_results(accumulator, histogram_bin_edges)
            for graph_type, accumulator in graph_accumulators.items()
        },
        "alpha_quantile_sweep": {
            "quantiles": [float(q) for q in alpha_quantiles],
            "edge_count_mean": [
                float(np.mean(sweep_accumulator[float(q)]["edge_count"])) for q in alpha_quantiles
            ],
            "mean_degree_mean": [
                float(np.mean(sweep_accumulator[float(q)]["mean_degree"])) for q in alpha_quantiles
            ],
            "max_edge_length_mean": [
                float(np.mean(sweep_accumulator[float(q)]["max_edge_length"])) for q in alpha_quantiles
            ],
            "largest_component_percent_mean": [
                float(np.mean(sweep_accumulator[float(q)]["largest_component_percent"]))
                for q in alpha_quantiles
            ],
            "isolated_nodes_mean": [
                float(np.mean(sweep_accumulator[float(q)]["isolated_nodes"])) for q in alpha_quantiles
            ],
            "clustering_coefficient_mean": [
                float(np.mean(sweep_accumulator[float(q)]["clustering_coefficient"]))
                for q in alpha_quantiles
            ],
        },
        "comparison_sample": comparison_sample,
        "validation": {
            "alpha_q1_matches_delaunay_edge_set": True,
            "alpha_default_shorter_max_edge_than_delaunay_count": int(sum(alpha_shorter_than_delaunay)),
            "alpha_default_shorter_max_edge_than_delaunay_fraction": (
                float(np.mean(alpha_shorter_than_delaunay)) if alpha_shorter_than_delaunay else 0.0
            ),
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(f"Characterization results written to {args.output}")


if __name__ == "__main__":
    main()
