import warnings
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import Delaunay
from torch_geometric.data import Data


@dataclass
class AlphaComplexArtifacts:
    simplices: np.ndarray
    circumradii_sq: np.ndarray
    full_edge_index: np.ndarray


class AlphaComplexTransform:
    def __init__(self, alpha_quantile=0.75, fallback_to_delaunay=True):
        if not 0.0 <= alpha_quantile <= 1.0:
            raise ValueError("alpha_quantile must be in [0.0, 1.0].")

        self.alpha_quantile = float(alpha_quantile)
        self.fallback_to_delaunay = fallback_to_delaunay

    def __call__(self, data: Data) -> Data:
        """
        Construct an alpha-complex graph by filtering Delaunay tetrahedra using
        a quantile over tetrahedral circumradius^2 values.
        """
        assert hasattr(data, "pos"), "Data object must have 'pos' attribute."
        batch = data.batch if hasattr(data, "batch") and data.batch is not None else None

        edges = []

        if batch is not None:
            num_graphs = batch.max().item() + 1
            offset = 0
            for graph_idx in range(num_graphs):
                mask = batch == graph_idx
                pts = data.pos[mask].detach().cpu().numpy()
                edge_idx = self.build_edge_index(pts)

                if edge_idx is not None:
                    edges.append(torch.tensor(edge_idx + offset, dtype=torch.long))

                offset += mask.sum().item()
        else:
            pts = data.pos.detach().cpu().numpy()
            edge_idx = self.build_edge_index(pts)
            if edge_idx is not None:
                edges.append(torch.tensor(edge_idx, dtype=torch.long))

        if edges:
            data.edge_index = torch.cat(edges, dim=1).to(data.pos.device)
        else:
            data.edge_index = torch.empty((2, 0), dtype=torch.long, device=data.pos.device)

        return data

    def build_edge_index(self, pts, alpha_quantile=None, fallback_to_delaunay=None):
        artifacts = self.compute_alpha_artifacts(pts)
        return self.filter_artifacts(
            artifacts,
            alpha_quantile=alpha_quantile,
            fallback_to_delaunay=fallback_to_delaunay,
        )

    def compute_alpha_artifacts(self, pts):
        """
        Compute Delaunay tetrahedra plus the circumradius^2 of each tetrahedron.
        """
        if len(pts) < 4:
            return None

        try:
            tri = Delaunay(pts, qhull_options="QJ")
            simplices = tri.simplices
            circumradii_sq = self._compute_circumradii_sq(pts, simplices)
            full_edge_index = self._simplices_to_bidirectional_edges(simplices)
            return AlphaComplexArtifacts(
                simplices=simplices,
                circumradii_sq=circumradii_sq,
                full_edge_index=full_edge_index,
            )
        except Exception as exc:
            warnings.warn(
                f"Alpha-complex construction fell back because Delaunay failed: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

    def filter_artifacts(self, artifacts, alpha_quantile=None, fallback_to_delaunay=None):
        """
        Filter tetrahedra by circumradius^2 quantile and return a bidirectional
        edge index. When filtering removes everything, optionally fall back to
        full Delaunay for train/eval stability.
        """
        if artifacts is None:
            return None

        quantile = self.alpha_quantile if alpha_quantile is None else float(alpha_quantile)
        if not 0.0 <= quantile <= 1.0:
            raise ValueError("alpha_quantile must be in [0.0, 1.0].")

        use_fallback = self.fallback_to_delaunay if fallback_to_delaunay is None else fallback_to_delaunay
        full_edge_index = artifacts.full_edge_index

        if quantile >= 1.0:
            return full_edge_index

        if quantile <= 0.0:
            filtered_edge_index = np.empty((2, 0), dtype=np.int64)
        else:
            finite_mask = np.isfinite(artifacts.circumradii_sq)
            finite_radii_sq = artifacts.circumradii_sq[finite_mask]

            if finite_radii_sq.size == 0:
                filtered_edge_index = np.empty((2, 0), dtype=np.int64)
            else:
                threshold = float(np.quantile(finite_radii_sq, quantile))
                keep_mask = finite_mask & (artifacts.circumradii_sq <= threshold)
                filtered_edge_index = self._simplices_to_bidirectional_edges(artifacts.simplices[keep_mask])

        if filtered_edge_index is None or filtered_edge_index.shape[1] == 0:
            if use_fallback and full_edge_index is not None and full_edge_index.shape[1] > 0:
                warnings.warn(
                    (
                        "Alpha-complex filtering removed all edges at "
                        f"q={quantile:.3f}; falling back to the full Delaunay graph."
                    ),
                    RuntimeWarning,
                    stacklevel=2,
                )
                return full_edge_index

        return filtered_edge_index

    def _compute_circumradii_sq(self, pts, simplices):
        """
        Compute tetrahedral circumradius^2 values by solving for the circumsphere
        center from the equal-distance constraints.
        """
        circumradii_sq = np.full(simplices.shape[0], np.inf, dtype=np.float64)

        for simplex_idx, simplex in enumerate(simplices):
            tetra = pts[simplex].astype(np.float64, copy=False)
            anchor = tetra[0]
            system_matrix = 2.0 * (tetra[1:] - anchor)
            rhs = np.sum(tetra[1:] ** 2, axis=1) - np.sum(anchor ** 2)

            try:
                center = np.linalg.solve(system_matrix, rhs)
            except np.linalg.LinAlgError:
                continue

            circumradii_sq[simplex_idx] = float(np.sum((center - anchor) ** 2))

        return circumradii_sq

    def _simplices_to_bidirectional_edges(self, simplices):
        if simplices is None or simplices.size == 0:
            return np.empty((2, 0), dtype=np.int64)

        edges = []
        for src_idx, dst_idx in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
            edges.append(np.stack([simplices[:, src_idx], simplices[:, dst_idx]], axis=1))

        undirected = np.vstack(edges)
        undirected = np.sort(undirected, axis=1)
        unique_edges = np.unique(undirected, axis=0)

        forward = unique_edges
        backward = unique_edges[:, [1, 0]]
        return np.vstack([forward, backward]).T.astype(np.int64, copy=False)
