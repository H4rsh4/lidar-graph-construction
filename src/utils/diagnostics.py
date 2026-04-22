import torch
import numpy as np
from torch_geometric.utils import degree
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components


def to_simple_undirected_edge_index(edge_index, num_nodes=None):
    """
    Remove duplicate directions/self-loops and return a simple undirected edge
    index with canonical ordering (u < v).
    """
    if edge_index is None or edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    edge_index = edge_index.detach().cpu().long()
    row, col = edge_index

    valid_mask = row != col
    if num_nodes is not None:
        valid_mask &= (row >= 0) & (col >= 0) & (row < num_nodes) & (col < num_nodes)

    if not valid_mask.any():
        return torch.empty((2, 0), dtype=torch.long)

    row = row[valid_mask]
    col = col[valid_mask]

    canonical = torch.stack(
        [torch.minimum(row, col), torch.maximum(row, col)],
        dim=0,
    )
    unique_edges = torch.unique(canonical.T, dim=0)
    return unique_edges.T.contiguous()


def compute_edge_lengths(pos, edge_index):
    """
    Compute Euclidean edge lengths for a simple undirected interpretation of the
    provided graph.
    """
    if edge_index is None or edge_index.numel() == 0:
        return torch.empty(0, dtype=pos.dtype, device=pos.device)

    simple_edge_index = to_simple_undirected_edge_index(edge_index, num_nodes=pos.size(0))
    if simple_edge_index.numel() == 0:
        return torch.empty(0, dtype=pos.dtype, device=pos.device)

    src, dst = simple_edge_index.to(pos.device)
    return torch.linalg.norm(pos[src] - pos[dst], dim=1)


def compute_laplacian_spectrum(edge_index, num_nodes, k=30):
    """
    Compute the smallest k eigenvalues of the unnormalized graph Laplacian.
    """
    if num_nodes <= 0:
        return np.array([], dtype=np.float64)

    simple_edge_index = to_simple_undirected_edge_index(edge_index, num_nodes=num_nodes)
    target_k = min(int(k), num_nodes)
    if target_k <= 0:
        return np.array([], dtype=np.float64)

    if simple_edge_index.numel() == 0:
        return np.zeros(target_k, dtype=np.float64)

    adjacency = _build_sparse_adjacency(simple_edge_index, num_nodes)
    laplacian = sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency

    if num_nodes <= 256 or target_k >= num_nodes:
        eigenvalues = np.linalg.eigvalsh(laplacian.toarray())
        spectrum = eigenvalues[:target_k]
    else:
        sparse_k = min(target_k, num_nodes - 1)
        try:
            spectrum = eigsh(
                laplacian.asfptype(),
                k=sparse_k,
                which="SM",
                return_eigenvectors=False,
            )
            spectrum = np.sort(np.real(spectrum))
        except Exception:
            eigenvalues = np.linalg.eigvalsh(laplacian.toarray())
            spectrum = eigenvalues[:target_k]

        if spectrum.shape[0] < target_k:
            dense_values = np.linalg.eigvalsh(laplacian.toarray())
            spectrum = dense_values[:target_k]

    spectrum = np.real_if_close(spectrum)
    spectrum[np.abs(spectrum) < 1e-10] = 0.0
    return spectrum.astype(np.float64, copy=False)


def compute_connected_components(edge_index, num_nodes):
    """
    Return connected-component count, largest component size, and isolated-node
    count for the simple undirected graph.
    """
    if num_nodes <= 0:
        return {
            "num_components": 0,
            "largest_component_size": 0,
            "isolated_nodes": 0,
        }

    simple_edge_index = to_simple_undirected_edge_index(edge_index, num_nodes=num_nodes)
    if simple_edge_index.numel() == 0:
        return {
            "num_components": num_nodes,
            "largest_component_size": 1,
            "isolated_nodes": num_nodes,
        }

    adjacency = _build_sparse_adjacency(simple_edge_index, num_nodes)
    num_components, labels = connected_components(adjacency, directed=False, return_labels=True)
    component_sizes = np.bincount(labels, minlength=num_components)
    node_degrees = np.asarray(adjacency.sum(axis=1)).ravel()

    return {
        "num_components": int(num_components),
        "largest_component_size": int(component_sizes.max()) if component_sizes.size else 0,
        "isolated_nodes": int((node_degrees == 0).sum()),
    }


def compute_average_clustering_coefficient(edge_index, num_nodes):
    """
    Compute the mean local clustering coefficient on the simple undirected graph.
    """
    if num_nodes <= 0:
        return 0.0

    simple_edge_index = to_simple_undirected_edge_index(edge_index, num_nodes=num_nodes)
    if simple_edge_index.numel() == 0:
        return 0.0

    adjacency = _build_sparse_adjacency(simple_edge_index, num_nodes).tocsr()
    node_degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    valid_nodes = node_degrees >= 2
    if not valid_nodes.any():
        return 0.0

    closed_triplets = np.asarray((adjacency @ adjacency).multiply(adjacency).sum(axis=1)).ravel() / 2.0
    coefficients = np.zeros(num_nodes, dtype=np.float64)
    coefficients[valid_nodes] = (
        2.0 * closed_triplets[valid_nodes]
        / (node_degrees[valid_nodes] * (node_degrees[valid_nodes] - 1.0))
    )
    return float(coefficients.mean())


def _build_sparse_adjacency(simple_edge_index, num_nodes):
    if simple_edge_index.numel() == 0:
        return sparse.csr_matrix((num_nodes, num_nodes), dtype=np.float64)

    row = simple_edge_index[0].numpy()
    col = simple_edge_index[1].numpy()
    data = np.ones(row.shape[0], dtype=np.float64)
    adjacency = sparse.coo_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
    adjacency = adjacency + adjacency.T
    adjacency.data[:] = 1.0
    return adjacency.tocsr()

def compute_graph_stats(edge_index, num_nodes):
    """
    Computes diagnostic statistics for a single undirected graph or batched graphs.
    """
    stats = {}
    
    if edge_index is None or edge_index.shape[1] == 0:
        return {
            'num_edges': 0,
            'min_degree': 0.0,
            'mean_degree': 0.0,
            'max_degree': 0.0
        }
    
    # Num edges
    stats['num_edges'] = edge_index.shape[1]
    
    # Degrees (compute using source nodes, row 0)
    row = edge_index[0]
    deg = degree(row, num_nodes, dtype=torch.float)
    
    stats['min_degree'] = deg.min().item()
    stats['max_degree'] = deg.max().item()
    stats['mean_degree'] = deg.mean().item()
    
    return stats

def log_batch_diagnostics(loader, graph_transform, graph_type, num_batches=1):
    """
    Applies the graph_transform to a few batches and prints statistics.
    Useful for sanity checking k-NN degrees vs auto-calibrated radius degrees.
    """
    print(f"\n--- Graph Diagnostics ({graph_type}) ---")
    
    batches_processed = 0
    total_avg_degree = 0.0
    
    for batch in loader:
        # Clone batch to avoid side effects
        batch_transformed = batch.clone()
        batch_transformed = graph_transform(batch_transformed)
        
        num_nodes = batch_transformed.pos.shape[0]
        stats = compute_graph_stats(batch_transformed.edge_index, num_nodes)
        
        print(f"Batch {batches_processed+1}: "
              f"Edges: {stats['num_edges']}, "
              f"Mean Deg: {stats['mean_degree']:.2f}, "
              f"Min Deg: {stats['min_degree']:.2f}, "
              f"Max Deg: {stats['max_degree']:.2f}")
              
        total_avg_degree += stats['mean_degree']
        batches_processed += 1
        
        if batches_processed >= num_batches:
            break
            
    print(f"Overall Mean Degree: {total_avg_degree / batches_processed:.2f}")
    print("--------------------------------------\n")
    return total_avg_degree / batches_processed
