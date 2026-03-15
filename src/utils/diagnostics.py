import torch
import numpy as np
from torch_geometric.utils import degree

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
