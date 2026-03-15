import torch
import numpy as np
from torch_geometric.data import Data

def gaussian_noise(pos, sigma):
    """Adds N(0, sigma^2) noise to point coordinates."""
    noise = torch.randn_like(pos) * sigma
    return pos + noise

def random_dropout(pos, y, drop_rate):
    """Randomly drop points. Returns points and targets."""
    num_points = pos.shape[0]
    num_keep = int(num_points * (1.0 - drop_rate))
    if num_keep == 0:
        return pos, y # Prevent empty point clouds
        
    indices = torch.randperm(num_points)[:num_keep]
    return pos[indices], y

def halfspace_occlusion(pos, y):
    """Removes a random half-space split from the centroid."""
    centroid = pos.mean(dim=0)
    normal = torch.randn(3, device=pos.device)
    normal = normal / torch.norm(normal)
    
    # Points where dot product with normal is > 0 are kept
    dot_products = ((pos - centroid) * normal).sum(dim=-1)
    mask = dot_products > 0
    
    # If halfspace removes all points (unlikely but possible), keep all
    if mask.sum() == 0:
        return pos, y
        
    return pos[mask], y

def apply_corruption(batch, corruption_type, severity):
    """
    Applies corruption to a batched graph.
    Note: Since dropout/occlusion changes node counts, it breaks batch structures.
    We process them individually.
    """
    data_list = []
    
    # Split batch into individual graphs
    for i in range(batch.batch.max().item() + 1):
        mask = batch.batch == i
        pos = batch.pos[mask]
        
        # y might be correctly batched as single values, or expanded
        if hasattr(batch, 'y') and batch.y is not None:
            if batch.y.size(0) == batch.batch.max().item() + 1:
                y = batch.y[i:i+1]
            elif batch.y.size(0) == batch.pos.size(0):
                # Node-level targets (unlikely for classification, but just in case block)
                y = batch.y[mask][0:1] # Just take first, assuming graph classification
            else:
                y = batch.y # fallback
        else:
            y = None

        if corruption_type == 'gaussian':
            # Sigma levels 1->5 mapping to 0.01 -> 0.05
            sigma = severity * 0.01
            pos = gaussian_noise(pos, sigma)
        elif corruption_type == 'dropout':
            # Severity 1->5 mapping to 10% -> 50%
            drop_rate = severity * 0.1
            pos, y = random_dropout(pos, y, drop_rate)
        elif corruption_type == 'occlusion':
            # Occlusion only has 1 level basically (half-space cut is binary).
            # But we could do more severe cuts. For now severity is ignored.
            if severity > 0: # Only apply if severity > 0
                pos, y = halfspace_occlusion(pos, y)
                
        data = Data(pos=pos, y=y)
        data_list.append(data)
        
    from torch_geometric.data import Batch
    return Batch.from_data_list(data_list)
