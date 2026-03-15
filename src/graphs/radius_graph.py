import torch
from torch_geometric.data import Data
import numpy as np

class RadiusGraphTransform:
    def __init__(self, epsilon=None, k_target=20, loader=None):
        self.epsilon = epsilon
        
        if self.epsilon == 'auto' or self.epsilon is None:
            if loader is None:
                raise ValueError("If epsilon is auto, a loader must be provided for calibration.")
            self.epsilon = self._calibrate_epsilon(loader, k_target)
            print(f"Calibrated radius graph epsilon to: {self.epsilon:.4f} (target k~{k_target})")
            
    def _calibrate_epsilon(self, loader, k_target, num_samples=100):
        points = []
        samples_collected = 0
        
        for batch in loader:
            if hasattr(batch, 'batch') and batch.batch is not None:
                for target_b in range(batch.batch.max().item() + 1):
                    mask = (batch.batch == target_b)
                    pts = batch.pos[mask]
                    points.append(pts)
                    samples_collected += 1
                    if samples_collected >= num_samples:
                        break
            else:
                points.append(batch.pos)
                samples_collected += 1
                
            if samples_collected >= num_samples:
                break
                
        kth_distances = []
        for pts in points:
            dist_matrix = torch.cdist(pts, pts)
            sorted_dist, _ = torch.sort(dist_matrix, dim=1)
            if k_target < sorted_dist.shape[1]:
                kth_dist = sorted_dist[:, k_target]
                kth_distances.append(kth_dist.mean().item())
                
        if not kth_distances:
            return 0.2 
            
        return np.mean(kth_distances)

    def __call__(self, data: Data) -> Data:
        """
        Construct a radius graph for a batch using pure PyTorch
        to avoid Windows C++ compilation issues with torch-cluster.
        """
        assert hasattr(data, 'pos'), "Data object must have 'pos' attribute."
        
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else None
        edges = []
        
        if batch is not None:
            num_graphs = batch.max().item() + 1
            offset = 0
            for i in range(num_graphs):
                mask = (batch == i)
                pts = data.pos[mask]
                
                dist_matrix = torch.cdist(pts, pts)
                
                # Find pairs where dist < epsilon. We exclude self loops (dist == 0)
                # But due to floating point, we check dist > 1e-6 and dist < epsilon
                valid_mask = (dist_matrix < self.epsilon) & (dist_matrix > 1e-6)
                
                # valid_mask is NxN boolean
                row, col = torch.where(valid_mask)
                
                if row.size(0) > 0:
                    edge_idx = torch.stack([row, col], dim=0) + offset
                    edges.append(edge_idx)
                    
                offset += pts.size(0)
        else:
            pts = data.pos
            dist_matrix = torch.cdist(pts, pts)
            valid_mask = (dist_matrix < self.epsilon) & (dist_matrix > 1e-6)
            row, col = torch.where(valid_mask)
            if row.size(0) > 0:
                edge_index = torch.stack([row, col], dim=0)
                edges.append(edge_index)

        if edges:
            data.edge_index = torch.cat(edges, dim=1)
        else:
            data.edge_index = torch.empty((2, 0), dtype=torch.long, device=data.pos.device)
            
        return data
