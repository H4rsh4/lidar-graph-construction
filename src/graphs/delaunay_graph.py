import torch
import numpy as np
from scipy.spatial import Delaunay
from torch_geometric.data import Data

class DelaunayGraphTransform:
    def __call__(self, data: Data) -> Data:
        """
        Construct a 3D Delaunay triangulation (1-skeleton) for each point cloud.
        """
        assert hasattr(data, 'pos'), "Data object must have 'pos' attribute."
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else None
        
        edges = []
        
        # If part of a batch, process each point cloud separately
        if batch is not None:
            num_graphs = batch.max().item() + 1
            offset = 0
            for i in range(num_graphs):
                mask = (batch == i)
                pts = data.pos[mask].cpu().numpy()
                edge_idx = self._compute_delaunay_edges(pts)
                
                if edge_idx is not None:
                    # Shift indices by the offset of the current graph in the batch
                    edge_idx = edge_idx + offset
                    edges.append(torch.tensor(edge_idx, dtype=torch.long))
                    
                offset += mask.sum().item()
        else:
            pts = data.pos.cpu().numpy()
            edge_idx = self._compute_delaunay_edges(pts)
            if edge_idx is not None:
                edges.append(torch.tensor(edge_idx, dtype=torch.long))
                
        if edges:
            edge_index = torch.cat(edges, dim=1).to(data.pos.device)
        else:
            # Fallback to empty graph
            edge_index = torch.empty((2, 0), dtype=torch.long, device=data.pos.device)
            
        data.edge_index = edge_index
        return data
        
    def _compute_delaunay_edges(self, pts):
        """
        Compute the 1-skeleton of the Delaunay triangulation using scipy.
        Returns:
            np.ndarray of shape (2, E) containing edge indices.
        """
        if len(pts) < 4:
            return None # Not enough points for a 3D simplex
            
        try:
            tri = Delaunay(pts, qhull_options="QJ") # QJ adds joggle to avoid precision issues with co-planar points
            # Extract edges from simplices (tetrahedra)
            simplices = tri.simplices
            
            # A tetrahedron has 6 edges: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3)
            edges_list = []
            for i, j in [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]:
                edges_list.append(np.stack([simplices[:, i], simplices[:, j]], axis=1))
                
            all_edges = np.vstack(edges_list)
            
            # Make undirected (add reversed edges) and remove duplicates
            all_edges = np.sort(all_edges, axis=1) # Ensure (a,b) where a < b
            unique_edges = np.unique(all_edges, axis=0) # Shape: (E, 2)
            
            # Make explicitly bidirectional for PyTorch Geometric
            forward = unique_edges
            backward = unique_edges[:, [1, 0]]
            bidirectional = np.vstack([forward, backward]) # Shape: (2E, 2)
            
            return bidirectional.T # Shape: (2, 2E)
        except Exception as e:
            print(f"Warning: Delaunay triangulation failed: {e}")
            return None
