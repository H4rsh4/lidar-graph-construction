import torch
import torch_geometric.nn as gnn
from torch_geometric.data import Data

class KNNGraphTransform:
    def __init__(self, k=20):
        self.k = k
        
    def __call__(self, data: Data) -> Data:
        """
        Dynamically construct the k-NN graph for a batch using accelerated PyG.
        """
        assert hasattr(data, 'pos'), "Data object must have 'pos' attribute."
        
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else None
        
        # This will use the C++ accelerated torch-cluster backend!
        edge_index = gnn.knn_graph(data.pos, k=self.k, batch=batch, loop=False)
        
        data.edge_index = edge_index
        return data
