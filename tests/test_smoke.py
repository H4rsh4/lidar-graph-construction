import os
import sys

# Ensure simple imports work by adding project root to sys path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from torch_geometric.data import Data, Batch
from src.graphs.knn_graph import KNNGraphTransform
from src.graphs.radius_graph import RadiusGraphTransform
from src.graphs.delaunay_graph import DelaunayGraphTransform
from src.graphs.alpha_graph import AlphaComplexTransform
from src.models.dgcnn import DGCNNBackbone

def create_dummy_batch(batch_size=4, num_points=1024):
    """Creates a dummy point cloud batch containing random 3D points."""
    data_list = []
    for _ in range(batch_size):
        pos = torch.randn(num_points, 3)
        # y is arbitrary target class [0, 39]
        y = torch.randint(0, 40, (1,))
        data_list.append(Data(pos=pos, y=y))
    return Batch.from_data_list(data_list)

def run_forward_pass(transform, model, batch):
    """Common test runner for a given transform and model."""
    device = torch.device('cpu') # Enforce strict CPU local smoke test
    
    # Apply transform
    batch = transform(batch)
    batch = batch.to(device)
    model = model.to(device)
    
    # Verify graph exists
    assert hasattr(batch, 'edge_index'), "Transform did not add edge_index"
    assert batch.edge_index.shape[1] > 0, "Graph is empty"
    
    # Forward pass
    output = model(batch)
    
    # Verify output shape [batch_size, num_classes]
    num_graphs = batch.batch.max().item() + 1
    assert output.shape == (num_graphs, 40), f"Expected shape ({num_graphs}, 40), got {output.shape}"
    return output

def test_knn_smoke():
    batch = create_dummy_batch()
    transform = KNNGraphTransform(k=20)
    model = DGCNNBackbone(num_classes=40)
    
    out = run_forward_pass(transform, model, batch)
    assert not torch.isnan(out).any(), "Output contains NaNs"
    print("KNN Smoke Test Passed")

def test_radius_smoke():
    batch = create_dummy_batch()
    transform = RadiusGraphTransform(epsilon=0.5) # Using fixed epsilon for dummy test
    model = DGCNNBackbone(num_classes=40)
    
    out = run_forward_pass(transform, model, batch)
    assert not torch.isnan(out).any(), "Output contains NaNs"
    print("Radius Smoke Test Passed")

def test_delaunay_smoke():
    batch = create_dummy_batch()
    transform = DelaunayGraphTransform()
    model = DGCNNBackbone(num_classes=40)
    
    out = run_forward_pass(transform, model, batch)
    assert not torch.isnan(out).any(), "Output contains NaNs"
    print("Delaunay Smoke Test Passed")

def test_alpha_smoke():
    batch = create_dummy_batch()
    transform = AlphaComplexTransform(alpha_quantile=0.75)
    model = DGCNNBackbone(num_classes=40)

    out = run_forward_pass(transform, model, batch)
    assert not torch.isnan(out).any(), "Output contains NaNs"
    print("Alpha Smoke Test Passed")
    
if __name__ == '__main__':
    test_knn_smoke()
    test_radius_smoke()
    test_delaunay_smoke()
    test_alpha_smoke()
    print("ALL SMOKE TESTS PASSED!")
