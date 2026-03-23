import os
import sys
import yaml
import json
import torch
from tqdm import tqdm

# Add the project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.modelnet40 import get_loaders
from src.graphs import build_graph_transform
from src.models.dgcnn import DGCNNBackbone
from src.utils.corruptions import apply_corruption

def evaluate_clean(model, loader, graph_transform, device):
    """Evaluate on clean (uncorrupted) data — same path as training validation."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            batch = graph_transform(batch)
            batch = batch.to(device)
            out = model(batch)
            pred = out.argmax(dim=-1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)
    return correct / total

def evaluate_corruption(model, loader, graph_transform, device, corruption_type, severity):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            # Apply corruption first (modifies point cloud positions and counts)
            corrupted_batch = apply_corruption(batch, corruption_type, severity)
            
            # Then rebuild the graph dynamically based on corrupted points!
            corrupted_batch = graph_transform(corrupted_batch)
            corrupted_batch = corrupted_batch.to(device)
            
            out = model(corrupted_batch)
            pred = out.argmax(dim=-1)
            correct += (pred == corrupted_batch.y).sum().item()
            total += corrupted_batch.y.size(0)
            
    return correct / total

def run_evaluation():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/prototype.yaml')
    parser.add_argument('--graph_type', type=str, help="Override graph construction variant")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    if args.graph_type:
        cfg['graph_type'] = args.graph_type

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load both loaders — train_loader is needed for radius epsilon calibration
    # to avoid data leakage (must not calibrate on test data)
    train_loader, test_loader = get_loaders(cfg)
    graph_transform = build_graph_transform(cfg, dataloader=train_loader)

    model = DGCNNBackbone(num_classes=40).to(device)
    
    out_dir = os.path.join(cfg.get('outputs_dir', 'outputs'), cfg['graph_type'])
    model_path = os.path.join(out_dir, 'best_model.pt')
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"Loaded trained model from {model_path}")
    else:
        print(f"WARNING: No trained model found at {model_path}. Evaluating untrained weights!")

    corruptions = ['gaussian', 'dropout', 'occlusion']
    severities = [1, 2, 3, 4, 5]
    
    results = {}
    
    for c in corruptions:
        results[c] = {}
        print(f"\nEvaluating Corruption: {c}")
        # Occlusion doesn't really scale 1-5 easily in this simple implementation,
        # but we'll run it for level 1 as a single test.
        sevs_to_run = [1] if c == 'occlusion' else severities
        
        for s in sevs_to_run:
            acc = evaluate_corruption(model, test_loader, graph_transform, device, c, s)
            results[c][str(s)] = acc
            print(f"  Severity {s}: {acc:.4f}")

    # Clean accuracy (uses direct eval path, same as training validation)
    print("\nEvaluating Clean Accuracy...")
    clean_acc = evaluate_clean(model, test_loader, graph_transform, device)
    print(f"Clean Acc: {clean_acc:.4f}")
    results['clean'] = {"0": clean_acc}
            
    out_file = os.path.join(out_dir, 'corruption_results.json')
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nResults saved to {out_file}")

if __name__ == '__main__':
    run_evaluation()
