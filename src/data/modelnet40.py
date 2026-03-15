import torch
from torch_geometric.datasets import ModelNet
import torch_geometric.transforms as T
from torch_geometric.loader import DataLoader
import os


def get_loaders(cfg, transform=None):
    """
    Returns train and test DataLoaders for ModelNet40.
    Downloads the dataset to cfg.dataset_path if not present.
    Ensures points are sampled to cfg.num_points.
    """
    data_dir = cfg.get("dataset_path", "data")
    num_points = cfg.get("num_points", 1024)
    batch_size = cfg.get("batch_size", 32)
    num_workers = cfg.get("num_workers", 4)

    # Pre-transform: Sample points uniformly from the mesh, then normalize to unit sphere
    pre_transform = T.Compose([T.SamplePoints(num_points), T.NormalizeScale()])

    # For now, no dynamic transforms like random rotation or translation
    # to keep the baseline strict. (Can add later if requested).
    # transform is passed in via the argument
    
    # Crucial Fix: ensure points are dynamically normalized to unit sphere
    # to prevent extreme variance blow-ups in BatchNorm1d running stats
    if transform is None:
        transform = T.NormalizeScale()
    else:
        transform = T.Compose([T.NormalizeScale(), transform])

    print(f"Loading ModelNet40 from {data_dir} (num_points={num_points})...")

    train_dataset = ModelNet(
        root=data_dir,
        name="40",
        train=True,
        transform=transform,
        pre_transform=pre_transform,
    )

    test_dataset = ModelNet(
        root=data_dir,
        name="40",
        train=False,
        transform=transform,
        pre_transform=pre_transform,
    )

    print(f"Loaded {len(train_dataset)} training samples.")
    print(f"Loaded {len(test_dataset)} testing samples.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,  # For batch norm stability
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    return train_loader, test_loader
