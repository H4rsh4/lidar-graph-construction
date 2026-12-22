import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Add the project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.modelnet40 import get_loaders
from src.graphs import build_graph_transform
from src.models.dgcnn import DGCNNBackbone


def validate(model, loader, graph_transform, device):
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


def train():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/modelnet40.yaml")
    parser.add_argument("--graph_type", type=str, help="Override graph construction variant")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.graph_type:
        cfg["graph_type"] = args.graph_type

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Set seed manually for reproducibility
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Build Graph Transform (using a separate calibration loader if needed)
    calib_loader, _ = get_loaders(cfg) 
    graph_transform = build_graph_transform(cfg, dataloader=calib_loader)

    # Load real data with the graph transform integrated into the pipeline
    train_loader, test_loader = get_loaders(cfg)

    # Build Model
    model = DGCNNBackbone(num_classes=40).to(device)

    # Optimizer & Scheduler
    optimizer = optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    criterion = nn.CrossEntropyLoss()

    out_dir = os.path.join(cfg.get("outputs_dir", "outputs"), cfg["graph_type"])
    os.makedirs(out_dir, exist_ok=True)
    log_file = os.path.join(out_dir, "train_log.csv")
    checkpoint_file = os.path.join(out_dir, "latest_checkpoint.pt")

    start_epoch = 1
    best_acc = 0.0
    mode = "w"

    if args.resume and os.path.exists(checkpoint_file):
        print(f"Resuming from checkpoint {checkpoint_file}...")
        checkpoint = torch.load(checkpoint_file)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_acc = checkpoint.get("best_acc", 0.0)
        mode = "a"

    with open(log_file, mode) as f:
        if mode == "w":
            f.write("epoch,train_loss,train_acc,test_acc\n")

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['epochs']}")
        for batch in pbar:
            optimizer.zero_grad()

            # Apply graph construction dynamically on CPU before move to GPU
            batch = graph_transform(batch)
            batch = batch.to(device)

            out = model(batch)
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.num_graphs
            pred = out.argmax(dim=-1)
            correct += (pred == batch.y).sum().item()
            total += batch.y.size(0)

            pbar.set_postfix({"loss": loss.item()})

        scheduler.step()

        train_acc = correct / total
        train_loss = total_loss / total
        test_acc = validate(model, test_loader, graph_transform, device)

        print(
            f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}"
        )

        with open(log_file, "a") as f:
            f.write(f"{epoch},{train_loss:.4f},{train_acc:.4f},{test_acc:.4f}\n")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))
            print(f"  -> Saved new best model (Acc: {best_acc:.4f})")

        # Save latest checkpoint
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_acc": best_acc
        }, checkpoint_file)


if __name__ == "__main__":
    train()
