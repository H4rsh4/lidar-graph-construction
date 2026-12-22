"""Train every graph construction for every seed, one after another.

    python scripts/run_kitti_study.py --seeds 0 1 2
    python scripts/run_kitti_study.py --graphs delaunay --tag _joggle --set graph.joggle=true

Runs whose ``run.json`` already exists are skipped, so the script can be re-started.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/kitti.yaml")
    parser.add_argument("--graphs", nargs="+", default=["knn", "radius", "delaunay"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--tag", default="")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()

    out_root = Path(yaml.safe_load(open(ROOT / args.config))["outputs_dir"])
    for seed in args.seeds:
        for graph in args.graphs:
            run_dir = ROOT / out_root / f"{graph}{args.tag}" / f"seed{seed}"
            if (run_dir / "run.json").exists():
                print(f"skip {run_dir} (done)")
                continue
            cmd = [sys.executable, "src/train_kitti.py", "--config", args.config,
                   "--graph", graph, "--seed", str(seed), "--tag", args.tag]
            if args.epochs:
                cmd += ["--epochs", str(args.epochs)]
            if args.set:
                cmd += ["--set", *args.set]
            print(">>", " ".join(cmd), flush=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            with open(run_dir / "stdout.log", "w") as log:
                subprocess.run(cmd, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
            print(f"   done: {(run_dir / 'run.json').read_text()[-400:]}", flush=True)


if __name__ == "__main__":
    main()
