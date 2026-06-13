from pathlib import Path
import argparse
import os

# Prevent OpenBLAS/Numpy from spawning too many threads on Windows during
# dataset scanning and augmentation. This avoids memory allocation crashes.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "dataset" / "data.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO for good/spoiled orange detection.")
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO weights, e.g. yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="Use 0 for GPU, cpu for CPU, or leave blank for auto.")
    parser.add_argument("--name", default="train", help="Run name inside runs/orange_sorter/")
    parser.add_argument("--workers", type=int, default=2, help="Data loader workers. Lower this if Windows runs out of memory.")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    train_kwargs = {
        "data": str(DATA_YAML),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(ROOT / "runs" / "orange_sorter"),
        "name": args.name,
        "patience": 20,
        "plots": True,
        "workers": args.workers,
        "cache": False,
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device
    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
