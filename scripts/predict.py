from pathlib import Path
import argparse

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Run prediction with a trained orange YOLO model.")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--source", default=str(ROOT / "dataset" / "images" / "test"), help="Image, folder, video, or camera index.")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        project=str(ROOT / "runs" / "orange_sorter"),
        name="predict",
        save=True,
        save_txt=True,
        save_conf=True,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()

