from pathlib import Path
import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export a trained YOLO model for deployment.")
    parser.add_argument("--weights", required=True, help="Path to best.pt")
    parser.add_argument("--format", default="onnx", choices=["onnx", "openvino", "engine", "coreml", "saved_model", "tflite"])
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def main():
    args = parse_args()
    weights = Path(args.weights)
    model = YOLO(str(weights))
    model.export(format=args.format, imgsz=args.imgsz)


if __name__ == "__main__":
    main()

