from pathlib import Path
from datetime import datetime
import argparse
import cv2


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Capture orange images from a camera for YOLO dataset collection.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index, usually 0.")
    parser.add_argument("--out", default=str(ROOT / "raw_captures"), help="Output folder for captured images.")
    parser.add_argument("--prefix", default="orange", help="Filename prefix.")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    print("Camera open.")
    print("Press SPACE to save an image.")
    print("Press Q or ESC to quit.")

    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame read failed.")
            break

        preview = frame.copy()
        cv2.putText(preview, "SPACE: save | Q/ESC: quit", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("Orange dataset capture", preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == 32:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = out_dir / f"{args.prefix}_{stamp}.jpg"
            cv2.imwrite(str(path), frame)
            count += 1
            print(f"Saved {path}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {count} images.")


if __name__ == "__main__":
    main()

