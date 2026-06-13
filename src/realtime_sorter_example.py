from pathlib import Path
import argparse
import time
import cv2
from ultralytics import YOLO


CLASS_GOOD = "good_orange"
CLASS_SPOILED = "spoiled_orange"


def parse_args():
    parser = argparse.ArgumentParser(description="Prototype real-time detection loop for the orange sorter.")
    parser.add_argument("--weights", required=True, help="Path to trained best.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--delay", type=float, default=0.8, help="Estimated seconds from camera decision line to servo.")
    return parser.parse_args()


def trigger_servo_reject():
    # Replace this placeholder with Raspberry Pi GPIO PWM code.
    print("SERVO: reject spoiled orange")


def main():
    args = parse_args()
    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    pending_reject_times = []
    names = model.names

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(frame, conf=args.conf, verbose=False)
        now = time.time()

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = names[class_id]
                confidence = float(box.conf[0])
                if label == CLASS_SPOILED:
                    pending_reject_times.append(now + args.delay)
                    print(f"Detected spoiled orange ({confidence:.2f}); reject scheduled.")
                elif label == CLASS_GOOD:
                    print(f"Detected good orange ({confidence:.2f}); pass.")

        due = [t for t in pending_reject_times if t <= now]
        pending_reject_times = [t for t in pending_reject_times if t > now]
        for _ in due:
            trigger_servo_reject()

        annotated = results[0].plot() if results else frame
        cv2.imshow("Orange sorter AI", annotated)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

