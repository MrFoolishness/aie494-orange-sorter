from pathlib import Path
import argparse
import time

import cv2
from ultralytics import YOLO


CLASS_GOOD = "good_orange"
CLASS_SPOILED = "spoiled_orange"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLO orange detection and trigger the reject servo on Raspberry Pi GPIO18."
    )
    parser.add_argument("--weights", default=str(Path("models") / "best.pt"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--delay", type=float, default=0.8, help="Seconds from camera decision line to reject arm.")
    parser.add_argument("--gpio", type=int, default=18, help="BCM GPIO pin used for the servo signal.")
    parser.add_argument("--home-duty", type=float, default=7.5, help="PWM duty cycle for servo home position.")
    parser.add_argument("--reject-duty", type=float, default=12.0, help="PWM duty cycle for reject position.")
    parser.add_argument("--reject-hold", type=float, default=0.35, help="Seconds to hold reject position.")
    parser.add_argument("--cooldown", type=float, default=1.0, help="Minimum seconds between reject schedules.")
    parser.add_argument("--dry-run", action="store_true", help="Print servo actions without using GPIO.")
    return parser.parse_args()


class ServoRejector:
    def __init__(self, gpio_pin, home_duty, reject_duty, reject_hold, dry_run=False):
        self.gpio_pin = gpio_pin
        self.home_duty = home_duty
        self.reject_duty = reject_duty
        self.reject_hold = reject_hold
        self.dry_run = dry_run
        self.gpio = None
        self.pwm = None

        if dry_run:
            print(f"DRY RUN: servo signal would use GPIO{gpio_pin}.")
            return

        import RPi.GPIO as GPIO

        self.gpio = GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(gpio_pin, GPIO.OUT)
        self.pwm = GPIO.PWM(gpio_pin, 50)
        self.pwm.start(home_duty)
        time.sleep(0.3)

    def reject(self):
        if self.dry_run:
            print("SERVO: reject spoiled orange")
            return

        self.pwm.ChangeDutyCycle(self.reject_duty)
        time.sleep(self.reject_hold)
        self.pwm.ChangeDutyCycle(self.home_duty)
        time.sleep(0.2)

    def close(self):
        if self.dry_run:
            return
        self.pwm.ChangeDutyCycle(self.home_duty)
        time.sleep(0.2)
        self.pwm.stop()
        self.gpio.cleanup()


def main():
    args = parse_args()
    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}")

    servo = ServoRejector(
        gpio_pin=args.gpio,
        home_duty=args.home_duty,
        reject_duty=args.reject_duty,
        reject_hold=args.reject_hold,
        dry_run=args.dry_run,
    )

    names = model.names
    pending_reject_times = []
    last_schedule_time = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.time()
            results = model.predict(frame, conf=args.conf, verbose=False)

            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    label = names[class_id]
                    confidence = float(box.conf[0])

                    if label == CLASS_SPOILED and now - last_schedule_time >= args.cooldown:
                        pending_reject_times.append(now + args.delay)
                        last_schedule_time = now
                        print(f"spoiled_orange {confidence:.2f}: reject scheduled")
                    elif label == CLASS_GOOD:
                        print(f"good_orange {confidence:.2f}: pass")

            due = [t for t in pending_reject_times if t <= now]
            pending_reject_times = [t for t in pending_reject_times if t > now]
            for _ in due:
                servo.reject()

            annotated = results[0].plot() if results else frame
            cv2.imshow("Orange sorter AI", annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        servo.close()


if __name__ == "__main__":
    main()
