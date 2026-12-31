"""Run on the computer connected to the camera. Press q to quit."""

import argparse
import csv
from pathlib import Path
import time
import cv2
from reader import Monitor
from detector import Detector
from segments import overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Camera number or video path")
    parser.add_argument("--model", default="models/meter_best_int8.tflite")
    parser.add_argument("--limit", type=int, default=240, help="Minimum green brightness")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument(
        "--audit",
        type=float,
        default=5,
        help="Seconds between checks. Zero disables periodic checks.",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--log", default="readings.csv")
    args = parser.parse_args()
    if not Path(args.model).is_file():
        parser.error("Supply --model with your exported .tflite path")
    detector = Detector(args.model, args.conf)
    camera = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if camera else args.source)
    if not cap.isOpened():
        raise RuntimeError("Could not open the camera or recording")
    if camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    monitor = Monitor(detector, args.limit, audit=args.audit)
    count = valid = 0
    start = time.monotonic()
    try:
        with open(args.log, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(
                ["frame", "elapsed_s", "state", "display", "loop_ms", "detector_calls"]
            )
            while not args.frames or count < args.frames:
                cycle = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    break
                state, reading = monitor.step(frame)
                count += 1
                valid += state == "VALUE"
                now = time.monotonic()
                dt = now - start
                out.writerow(
                    [
                        count,
                        round(dt, 4),
                        state,
                        reading,
                        round((now - cycle) * 1000, 3),
                        monitor.calls,
                    ]
                )
                if count % 30 == 0:
                    f.flush()
                    print(
                        f"{count/dt:.1f} frames/s, {valid/dt:.1f} valid/s, {state} {reading}",
                        monitor.reason,
                    )
                if not args.headless:
                    lock = monitor.lock
                    if lock:
                        frame = overlay(frame, lock.points, lock.h, lock.offset)
                    cv2.putText(
                        frame,
                        f"{state} {reading}   {count/dt:.1f} FPS",
                        (12, 34),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (30, 50, 240),
                        2,
                    )
                    cv2.imshow("ARK meter", frame)
                    if cv2.waitKey(1) & 255 == ord("q"):
                        break
                if not camera:
                    time.sleep(max(0, 1 / fps - (time.monotonic() - cycle)))
    finally:
        elapsed = time.monotonic() - start
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        monitor.close()
        print(
            f"{count} frames, {valid} valid, {monitor.calls} detector calls, {count/elapsed:.2f} FPS, {valid/elapsed:.2f} valid/s"
        )


if __name__ == "__main__":
    main()
