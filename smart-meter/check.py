"""Run with the ARK dataset. Only --labels-only uses annotations as detector inputs."""

from pathlib import Path
import csv
import time
import argparse
import cv2
import numpy as np
from detector import Detector, NAMES, as_text, draw
from reader import Lock, Monitor
from segments import overlay, classify


def labels(path, frame):
    h, w = frame.shape[:2]
    out = []
    for row in path.read_text().splitlines():
        if not row.strip():
            continue
        c, x, y, bw, bh = map(float, row.split())
        box = ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)
        out.append((NAMES[int(c)], 1.0, box))
    return sorted(out, key=lambda d: d[2][0])


def exercise(first, second, dets):
    # First pair was shot at nearly the same angle. No second set of boxes is used.
    lock = Lock(first, dets)
    x = lock.sample(first)
    y = lock.sample(second) if lock.align(second) else "LOST"
    moved = cv2.warpAffine(first, np.float32([[1, 0, 48], [0, 1, 0]]), first.shape[1::-1])
    shifted = [(c, s, (x1 + 48, y1, x2 + 48, y2)) for c, s, (x1, y1, x2, y2) in dets]
    # The detector here is a test double so the recovery test is reproducible.
    replies = iter([dets, shifted])

    def stub(image):
        time.sleep(0.015)
        return next(replies)

    m = Monitor(stub, retry=0, audit=0)
    try:
        assert m.step(first) == ("RECOVERING", "")
        m.future.result(timeout=5)
        m.step(first)
        assert m.step(first) == ("VALUE", x)
        state = m.step(moved)
        assert state == ("RECOVERING", ""), state
        m.future.result(timeout=5)
        m.step(moved)
        assert m.step(moved) == ("VALUE", x)
        assert m.calls == 2
    finally:
        m.close()
    times = []
    for _ in range(500):
        start = time.perf_counter()
        ok = lock.align(first)
        value = lock.sample(first)
        times.append((time.perf_counter() - start) * 1000)
        assert ok and value == x
    return (
        f"Same grid, first pair: {x} -> {y}\n"
        "48 px simulated shift: stale value suppressed, second lock accepted (mock detector).\n"
        f"500 repeats, alignment and 24 probes only: median {np.median(times):.3f} ms, "
        f"p95 {np.percentile(times,95):.3f} ms. No camera or detector in timing."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=Path("dataset"))
    p.add_argument("--model", default="models/meter_best_int8.tflite")
    p.add_argument("--labels-only", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    net = None if args.labels_only else Detector(args.model)
    prefix = "geometry" if args.labels_only else "direct"
    files = sorted(
        p
        for p in (args.dataset / "images/val").glob("*")
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
    )
    if not files:
        raise FileNotFoundError("Expected images in dataset/images/val")
    args.out.mkdir(parents=True, exist_ok=True)
    rows, examples = [], {}
    for path in files:
        frame = cv2.imread(str(path))
        truth = labels(args.dataset / "labels/val" / f"{path.stem}.txt", frame)
        detected = truth if net is None else net(frame)
        raw = as_text(detected)
        text = as_text(truth)
        try:
            lock = Lock(frame, detected)
            fast = lock.sample(frame)
            canvas = overlay(frame, lock.points, lock.h)
            if path.stem in ("frame_0003", "frame_0004"):
                examples[path.stem] = (frame, detected)
        except ValueError as err:
            print(path.name, err)
            fast = "?"
            canvas = frame
        if path.stem in ("frame_0003", "frame_0051"):
            cv2.imwrite(str(args.out / f"{prefix}_{path.stem}.jpg"), draw(canvas, detected))
        rows.append((path.name, text, raw if net else "", fast, classify(fast), fast == text))
    with (args.out / f"{prefix}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "label", "lite", "lock_frame", "state", "lock_match"])
        writer.writerows(rows)
    result = f"{prefix}: {sum(r[-1] for r in rows)}/{len(rows)} initial grid checks matched."
    if net:
        result += f" Direct model strings: {sum(r[1]==r[2] for r in rows)}/{len(rows)}."
    else:
        result += " Label boxes used to initialize. This is a geometry check only."
    if len(examples) == 2:
        first, dets = examples["frame_0003"]
        result += "\n" + exercise(first, examples["frame_0004"][0], dets)
    print(result)
    (args.out / f"{prefix}.txt").write_text(result + "\n")


if __name__ == "__main__":
    main()
