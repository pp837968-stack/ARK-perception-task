"""The slow detector runs on one worker. Only the main loop changes the lock."""

from concurrent.futures import ThreadPoolExecutor
import time
import cv2
import numpy as np
from segments import fit, read, classify


def markers(frame, points, height):
    # Pick two textured patches away from the changing LEDs.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    x0, y0 = points.min(axis=(0, 1))
    x1, y1 = points.max(axis=(0, 1))
    side = min(48, max(18, round(height * 0.2)))
    lo, hi = max(0, round(x0)), min(W, round(x1))
    mid = (lo + hi) // 2
    choices = []
    for left, right in ((lo, mid), (mid, hi)):
        options = []
        for sign, edge in ((-1, y0), (1, y1)):
            for distance in (0.24, 0.43, 0.62, 0.81):
                y = round(edge + sign * distance * height) - side // 2
                if y < 0 or y + side > H:
                    continue
                for x in range(left, right - side + 1, max(6, side // 2)):
                    tile = gray[y : y + side, x : x + side]
                    # Reject flat surfaces and prefer detail in both directions.
                    contrast = min(np.diff(tile.astype(float), axis=a).std() for a in (0, 1))
                    options.append((contrast, x, y, tile))
        if not options:
            raise ValueError("Leave space around the meter for a tracking patch")
        score, x, y, tile = max(options, key=lambda a: a[0])
        if score < 2:
            raise ValueError("No reliable texture next to the display")
        choices.append((x, y, tile.copy()))
    return choices


class Lock:
    def __init__(self, frame, detections, limit=240):
        self.points, self.h = fit(frame, detections, limit)
        self.anchors = markers(frame, self.points, self.h)
        self.size = frame.shape
        self.limit = limit
        self.offset = (0, 0)

    def align(self, frame):
        if frame.shape != self.size:
            return False
        shifts = []
        radius = max(6, round(0.06 * self.h))
        for x, y, tile in self.anchors:
            a, b = max(0, x - radius), max(0, y - radius)
            roi = frame[b : y + len(tile) + radius, a : x + len(tile) + radius]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            response = cv2.matchTemplate(gray, tile, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(response)
            shift = (a + u - x, b + v - y)
            if not np.isfinite(score) or score < 0.72 or np.hypot(*shift) > radius * 0.8:
                return False
            shifts.append(shift)
        if np.linalg.norm(np.subtract(*shifts)) > max(2, self.h * 0.015):
            return False
        self.offset = np.rint(np.mean(shifts, axis=0)).astype(int)
        return True

    def sample(self, frame):
        return read(frame, self.points, self.h, self.limit, self.offset)


class Monitor:
    def __init__(self, detector, limit=240, retry=0.4, audit=5.0):
        self.detect, self.limit = detector, limit
        self.retry, self.audit = retry, audit
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = self.lock = None
        self.calls = self.bad = self.streak = 0
        self.last = None
        self.next_try = self.refresh = 0
        self.reason = "Starting"

    def build(self, frame):
        return Lock(frame, self.detect(frame), self.limit)

    def drop(self, reason):
        self.lock = None
        self.streak = self.bad = 0
        self.last = None
        self.reason = reason

    def step(self, frame):
        now = time.monotonic()
        if self.future is not None and self.future.done():
            try:
                candidate = self.future.result()
                if candidate.align(frame):
                    self.lock = candidate
                    self.streak = self.bad = 0
                    self.refresh = now + self.audit
                    self.reason = ""
                else:
                    self.drop("Camera moved while detecting")
            except ValueError as error:
                self.drop(str(error))
            finally:
                self.future = None
                self.next_try = now + self.retry
        if self.lock and not self.lock.align(frame):
            self.drop("Alignment lost")
            self.next_try = now
        if self.future is None and now >= self.next_try:
            if self.lock is None or (self.audit and now >= self.refresh):
                self.future = self.pool.submit(self.build, frame.copy())
                self.calls += 1
        if self.lock is None:
            return "RECOVERING", ""
        text = self.lock.sample(frame)
        kind = classify(text)
        if kind == "INVALID":
            self.streak = 0
            self.bad += 1
            if self.bad >= 3:
                self.drop("Unrecognised pattern")
            return "INVALID", ""
        self.bad = 0
        self.streak = self.streak + 1 if text == self.last else 1
        self.last = text
        if self.streak < 2:
            return "CHANGING", ""
        return kind, text

    def close(self):
        self.pool.shutdown(wait=True)
