"""Three right-aligned slots on the green ARK meter, in abcdefg order."""

import re
import cv2
import numpy as np

PATTERNS = {
    "1111110": "0",
    "0110000": "1",
    "1101101": "2",
    "1111001": "3",
    "0110011": "4",
    "1011011": "5",
    "1011111": "6",
    "1110000": "7",
    "1111111": "8",
    "1111011": "9",
    "0000000": " ",
    "0000001": "-",
}
# Offsets measured in multiples of the digit height. Last point is the dot.
POINTS = np.array(
    [
        [0, -0.39],
        [0.222, -0.225],
        [0.222, 0.205],
        [0, 0.39],
        [-0.222, 0.205],
        [-0.222, -0.225],
        [0, 0],
        [0.37, 0.38],
    ]
)


def classify(text):
    if text == "8.8.8.":
        return "ALL_ON"
    if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return "VALUE"
    return "INVALID"


def initial_grid(detections, slots=3):
    digits = []
    dots = []
    for char, score, (l, t, r, b) in detections:
        x, y, h = (l + r) / 2, (t + b) / 2, b - t
        if char == ".":
            dots.append((x, y))
        elif char.isdigit():
            # A 1 only gives us the two right bars. Move left to the slot centre.
            if char == "1":
                h *= 1.16
                x -= 0.222 * h
            if char in "47":
                y += 0.045 * h
                h *= 1.09
            digits.append((x, y, h))
    if not 1 <= len(digits) <= slots:
        raise ValueError("Could not identify the three digit positions")
    h = np.median([d[2] for d in digits])
    if h < 24:
        raise ValueError("Move the meter closer")
    if len(digits) > 1:
        dx, dy = np.median(np.diff(digits, axis=0), axis=0)[:2]
        if not 0.5 * h < dx < 1.15 * h or abs(dy) > 0.32 * h:
            raise ValueError("Unreliable spacing")
    else:
        dx, dy = 0.82 * h, 0
    while len(digits) < slots:
        x, y, height = digits[0]
        digits.insert(0, (x - dx, y - dy, height))
    slots_xy = []
    for x, y, height in digits:
        offsets = POINTS * height
        offsets[:, 1] += offsets[:, 0] * dy / dx
        pts = offsets + [x, y]
        for dot in dots:
            if np.linalg.norm(dot - pts[-1]) < 0.16 * h:
                pts[-1] = dot
        slots_xy.append(pts)
    return np.array(slots_xy), h


def read(frame, points, height, limit=240, offset=(0, 0), details=False):
    # Saturated green LEDs look almost white at their centre.
    # The average is over a small area so a single hot pixel cannot turn a bar on.
    h, w = frame.shape[:2]
    radius = max(2, round(height * 0.038))
    ratios = []
    for x, y in np.rint(points.reshape(-1, 2) + offset).astype(int):
        if not (radius <= x < w - radius and radius <= y < h - radius):
            return ("?", None) if details else "?"
        green = frame[y - radius : y + radius + 1, x - radius : x + radius + 1, 1]
        ratios.append(np.count_nonzero(green >= limit) / green.size)
    ratios = np.array(ratios).reshape(-1, 8)
    text = ""
    for row in ratios:
        bits = "".join("1" if a >= 0.5 else "0" for a in row[:7])
        text += PATTERNS.get(bits, "?")
        if row[7] >= 0.5:
            text += "."
    text = text.strip()
    return (text, ratios) if details else text


def overlay(frame, points, height, offset=(0, 0)):
    img = frame.copy()
    r = max(2, round(height * 0.038))
    for x, y in np.rint(points.reshape(-1, 2) + offset).astype(int):
        cv2.rectangle(img, (x - r, y - r), (x + r, y + r), (255, 70, 40), 2)
    return img


def fit(frame, detections, limit=240):
    """Check the proposed geometry against the initial reading, then freeze it."""
    base, h = initial_grid(detections)
    target = "".join(d[0] for d in detections)
    if classify(target) == "INVALID":
        raise ValueError("No supported numeric display")
    best = None
    for scale in [1.0, 0.96, 1.04]:
        centres = base[:, 6:7, :]
        for dx in [0.0, -0.028, 0.028]:
            for dy in [0.0, -0.03, 0.03]:
                points = centres + (base - centres) * scale + np.array([dx, dy]) * h
                text, ratios = read(frame, points, h, limit, details=True)
                if text != target or ratios is None:
                    continue
                margin = np.abs(ratios - 0.5)
                quality = (
                    margin.mean()
                    + 0.25 * margin.min()
                    - abs(dx)
                    - abs(dy)
                    - abs(scale - 1) * 0.5
                )
                if best is None or quality > best[0]:
                    best = (quality, points)
    if best is None:
        raise ValueError("YOLO and the seven bars disagree or a slot is off screen")
    return best[1], h
