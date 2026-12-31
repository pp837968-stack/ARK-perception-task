"""Decode the 15-class YOLO11n LiteRT export from my Colab run."""

import cv2
import numpy as np

NAMES = "0123456789.AVU-"


def prepare(frame, size=640):
    h, w = frame.shape[:2]
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    left, top = (size - nw) // 2, (size - nh) // 2
    square = np.full((size, size, 3), 114, np.uint8)
    square[top : top + nh, left : left + nw] = cv2.resize(frame, (nw, nh))
    rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    return x / 255.0, (left, top, nw / w, nh / h)


def iou(box, other):
    start = np.maximum(box[:2], other[:, :2])
    end = np.minimum(box[2:], other[:, 2:])
    overlap = np.maximum(0.0, end - start).prod(axis=1)
    area = np.prod(box[2:] - box[:2])
    areas = (other[:, 2:] - other[:, :2]).prod(axis=1)
    return overlap / np.maximum(area + areas - overlap, 1e-8)


def nms(boxes, scores, classes, threshold=0.7):
    # Only remove duplicates of the same class. A decimal can touch a digit.
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        duplicate = (classes[rest] == classes[i]) & (iou(boxes[i], boxes[rest]) > threshold)
        order = rest[~duplicate]
    return keep


def decode(raw, transform, shape, conf=0.40, threshold=0.70, size=640):
    if raw.ndim != 3 or raw.shape[:2] != (1, 4 + len(NAMES)):
        raise ValueError(f"Expected the raw (1,19,N) export, got {raw.shape}")
    rows = raw[0].T
    scores = rows[:, 4:].max(axis=1)
    ok = (scores >= conf) & np.isfinite(rows).all(axis=1) & (rows[:, 2:4] > 0).all(axis=1)
    scores, rows = scores[ok], rows[ok]
    ids = rows[:, 4:].argmax(axis=1)
    # In this LiteRT export xywh is relative to the padded square.
    xywh = rows[:, :4] * size
    centres, half = xywh[:, :2], xywh[:, 2:] / 2
    boxes = np.column_stack([centres - half, centres + half])
    keep = nms(boxes, scores, ids, threshold)
    left, top, rx, ry = transform
    h, w = shape[:2]
    boxes[:, 0::2] = ((boxes[:, 0::2] - left) / rx).clip(0, w)
    boxes[:, 1::2] = ((boxes[:, 1::2] - top) / ry).clip(0, h)
    out = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        if x2 > x1 and y2 > y1:
            out.append((NAMES[ids[i]], float(scores[i]), tuple(map(float, boxes[i]))))
    return sorted(out, key=lambda det: det[2][0])


class Detector:
    def __init__(self, path, conf=0.40, threads=2):
        from ai_edge_litert.interpreter import Interpreter

        self.net = Interpreter(model_path=str(path), num_threads=threads)
        self.net.allocate_tensors()
        (self.inp,) = self.net.get_input_details()
        (self.out,) = self.net.get_output_details()
        if (
            tuple(self.inp["shape"]) != (1, 3, 640, 640)
            or self.inp["dtype"] != np.float32
            or self.out["dtype"] != np.float32
        ):
            raise ValueError(
                "This reader expects the NCHW float interface from the ARK notebook."
            )
        self.conf = conf

    def __call__(self, frame):
        x, transform = prepare(frame)
        self.net.set_tensor(self.inp["index"], x)
        self.net.invoke()
        return decode(self.net.get_tensor(self.out["index"]), transform, frame.shape, self.conf)


def as_text(detections):
    return "".join(d[0] for d in detections)


def draw(frame, detections):
    canvas = frame.copy()
    for char, score, box in detections:
        x1, y1, x2, y2 = map(round, box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (50, 210, 255), 2)
        cv2.putText(
            canvas,
            f"{char} {score:.2f}",
            (x1, max(18, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 150, 255),
            2,
        )
    return canvas
