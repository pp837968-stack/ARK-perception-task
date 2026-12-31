from pathlib import Path
import csv
import av
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
START, END = 153, 222
CUTS = {0, 40, *range(97, 104), START, END + 1}
COLORS = [(245, 221, 35), (30, 159, 255)]
WHITE, DARK, PINK = (248, 249, 245), (35, 24, 15), (130, 35, 245)


def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255


def gradients(image):
    gx = np.zeros_like(image)
    gy = np.zeros_like(image)
    gx[:, 1:-1] = (image[:, 2:] - image[:, :-2]) / 2
    gy[1:-1] = (image[2:] - image[:-2]) / 2
    return gx, gy


def sample(image, x, y):
    h, w = image.shape
    x = np.clip(x, 0, w - 2)
    y = np.clip(y, 0, h - 2)
    i, j = x.astype(int), y.astype(int)
    a, b = x - i, y - j
    top = (1-a) * image[j, i] + a * image[j, i+1]
    bottom = (1-a) * image[j+1, i] + a * image[j+1, i+1]
    return (1-b) * top + b * bottom


def lucas_kanade(old, new, points, guess=(0, 0), radius=5):
    h, w = old.shape
    r = radius
    dy, dx = np.mgrid[-r:r+1, -r:r+1]
    x = points[:, 0, None] + dx.ravel()
    y = points[:, 1, None] + dy.ravel()
    gx, gy = gradients(old)
    ix = sample(gx, x, y)
    iy = sample(gy, x, y)
    patch = sample(old, x, y)
    A = np.stack([ix, iy], axis=2)
    AT = A.transpose(0, 2, 1)
    M = AT @ A
    good = np.linalg.eigvalsh(M)[:, 0] > 0.001
    good &= ((x >= 1) & (y >= 1) & (x < w-2) & (y < h-2)).all(axis=1)
    M[~good] = np.eye(2)
    flow = np.zeros_like(points, dtype=float) + guess
    for _ in range(10):
        it = sample(new, x + flow[:, 0, None], y + flow[:, 1, None]) - patch
        rhs = AT @ (-it[:, :, None])
        step = np.linalg.solve(M, rhs)[:, :, 0]
        step[~good] = 0
        flow += step
        if np.max(np.abs(step), initial=0) < 0.02:
            break
    q = points + flow
    good &= (q[:, 0] >= r+1) & (q[:, 0] < w-r-2)
    good &= (q[:, 1] >= r+1) & (q[:, 1] < h-r-2)
    residual = sample(new, x + flow[:, 0, None], y + flow[:, 1, None]) - patch
    good &= np.mean(np.abs(residual), axis=1) < 0.09
    return q, good


def features(image, box, count, spacing):
    x1, y1, x2, y2 = box
    roi = image[y1:y2, x1:x2]
    pts = cv2.goodFeaturesToTrack(roi, count, 0.01, spacing, blockSize=3)
    if pts is None:
        return np.empty((0, 2))
    return pts.reshape(-1, 2) + [x1, y1]


def body_hints(frame):
    b, g, r = frame.astype(np.float32).transpose(2, 0, 1)
    light = (r + g + b) / 3
    detail = np.abs(light - cv2.blur(light, (7, 7)))
    score = cv2.blur(r - g + 0.8 * detail, (9, 9))
    centers = []
    for left, right in [(90, 409), (439, 752)]:
        roi = score[265:299, left:right]
        y, x = np.where(roi >= np.sort(roi.ravel())[-144])
        centers.append([left + np.median(x), 265 + np.median(y)])
    return np.array(centers)


def track_body(old, new, previous, hint):
    x, y = np.rint(previous).astype(int)
    p = features(old, (x-11, y-11, x+12, y+12), 16, 3)
    guess = hint - previous
    q, ok = lucas_kanade(old, new, p, guess, radius=4)
    ok &= np.linalg.norm(q - p - guess, axis=1) < 9
    p, q = p[ok], q[ok]
    if len(q) == 0:
        return hint.copy(), p, q
    position = previous + np.median(q-p, axis=0)
    return position, p, q


def predict(times, tracks):
    t = np.asarray(times[-12:])
    p = np.asarray(tracks[-12:])
    dt = t - t.mean()
    v = (dt[:, None, None] * p).sum(axis=0) / (dt @ dt)
    gap = p[-1, 0] - p[-1, 1]
    speed = v[0] - v[1]
    if speed @ speed < 1e-8 or gap @ speed >= 0:
        raise ValueError("The tracks are not closing.")
    delay = -(gap @ speed) / (speed @ speed)
    future = p[-1] + delay * v
    return t[-1] + delay, future.mean(axis=0), np.linalg.norm(future[0]-future[1]), v


def xy(p):
    return tuple(np.rint(p).astype(int))


def label(image, text, pos, color=WHITE, size=0.50):
    x, y = pos
    (width, height), _ = cv2.getTextSize(text, 0, size, 1)
    cv2.rectangle(image, (x-4, y-height-4), (x+width+4, y+5), DARK, -1)
    cv2.putText(image, text, pos, 0, size, color, 1, cv2.LINE_AA)


def arrows(canvas, p, q, color):
    for a, b in zip(p, q):
        if np.linalg.norm(b-a) < 0.5:
            cv2.circle(canvas, xy(b), 1, color, -1, cv2.LINE_AA)
        else:
            for thick, ink in [(3, DARK), (1, color)]:
                cv2.arrowedLine(canvas, xy(a), xy(b), ink, thick, cv2.LINE_AA, tipLength=0.28)


def overlay(canvas, tracks, point=None):
    for k, color in enumerate(COLORS):
        path = np.rint(np.array(tracks)[:, k]).astype(np.int32)
        cv2.polylines(canvas, [path], False, DARK, 4, cv2.LINE_AA)
        cv2.polylines(canvas, [path], False, color, 2, cv2.LINE_AA)
        end = xy(path[-1])
        cv2.circle(canvas, end, 14, DARK, 4, cv2.LINE_AA)
        cv2.circle(canvas, end, 14, color, 2, cv2.LINE_AA)
        label(canvas, "AB"[k], (end[0]-6, end[1]-21), color, 0.60)
        if point is not None:
            line = np.linspace(end, point, 13)
            for j in range(0, 12, 2):
                cv2.line(canvas, xy(line[j]), xy(line[j+1]), color, 2, cv2.LINE_AA)
    if point is not None:
        x, y = xy(point)
        for ink, thickness in [(DARK, 5), (PINK, 3)]:
            cv2.drawMarker(canvas, (x,y), ink, cv2.MARKER_TILTED_CROSS, 17, thickness, cv2.LINE_AA)
        label(canvas, f"Predicted ({int(x)}, {int(y)})", (x-86, y-48))
        cv2.line(canvas, (x, y-40), (x, y-14), WHITE, 1, cv2.LINE_AA)


def feature_map(before, after, scene, bodies):
    dest = np.full((530, 848, 3), DARK, dtype=np.uint8)
    for j, frame in enumerate([before, after]):
        y = 38 + j*226
        dest[y:y+218] = frame[130:348]
        label(dest, f"Frame {216+j}     /     " + ["Selected features", "Lucas-Kanade matches"][j],
              (75, 26 if j == 0 else 513), size=0.55)
    selected = []
    for k, (p, q) in enumerate([*bodies, scene]):
        for a,b in zip(p,q):
            if not (145 < a[1] < 324 and 145 < b[1] < 324):
                continue
            if k == 2 and any(abs(a[0]-c[0]) < 50 for c in selected):
                continue
            if k < 2 and any(abs(a[0]-c[0]) < 8 for c in selected):
                continue
            selected.append(a)
            color = (COLORS + [(184, 245, 174)])[k]
            start = xy(a + [0, 38-130])
            end = xy(b + [0, 264-130])
            cv2.line(dest, start, end, color, 1, cv2.LINE_AA)
            for center in [start, end]:
                cv2.circle(dest, center, 4, DARK, -1, cv2.LINE_AA)
                cv2.circle(dest, center, 3, color, -1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "feature_mapping.png"), dest)


def plot(tracks, point, ids, name):
    fig, ax = plt.subplots(figsize=(9, 3.9), layout="constrained")
    ax.set_facecolor("#f4f7f9")
    ax.grid(color="#dce3e9", linewidth=0.7)
    ax.set_axisbelow(True)
    for k in ids:
        color = ["#007a98", "#c45b09"][k]
        p = np.array(tracks)[:, k]
        ax.plot(*p.T, ".-", color=color, lw=1.6, ms=5, label="Subject " + "AB"[k])
        ax.scatter(*p[0], marker="s", color=color, s=45)
        ax.scatter(*p[-1], edgecolor=color, facecolor="white", s=45, zorder=4)
        ax.plot(*np.array([p[-1],point]).T, "--", color=color, lw=1.5)
        for j, title in [(0,"153"), (-1,"222")]:
            ax.annotate(title, p[j], xytext=(0, 13 if j == 0 else -17), textcoords="offset points",
                        ha="center", color=color, weight="bold")
    ax.scatter(*point, s=125, marker="X", color="#d31a5a", zorder=5)
    ax.annotate("Predicted   " + str(tuple(map(int,xy(point)))), point,
                xytext=(0, 13), textcoords="offset points", ha="center",
                color="#b5144b", weight="bold")
    ax.set(xlabel="x  (pixels)", ylabel="y  (pixels, down)", ylim=(307,250), xlim=(65,785))
    ax.set_title("Wide shot    /    " + ("Both subjects" if len(ids)==2 else "Subject "+"AB"[ids[0]]),
                 loc="left", weight="bold", fontsize=14, pad=12)
    ax.set_title("Frames 153–222    •    Dashed line = forecast", loc="right", fontsize=10, pad=12)
    ax.legend(loc="upper left", frameon=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    tracks, times, rows = [], [], []
    with av.open(str(ROOT / "input.mp4")) as src, av.open(str(OUT / "flow.mp4"), "w") as dst:
        video = src.streams.video[0]
        stream = dst.add_stream("libx264", rate=video.average_rate)
        stream.codec_context.width = video.codec_context.width
        stream.codec_context.height = video.codec_context.height
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.time_base = video.time_base
        stream.codec_context.options = {"crf":"17", "preset":"fast"}
        for i, frame in enumerate(src.decode(video=0)):
            raw = frame.to_ndarray(format="bgr24")
            new = gray(raw)
            canvas = raw.copy()
            count = 0
            if i not in CUTS:
                p = features(old, (85, 45, 760, 366), 100, 14)
                q, keep = lucas_kanade(old, new, p)
                back, reverse = lucas_kanade(new, old, q)
                keep &= reverse & (np.linalg.norm(back-p, axis=1) < 1.5)
                scene = p[keep], q[keep]
                count = len(scene[0])
                arrows(canvas, *scene, (174, 254, 175))
            if START <= i <= END:
                hints = body_hints(raw)
                counts = [0, 0]
                pairs = []
                if i == START:
                    pos = hints
                else:
                    next_pos = []
                    for k in range(2):
                        center, a, b = track_body(old, new, pos[k], hints[k])
                        next_pos.append(center)
                        counts[k] = len(a)
                        pairs.append((a,b))
                    pos = np.array(next_pos)
                times.append(frame.time)
                tracks.append(pos)
                rows.append([i, frame.time, *pos.ravel(), *counts])
                point = None
                if i == 217:
                    feature_map(previous, raw, scene, pairs)
                if i == END:
                    when, point, miss, velocity = predict(times, tracks)
                    clean = raw.copy()
                    overlay(clean, tracks, point)
                    label(clean, "Wide shot   /   Frame 222", (507, 30))
                    cv2.imwrite(str(OUT / "collision.png"), clean)
                overlay(canvas, tracks, point)
                for k, pair in enumerate(pairs):
                    arrows(canvas, *pair, COLORS[k])
            label(canvas, f"Frame {i:03}    /    {frame.time:.3f} s", (540, 28))
            status = "Start of shot" if i in CUTS else f"{count} scene matches"
            label(canvas, status, (91, 374), size=0.44)
            if START <= i <= END:
                label(canvas, "A   left", (478, 374), COLORS[0])
                label(canvas, "B   right", (625, 374), COLORS[1])
            result = av.VideoFrame.from_ndarray(canvas, format="bgr24")
            result.pts, result.time_base = frame.pts, frame.time_base
            dst.mux(stream.encode(result))
            old, previous = new, raw
        dst.mux(stream.encode())
    with (OUT / "tracks.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame","time_s","ax","ay","bx","by","A_matches","B_matches"])
        writer.writerows(rows)
    for ids, name in [([0],"subject_A.png"), ([1],"subject_B.png"), ([0,1],"paths.png")]:
        plot(tracks, point, ids, name)
    _, _, _, v = predict(times[:-4], tracks[:-4])
    check = tracks[-5] + (times[-1]-times[-5])*v
    errors = np.linalg.norm(check-tracks[-1], axis=1)
    summary = (f"Wide-shot estimate (pixels): {point[0]:.2f}, {point[1]:.2f}\n"
               f"Closest approach: {when:.4f} s, projected separation: {miss:.2f} px\n"
               f"Velocities (px/s): A {velocity[0]}, B {velocity[1]}\n"
               f"Frame 218 forecast errors at 222 (px): A {errors[0]:.2f}, B {errors[1]:.2f}\n")
    (OUT / "prediction.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
