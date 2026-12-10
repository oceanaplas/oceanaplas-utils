"""Detect and track marine life / debris in underwater video or image sets.

    python creature_track.py dive.mp4 --model models/trash.onnx --csv tracks.csv
    python creature_track.py frames/ --model models/trash.onnx --annotated out.mp4

Runs a YOLO ONNX model via OpenCV DNN (no PyTorch needed at runtime),
links detections into tracks by IoU + centroid match, and summarises
per-track behaviour: class, frames seen, speed and net displacement.
Requires opencv-python and numpy (see requirements.txt).
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
INPUT_SIZE = 640


def load_classes(path):
    if path and Path(path).is_file():
        return Path(path).read_text().split()
    return None


def frame_source(path):
    """Yield (frame_index, bgr_image) from a video file or image directory."""
    p = Path(path)
    if p.is_dir():
        for i, f in enumerate(sorted(x for x in p.iterdir() if x.suffix.lower() in IMG_EXTS)):
            img = cv2.imread(str(f))
            if img is not None:
                yield i, img
        return
    cap = cv2.VideoCapture(str(p))
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield i, img
        i += 1
    cap.release()


def detect(net, img, names, conf_thres, nms_thres):
    """YOLOv8-style ONNX output: rows of cx, cy, w, h, class scores -> (box, conf, label)."""
    h0, w0 = img.shape[:2]
    blob = cv2.dnn.blobFromImage(img, 1 / 255, (INPUT_SIZE, INPUT_SIZE), swapRB=True)
    net.setInput(blob)
    out = net.forward()[0].T  # (8400, 4 + n_classes)
    boxes, scores, class_ids = [], [], []
    sx, sy = w0 / INPUT_SIZE, h0 / INPUT_SIZE
    for row in out:
        cls = int(np.argmax(row[4:]))
        conf = row[4 + cls]
        if conf < conf_thres:
            continue
        cx, cy, w, h = row[:4]
        boxes.append([int((cx - w / 2) * sx), int((cy - h / 2) * sy), int(w * sx), int(h * sy)])
        scores.append(float(conf))
        class_ids.append(cls)
    keep = cv2.dnn.NMSBoxes(boxes, scores, conf_thres, nms_thres)
    idx = keep.flatten() if len(keep) else []
    return [
        (boxes[i], scores[i], names[class_ids[i]] if names and class_ids[i] < len(names) else f"class{class_ids[i]}")
        for i in idx
    ]


def merge_dets(per_model, nms_thres):
    """Cross-model NMS so one animal isn't double-detected by two models."""
    dets = [d for dets in per_model for d in dets]
    if not dets:
        return []
    keep = cv2.dnn.NMSBoxes([d[0] for d in dets], [d[1] for d in dets], 0.0, nms_thres)
    idx = keep.flatten() if len(keep) else []
    return [dets[i] for i in idx]


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix, iy = max(ax, bx), max(ay, by)
    iw, ih = min(ax + aw, bx + bw) - ix, min(ay + ah, by + bh) - iy
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter)


class Track:
    _next_id = 1

    def __init__(self, det, frame_idx):
        self.id = Track._next_id
        Track._next_id += 1
        self.classes = Counter()
        self.points = []  # (frame_idx, cx, cy)
        self.update(det, frame_idx)

    def update(self, det, frame_idx):
        box, conf, label = det
        self.classes[label] += 1
        self.last_frame = frame_idx
        self.last_box = box
        self.points.append((frame_idx, box[0] + box[2] / 2, box[1] + box[3] / 2))

    def summary(self, fps=30):
        label = self.classes.most_common(1)[0][0]
        pts = self.points
        steps = [
            np.hypot(b[1] - a[1], b[2] - a[2])
            for a, b in zip(pts, pts[1:])
            if b[0] > a[0]
        ]
        speed = float(np.mean(steps)) if steps else 0.0
        disp = float(np.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])) if len(pts) > 1 else 0.0
        return {
            "track": self.id,
            "class": label,
            "frames": len(pts),
            "seconds": round(len(pts) / fps, 1),
            "mean_speed_px_per_s": round(speed * fps, 1),
            "net_displacement_px": round(disp, 1),
        }


def update_tracks(tracks, dets, frame_idx, max_missed=15, min_iou=0.1, max_dist=None):
    """Greedy match detections to live tracks by IoU (with a centroid-distance cap)."""
    live = [t for t in tracks if frame_idx - t.last_frame <= max_missed]
    pairs = sorted(
        ((iou(t.last_box, dets[j][0]), t, j) for t in live for j in range(len(dets))),
        key=lambda x: -x[0],
    )
    used_t, used_j = set(), set()
    for score, t, j in pairs:
        if score < min_iou or t in used_t or j in used_j:
            continue
        if max_dist:
            tc = (t.last_box[0] + t.last_box[2] / 2, t.last_box[1] + t.last_box[3] / 2)
            d = dets[j][0]
            if np.hypot(tc[0] - (d[0] + d[2] / 2), tc[1] - (d[1] + d[3] / 2)) > max_dist:
                continue
        t.update(dets[j], frame_idx)
        used_t.add(t)
        used_j.add(j)
    for j, d in enumerate(dets):
        if j not in used_j:
            tracks.append(Track(d, frame_idx))
    return tracks


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", help="video file or directory of frames")
    ap.add_argument("--model", required=True, help="YOLO ONNX weights, comma-separated for ensembles")
    ap.add_argument("--classes", default="models/classes.txt",
                    help="class name files, one per line, comma-separated to match --model")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--nms", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=30, help="for speed/time reporting")
    ap.add_argument("--csv", help="write per-frame detections CSV (default: stdout)")
    ap.add_argument("--annotated", help="write annotated video to this .mp4")
    args = ap.parse_args()

    model_paths = args.model.split(",")
    class_paths = args.classes.split(",")
    if len(class_paths) == 1 and len(model_paths) > 1:
        class_paths *= len(model_paths)
    nets = [(cv2.dnn.readNetFromONNX(m), load_classes(c)) for m, c in zip(model_paths, class_paths)]
    tracks, writer, out_video = [], None, None

    out_csv = open(args.csv, "w", newline="") if args.csv else sys.stdout
    w = csv.writer(out_csv)
    w.writerow(["frame", "track", "class", "conf", "x", "y", "w", "h"])

    for i, img in frame_source(args.source):
        dets = merge_dets([detect(n, img, names, args.conf, args.nms) for n, names in nets], args.nms)
        update_tracks(tracks, dets, i, max_dist=img.shape[1] / 4)
        for d in dets:
            box, conf, label = d
            t = next((t for t in tracks if t.last_frame == i and t.last_box == box), None)
            w.writerow([i, t.id if t else "", label, round(conf, 3), *box])
        if args.annotated:
            if out_video is None:
                out_video = cv2.VideoWriter(
                    args.annotated, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (img.shape[1], img.shape[0])
                )
            for d in dets:
                box, conf, label = d
                t = next((t for t in tracks if t.last_frame == i and t.last_box == box), None)
                x, y, bw, bh = box
                cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 200, 0), 2)
                cv2.putText(img, f"{label}#{t.id if t else '?'}", (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
            out_video.write(img)

    if out_video:
        out_video.release()
    if args.csv:
        out_csv.close()

    print(f"\n{len(tracks)} tracks", file=sys.stderr)
    print(f"{'track':>6} {'class':12} {'frames':>6} {'secs':>6} {'px/s':>8} {'disp_px':>8}", file=sys.stderr)
    for t in tracks:
        s = t.summary(args.fps)
        print(f"{s['track']:>6} {s['class']:12} {s['frames']:>6} {s['seconds']:>6} "
              f"{s['mean_speed_px_per_s']:>8} {s['net_displacement_px']:>8}", file=sys.stderr)


if __name__ == "__main__":
    main()
