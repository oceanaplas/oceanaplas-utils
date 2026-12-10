"""Detect candidate litter/debris blobs in beach or sea-surface photos.

    python debris_detect.py photo.jpg --min-area 400 --csv out.csv --annotated out/
    python debris_detect.py images/ --csv out.csv       # whole directory

Estimates a smooth background with a large median blur, thresholds the
difference, then reports connected components as candidate objects.
Classical CV only; no model. Tune --thresh and --min-area per survey.
Requires opencv-python and numpy (see requirements.txt).
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def load_images(path):
    p = Path(path)
    files = [p] if p.is_file() else sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXTS)
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"skip unreadable {f}", file=sys.stderr)
            continue
        yield f, img


def detect(img, min_area=400, thresh=30):
    """Blobs differing from the blurred background: (x, y, w, h, area, mean_bgr)."""
    k = max(51, (min(img.shape[:2]) // 8) | 1)
    diff = cv2.cvtColor(cv2.absdiff(img, cv2.medianBlur(img, k)), cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)
    margin = k // 2
    mask[:margin, :] = mask[-margin:, :] = mask[:, :margin] = mask[:, -margin:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    blobs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        mean = cv2.mean(img, mask=(labels == i).astype(np.uint8))
        blobs.append((x, y, w, h, int(area), tuple(round(c) for c in mean[:3])))
    return blobs


def annotate(img, blobs):
    out = img.copy()
    for x, y, w, h, *_ in blobs:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", help="image file or directory")
    ap.add_argument("--min-area", type=int, default=400, help="min blob area in px^2")
    ap.add_argument("--thresh", type=float, default=30, help="background-diff threshold (0-255)")
    ap.add_argument("--csv", help="write detections to this CSV (default: stdout)")
    ap.add_argument("--annotated", help="directory for boxed preview images")
    args = ap.parse_args()

    out_csv = open(args.csv, "w", newline="") if args.csv else sys.stdout
    w = csv.writer(out_csv)
    w.writerow(["file", "x", "y", "w", "h", "area", "b", "g", "r"])

    out_dir = Path(args.annotated) if args.annotated else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for f, img in load_images(args.images):
        blobs = detect(img, args.min_area, args.thresh)
        total += len(blobs)
        for x, y, bw, bh, area, (b, g, r) in blobs:
            w.writerow([f.name, x, y, bw, bh, area, b, g, r])
        if out_dir:
            cv2.imwrite(str(out_dir / f.name), annotate(img, blobs))
    if args.csv:
        out_csv.close()
    print(f"{total} candidate blobs", file=sys.stderr)


if __name__ == "__main__":
    main()
