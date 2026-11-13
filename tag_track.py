"""Clean and summarise an animal tag track (GPS or Argos fixes).

    python tag_track.py track.csv --max-speed 10     # columns: time, lat, lon
"""
import argparse
import csv
import math
from datetime import datetime

EARTH_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_KM * math.asin(math.sqrt(a))


def read_track(path):
    with open(path, newline="") as f:
        rows = [
            (datetime.fromisoformat(r["time"]), float(r["lat"]), float(r["lon"]))
            for r in csv.DictReader(f)
        ]
    return sorted(rows)


def speed_filter(fixes, max_speed=10.0):
    """Drop fixes that imply travel faster than max_speed km/h from the last kept fix."""
    kept = []
    for fix in fixes:
        if kept:
            t0, la0, lo0 = kept[-1]
            hours = (fix[0] - t0).total_seconds() / 3600
            if hours <= 0 or haversine_km(la0, lo0, fix[1], fix[2]) / hours > max_speed:
                continue
        kept.append(fix)
    return kept


def to_xy(fixes):
    """Project to local kilometres around the track centre (fine for ranges under a few hundred km)."""
    lat0 = sum(f[1] for f in fixes) / len(fixes)
    lon0 = sum(f[2] for f in fixes) / len(fixes)
    k = math.cos(math.radians(lat0))
    return [
        (math.radians(lo - lon0) * EARTH_KM * k, math.radians(la - lat0) * EARTH_KM)
        for _, la, lo in fixes
    ]


def mcp_area_km2(points):
    """Minimum convex polygon (100% MCP) home range, via a monotone chain hull."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and cross(h[-2], h[-1], p) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]

    hull = half(pts) + half(reversed(pts))
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(hull, hull[1:] + hull[:1]))) / 2


def summarise(fixes, max_speed=10.0):
    kept = speed_filter(fixes, max_speed)
    if len(kept) < 2:
        raise ValueError("need at least 2 valid fixes")
    legs = [haversine_km(a[1], a[2], b[1], b[2]) for a, b in zip(kept, kept[1:])]
    hours = (kept[-1][0] - kept[0][0]).total_seconds() / 3600
    return {
        "fixes": len(fixes),
        "kept": len(kept),
        "dropped": len(fixes) - len(kept),
        "days": round(hours / 24, 2),
        "distance_km": round(sum(legs), 2),
        "mean_speed_kmh": round(sum(legs) / hours, 2) if hours else 0.0,
        "max_displacement_km": round(
            max(haversine_km(kept[0][1], kept[0][2], f[1], f[2]) for f in kept), 2
        ),
        "mcp_area_km2": round(mcp_area_km2(to_xy(kept)), 2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--max-speed", type=float, default=10.0, help="km/h, e.g. ~10 for turtles")
    args = ap.parse_args()
    for k, v in summarise(read_track(args.csv), args.max_speed).items():
        print(f"{k:20} {v}")
