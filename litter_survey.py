"""Beach litter survey summary: items per 100 m of shoreline and top categories.

    python litter_survey.py survey.csv --length 100   # columns: category, count[, material]
"""
import argparse
import csv
from collections import Counter


def read_survey(path):
    items, materials = Counter(), Counter()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n = int(r["count"])
            items[r["category"].strip().lower()] += n
            materials[(r.get("material") or "unknown").strip().lower()] += n
    return items, materials


def summarise(items, materials, length_m=100.0, top=10):
    total = sum(items.values())
    if not total:
        raise ValueError("no items recorded")
    per100 = 100 / length_m

    def share(counter):
        return [
            (name, n, round(n * per100, 1), round(100 * n / total, 1))
            for name, n in counter.most_common(top)
        ]

    return {
        "total_items": total,
        "items_per_100m": round(total * per100, 1),
        "categories": share(items),
        "materials": share(materials),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--length", type=float, default=100.0, help="surveyed shoreline in metres")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    s = summarise(*read_survey(args.csv), args.length, args.top)
    print(f"total items      {s['total_items']}")
    print(f"items per 100 m  {s['items_per_100m']}")
    for title in ("categories", "materials"):
        print(f"\n{title:16} {'count':>7} {'per100m':>8} {'share%':>7}")
        for name, n, p, pct in s[title]:
            print(f"{name:16} {n:7} {p:8} {pct:7}")
