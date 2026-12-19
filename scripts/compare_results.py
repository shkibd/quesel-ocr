#!/usr/bin/env python3
"""Compare two quesel_ocr JSONL outputs per image: line texts and line boxes.

Box coordinates must be within --box-tol pixels (default 0.5); every line text
must match exactly, in the same order.  Prints a short summary and any
differences, exits 0 when all images match.
"""
from __future__ import annotations

import argparse
import json
import math
import sys


def load(path: str) -> list[dict]:
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def box_diff(a: list[list[float]], b: list[list[float]]) -> float:
    if len(a) != len(b):
        return float("inf")
    worst = 0.0
    for pa, pb in zip(a, b):
        if len(pa) != len(pb):
            return float("inf")
        for x, y in zip(pa, pb):
            worst = max(worst, abs(float(x) - float(y)))
    return worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("ours")
    ap.add_argument("--box-tol", type=float, default=0.5)
    args = ap.parse_args()

    ref = load(args.ref)
    ours = load(args.ours)
    if len(ref) != len(ours):
        print(f"record count differs: ref={len(ref)} ours={len(ours)}")
        return 1
    by_image = {r["image"]: r for r in ours}
    diffs = 0
    max_box = 0.0
    total_lines = 0
    for rr in ref:
        name = rr["image"]
        ro = by_image.get(name)
        if ro is None:
            print(f"{name}: missing in ours")
            diffs += 1
            continue
        rl = rr.get("lines") or []
        ol = ro.get("lines") or []
        total_lines += len(rl)
        if len(rl) != len(ol):
            print(f"{name}: line count ref={len(rl)} ours={len(ol)}")
            diffs += 1
        n = min(len(rl), len(ol))
        for i in range(n):
            a, b = rl[i], ol[i]
            if a.get("text") != b.get("text"):
                print(f"{name}[{i}]: text differs:\n  ref={a.get('text')!r}\n  our={b.get('text')!r}")
                diffs += 1
            d = box_diff(a.get("points") or [], b.get("points") or [])
            max_box = max(max_box, d)
            if d > args.box_tol:
                print(f"{name}[{i}]: box diff {d:.3f} > {args.box_tol}: ref={a.get('points')} our={b.get('points')}")
                diffs += 1
        # Also compare word texts/boxes (if both carry them).
        for i in range(n):
            rw = rl[i].get("words") or []
            ow = ol[i].get("words") or []
            if len(rw) != len(ow):
                print(f"{name}[{i}]: word count ref={len(rw)} ours={len(ow)}")
                diffs += 1
            for j in range(min(len(rw), len(ow))):
                if rw[j].get("text") != ow[j].get("text"):
                    print(f"{name}[{i}].word[{j}]: text ref={rw[j].get('text')!r} ours={ow[j].get('text')!r}")
                    diffs += 1
                wd = box_diff(rw[j].get("points") or [], ow[j].get("points") or [])
                max_box = max(max_box, wd)
                if wd > args.box_tol:
                    print(f"{name}[{i}].word[{j}]: box diff {wd:.3f}")
                    diffs += 1
    print(f"images={len(ref)} lines={total_lines} max_box_diff={max_box:.3f} differences={diffs}")
    return 0 if diffs == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
