"""
Calibrate the AdaptiveController thresholds from real images.

Runs backend/app/services/image_analyzer.analyze_image (the exact function the
adaptive pipeline uses) on two groups of images, each resized to the pipeline's
processing width first — the metrics are resolution-dependent, so measuring the
full-size (Lanczos-upsampled) outputs would give misleading numbers:

  inputs   — original content photos (utils/data/in-images/*.jpg)
  outputs  — anything the pipeline produced (final images + per-cycle
             intermediates under analysis/experiments/ and backend/results/)

It prints percentiles per metric and group, and a suggested threshold for
high_freq_ratio and edge_density: the 90th percentile of the *outputs*, i.e. the
controller only steps in for the ~10 % most extreme intermediate states.

Usage (from the repo root):
    python analysis/calibrate_thresholds.py [--width 1080] [--pct 90] [--json out.json]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
from app.services.image_analyzer import analyze_image  # noqa: E402
from app.services.adaptive_controller import DEFAULT_ADAPTIVE_CONFIG  # noqa: E402

METRICS = ["high_freq_ratio", "edge_density", "mean_saturation", "contrast"]
TUNABLE = ["high_freq_ratio", "edge_density"]

INPUT_GLOBS = ["utils/data/in-images/*.jpg"]
OUTPUT_GLOBS = ["analysis/experiments/**/*.jpg", "backend/results/**/*.jpg"]


def _collect(patterns):
    files = set()
    for p in patterns:
        files.update(glob.glob(os.path.join(ROOT, p), recursive=True))
    # The "original" reference copy is an input, not a pipeline output.
    return sorted(f for f in files if os.path.basename(f) != "original.jpg")


def _load_at_width(path, width):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width != width:
            h = round(im.height * width / im.width)
            im = im.resize((width, h), Image.BICUBIC)  # same as load_image (INTER_CUBIC)
        return np.asarray(im, dtype=np.float32) / 255.0


def _measure(files, width):
    rows = []
    for f in files:
        try:
            rows.append(analyze_image(_load_at_width(f, width)))
        except Exception as e:  # unreadable file — report and skip
            print(f"  skip {os.path.relpath(f, ROOT)}: {e}")
    return rows


def _summary(rows, pcts=(10, 50, 90, 99)):
    out = {}
    for m in METRICS:
        v = np.array([r[m] for r in rows])
        out[m] = {"min": float(v.min()), **{f"p{p}": float(np.percentile(v, p)) for p in pcts},
                  "max": float(v.max())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=1080, help="processing width (default 1080)")
    ap.add_argument("--pct", type=float, default=90, help="output percentile used as threshold")
    ap.add_argument("--json", help="optional path to save the full report")
    args = ap.parse_args()

    groups = {"inputs": _collect(INPUT_GLOBS), "outputs": _collect(OUTPUT_GLOBS)}
    report = {"width": args.width, "groups": {}}

    for name, files in groups.items():
        print(f"\n== {name}: {len(files)} images ==")
        rows = _measure(files, args.width)
        report["groups"][name] = {"n": len(rows), "stats": _summary(rows)}
        report["groups"][name]["_raw"] = rows
        print(f"{'metric':<17}{'min':>8}{'p10':>8}{'p50':>8}{'p90':>8}{'p99':>8}{'max':>8}")
        for m, s in report["groups"][name]["stats"].items():
            print(f"{m:<17}" + "".join(f"{s[k]:>8.4f}" for k in ("min", "p10", "p50", "p90", "p99", "max")))

    out_rows = report["groups"]["outputs"]["_raw"]
    suggested = {m: round(float(np.percentile([r[m] for r in out_rows], args.pct)), 4) for m in TUNABLE}
    report["suggested_thresholds"] = suggested
    print(f"\nSuggested thresholds (p{args.pct:g} of outputs):")
    print(f"  hf_noise_threshold     = {suggested['high_freq_ratio']}   (current {DEFAULT_ADAPTIVE_CONFIG['hf_noise_threshold']})")
    print(f"  edge_density_threshold = {suggested['edge_density']}   (current {DEFAULT_ADAPTIVE_CONFIG['edge_density_threshold']})")

    if args.json:
        for g in report["groups"].values():
            g.pop("_raw")
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport saved to {args.json}")


if __name__ == "__main__":
    main()
