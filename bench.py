"""Measure the tracker against ablations that isolate each mechanism.

    python bench.py            # all scenes, all ablations
    python bench.py --json

Each ablation removes exactly one thing, so the column that changes is the
mechanism being measured. The point is not to show the full tracker winning --
it is to find out which parts actually earn their place, and to say so when
one does not.
"""

import argparse
import json
import time

import metrics
import synth
from tracker import ByteTracker

SCENES = {"walkers": synth.walkers, "crossing": synth.crossing,
          "occlusion": synth.occlusion, "crowd": synth.crowd}

ABLATIONS = {
    "full":              {},
    "no second stage":   {"low_threshold": 0.5},   # low boxes never considered
    "no memory":         {"max_age": 0},           # a lost track dies at once
    "short memory":      {"max_age": 3},
    "with gating":       {"use_gating": True},
    "greedy-ish (strict iou)": {"min_iou": 0.5},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    scenes = {name: fn() for name, fn in SCENES.items()}
    report = {}

    for ablation, kwargs in ABLATIONS.items():
        report[ablation] = {}
        for name, scene in scenes.items():
            started = time.perf_counter()
            r = metrics.evaluate(scene, lambda: ByteTracker(**kwargs))
            r["seconds"] = round(time.perf_counter() - started, 3)
            r["fps"] = round(len(scene) / r["seconds"], 1) if r["seconds"] else 0
            report[ablation][name] = r

    if args.json:
        print(json.dumps(report, indent=2))
        return

    for metric, label in (("id_purity", "identity purity (1.0 = every object kept one ID)"),
                          ("id_switches", "ID switches (lower is better)"),
                          ("mota", "MOTA"),
                          ("unique_track_ids", "track IDs issued")):
        print(f"\n=== {label} ===")
        print(f"{'ablation':<26}" + "".join(f"{s:>12}" for s in scenes))
        for ablation in ABLATIONS:
            cells = "".join(f"{report[ablation][s][metric]:>12}" for s in scenes)
            print(f"{ablation:<26}{cells}")

    print("\n=== ground truth per scene ===")
    print(f"{'scene':<12}{'frames':>8}{'objects':>9}{'gt boxes':>10}{'fps':>10}")
    for name, scene in scenes.items():
        r = report["full"][name]
        print(f"{name:<12}{r['frames']:>8}{r['unique_gt_objects']:>9}"
              f"{r['ground_truth_boxes']:>10}{r['fps']:>10}")

    print("\nfps is association throughput on synthetic detections -- it excludes\n"
          "detection entirely, which on a real video is essentially all of the cost.")


if __name__ == "__main__":
    main()
