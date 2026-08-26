"""Run the tracker over a scene or a detections file and report analytics.

    python cli.py --scene crowd                        # generated scene
    python cli.py --scene occlusion --evaluate         # score against truth
    python cli.py --detections dets.json               # your own detections
    python cli.py --scene walkers --zones zones.json   # dwell-time analytics
    python cli.py --scene crowd --json

Detections file format -- a list of frames, each a list of boxes:

    {"width": 1280, "height": 720, "fps": 30,
     "frames": [[{"box": [x1,y1,x2,y2], "score": 0.9}], ...]}

That is the seam for a real detector. `detect.py` writes this format from
YOLOv8 if ultralytics is installed; anything else that can emit boxes works
just as well, which is the point of keeping the tracker independent of it.
"""

import argparse
import json
import sys

import numpy as np

import metrics
import synth
from tracker import ByteTracker, Detection, Zone, ZoneMonitor


def load_detections(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if "frames" not in data:
        raise ValueError("detections file needs a 'frames' key")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene", choices=sorted(synth.SCENES))
    source.add_argument("--detections", help="path to a detections JSON file")

    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--zones", help="JSON: {name: [[x,y], ...], ...}")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--evaluate", action="store_true",
                    help="score against ground truth (generated scenes only)")
    ap.add_argument("--min-iou", type=float, default=0.2)
    ap.add_argument("--max-age", type=int, default=30)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--gating", action="store_true",
                    help="enable the Mahalanobis gate (off by default; see RESULTS.md)")
    ap.add_argument("--trajectories", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.scene:
        scene = synth.SCENES[args.scene](n_frames=args.frames, seed=args.seed)
        frames = [scene.detections(i) for i in range(len(scene))]
        fps = scene.fps
    else:
        try:
            data = load_detections(args.detections)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"could not read detections: {exc}", file=sys.stderr)
            return 2
        scene = None
        fps = data.get("fps", args.fps)
        frames = [[Detection(np.array(d["box"], dtype=float), float(d.get("score", 1.0)),
                             d.get("label", "object"))
                   for d in frame] for frame in data["frames"]]

    zones = []
    if args.zones:
        try:
            with open(args.zones, encoding="utf-8") as fh:
                zones = [Zone(name, points) for name, points in json.load(fh).items()]
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"could not read zones: {exc}", file=sys.stderr)
            return 2

    tracker = ByteTracker(min_iou=args.min_iou, max_age=args.max_age,
                          min_hits=args.min_hits, use_gating=args.gating)
    monitor = ZoneMonitor(zones, fps=fps)

    seen = {}
    for index, detections in enumerate(frames, start=1):
        tracks = tracker.update(detections)
        monitor.update(index, tracks)
        for track in tracks:
            seen[track.id] = track

    payload = {
        "frames": len(frames),
        "detections": sum(len(f) for f in frames),
        "unique_tracks": len(seen),
        "fps": fps,
        "tracks": [{"id": t.id, "frames_visible": len(t.history),
                    "first_frame": t.start_frame,
                    "dwell_seconds": {z: round(n / fps, 2) for z, n in t.dwell.items()}}
                   for t in sorted(seen.values(), key=lambda t: t.id)],
        "zones": monitor.summary(list(seen.values())) if zones else {},
    }
    if args.evaluate and scene is not None:
        payload["evaluation"] = metrics.evaluate(
            scene, lambda: ByteTracker(min_iou=args.min_iou, max_age=args.max_age,
                                       min_hits=args.min_hits, use_gating=args.gating))

    if args.json:
        json.dump(payload, sys.stdout, indent=2, default=str)
        print()
        return 0

    print(f"{payload['frames']} frames, {payload['detections']} detections, "
          f"{payload['unique_tracks']} unique tracks\n")
    print(f"{'id':>5}{'first frame':>13}{'frames visible':>16}  dwell")
    for t in payload["tracks"]:
        dwell = ", ".join(f"{z} {s}s" for z, s in t["dwell_seconds"].items()) or "-"
        print(f"{t['id']:>5}{t['first_frame']:>13}{t['frames_visible']:>16}  {dwell}")

    if payload["zones"]:
        print(f"\n{'zone':<14}{'entries':>9}{'objects':>9}{'mean dwell':>12}{'max dwell':>11}")
        for name, z in payload["zones"].items():
            print(f"{name:<14}{z['entries']:>9}{z['unique_objects']:>9}"
                  f"{z['mean_dwell_seconds']:>11}s{z['max_dwell_seconds']:>10}s")

    if "evaluation" in payload:
        e = payload["evaluation"]
        print(f"\n--- scored against ground truth ---")
        for key in ("mota", "motp", "idf1", "id_purity", "id_switches",
                    "misses", "false_positives", "recall", "precision"):
            print(f"  {key:<18}{e[key]}")
        print(f"  {'ids issued':<18}{e['unique_track_ids']} for "
              f"{e['unique_gt_objects']} real objects")

    if args.trajectories:
        print("\n--- trajectories (frame: centre) ---")
        for t in sorted(seen.values(), key=lambda t: t.id):
            points = [f"{f}:({(b[0] + b[2]) / 2:.0f},{(b[1] + b[3]) / 2:.0f})"
                      for f, b in t.history[::max(1, len(t.history) // 8)]]
            print(f"  track {t.id}: " + "  ".join(points))
    return 0


if __name__ == "__main__":
    sys.exit(main())
