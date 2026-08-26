"""Generate detection sequences with known ground-truth identities.

Why synthetic scenes and not a video
------------------------------------
Tracking quality is measured against ground truth: which detection belongs to
which real object, in every frame. Labelling that by hand for a real video is
the expensive part of every MOT dataset, and without it "the tracker works"
is an impression rather than a number.

Generating the scene means the ground truth is exact and free, and -- more
usefully -- the *hard cases* can be produced on demand:

    crossing      two objects swap positions; the classic ID-switch trap
    occlusion     an object's detections vanish for N frames
    fading        confidence drops as an object is partially hidden, which is
                  precisely what the two-stage association exists for
    clutter       false-positive detections that belong to no object
    dropout       the detector randomly misses a real object

Every scene is seeded and reproduces exactly. A real video gives realism at
the cost of every one of those.
"""

import argparse
import json
import random

import numpy as np

from tracker import Detection


class Scene:
    """A sequence of frames with ground-truth object identities."""

    def __init__(self, width=1280, height=720, fps=30.0):
        self.width = width
        self.height = height
        self.fps = fps
        self.frames = []          # list of list of (gt_id, box, score)

    def __len__(self):
        return len(self.frames)

    def detections(self, frame_index):
        """What the detector reports: boxes and scores, no identities."""
        return [Detection(np.array(box, dtype=float), score)
                for _, box, score in self.frames[frame_index]]

    def truth(self, frame_index):
        """What is actually there: identity -> box."""
        return {gt_id: np.array(box, dtype=float)
                for gt_id, box, _ in self.frames[frame_index]}

    def to_json(self):
        return {"width": self.width, "height": self.height, "fps": self.fps,
                "frames": [[{"gt_id": g, "box": list(map(float, b)), "score": s}
                            for g, b, s in frame] for frame in self.frames]}

    @classmethod
    def from_json(cls, data):
        scene = cls(data["width"], data["height"], data["fps"])
        scene.frames = [[(d["gt_id"], d["box"], d["score"]) for d in frame]
                        for frame in data["frames"]]
        return scene


def _box(cx, cy, w, h):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def walkers(n_frames=120, n_objects=4, seed=42, noise=2.0, dropout=0.0,
            clutter=0.0, width=1280, height=720):
    """Objects moving on straight lines with measurement noise.

    The baseline scene: no occlusions, no crossings. A tracker that cannot
    hold IDs here is broken rather than merely imperfect.
    """
    rng = random.Random(seed)
    scene = Scene(width, height)

    objects = []
    for i in range(n_objects):
        objects.append({
            "id": i,
            "x": rng.uniform(100, width - 100),
            "y": rng.uniform(100, height - 100),
            "vx": rng.uniform(-6, 6),
            "vy": rng.uniform(-3, 3),
            "w": rng.uniform(50, 90),
            "h": rng.uniform(110, 190),
        })

    for _ in range(n_frames):
        frame = []
        for obj in objects:
            obj["x"] += obj["vx"]
            obj["y"] += obj["vy"]
            # Bounce off the edges so objects stay in view for the whole clip.
            if not 60 < obj["x"] < width - 60:
                obj["vx"] *= -1
            if not 60 < obj["y"] < height - 60:
                obj["vy"] *= -1

            if rng.random() < dropout:
                continue                      # the detector missed it

            cx = obj["x"] + rng.gauss(0, noise)
            cy = obj["y"] + rng.gauss(0, noise)
            frame.append((obj["id"], _box(cx, cy, obj["w"], obj["h"]),
                          round(rng.uniform(0.75, 0.98), 3)))

        for _ in range(int(clutter) + (rng.random() < clutter % 1)):
            # A false positive belongs to no object. Ground-truth id -1 marks
            # it so the metrics can tell a false positive from a missed match.
            frame.append((-1, _box(rng.uniform(0, width), rng.uniform(0, height),
                                   rng.uniform(40, 80), rng.uniform(80, 160)),
                          round(rng.uniform(0.3, 0.7), 3)))
        scene.frames.append(frame)
    return scene


def crossing(n_frames=100, seed=42, noise=2.0, width=1280, height=720):
    """Two objects that cross paths in the middle of the frame.

    THE ID-switch test. At the crossing point the two boxes overlap almost
    completely, so IoU alone cannot separate them -- the only thing that can
    is the motion model, which knows one was heading right and the other
    left. A tracker without prediction swaps the IDs here essentially every
    time.
    """
    rng = random.Random(seed)
    scene = Scene(width, height)
    mid_y = height / 2

    for f in range(n_frames):
        t = f / max(1, n_frames - 1)
        left_x = 200 + t * (width - 400)          # left to right
        right_x = (width - 200) - t * (width - 400)  # right to left
        frame = [
            (0, _box(left_x + rng.gauss(0, noise), mid_y + rng.gauss(0, noise), 70, 150),
             round(rng.uniform(0.8, 0.97), 3)),
            (1, _box(right_x + rng.gauss(0, noise), mid_y + rng.gauss(0, noise), 70, 150),
             round(rng.uniform(0.8, 0.97), 3)),
        ]
        scene.frames.append(frame)
    return scene


def occlusion(n_frames=120, gap=(45, 60), seed=42, noise=2.0,
              fade=True, width=1280, height=720):
    """One object disappears behind something, then comes back.

    With `fade`, its detection confidence drops before it vanishes and rises
    after it returns, which is what a partially occluded object actually looks
    like to a detector. That fading region is exactly what ByteTrack's second
    association stage is for: those low-confidence boxes are the difference
    between holding the ID and losing it.
    """
    rng = random.Random(seed)
    scene = Scene(width, height)
    start, end = gap

    for f in range(n_frames):
        frame = []
        x = 150 + f * 8
        y = height / 2

        # A second object that is never occluded, as a control: if the tracker
        # loses this one too, the problem is not the occlusion.
        frame.append((1, _box(width - 200, 200 + (f % 40) * 2, 60, 130),
                      round(rng.uniform(0.85, 0.98), 3)))

        distance_to_gap = min(abs(f - start), abs(f - end))
        if start <= f <= end:
            scene.frames.append(frame)
            continue                                  # fully hidden

        score = 0.9
        if fade and distance_to_gap < 8:
            # 0.9 down to about 0.2 as it enters and leaves the occluder.
            score = max(0.15, 0.9 * (distance_to_gap / 8))

        frame.append((0, _box(x + rng.gauss(0, noise), y + rng.gauss(0, noise), 70, 150),
                      round(score, 3)))
        scene.frames.append(frame)
    return scene


def crowd(n_frames=150, n_objects=10, seed=42, noise=2.5, dropout=0.08,
          clutter=0.6, width=1280, height=720):
    """Everything at once: many objects, missed detections and false positives."""
    return walkers(n_frames, n_objects, seed, noise, dropout, clutter, width, height)


SCENES = {"walkers": walkers, "crossing": crossing,
          "occlusion": occlusion, "crowd": crowd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", choices=sorted(SCENES))
    ap.add_argument("--out", help="write the scene to JSON")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    kwargs = {"n_frames": args.frames, "seed": args.seed}
    scene = SCENES[args.scene](**kwargs)

    detections = sum(len(f) for f in scene.frames)
    identities = {g for f in scene.frames for g, _, _ in f if g >= 0}
    false_positives = sum(1 for f in scene.frames for g, _, _ in f if g < 0)

    print(f"{args.scene}: {len(scene)} frames, {detections} detections, "
          f"{len(identities)} real objects, {false_positives} false positives")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(scene.to_json(), fh)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
