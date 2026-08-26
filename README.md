# Real-Time Multi-Object Tracker

ByteTrack-style multi-object tracking: a constant-velocity Kalman filter,
two-stage association, track lifecycle management, polygon zones with dwell
time, and MOT metrics that measure identity rather than just boxes.

NumPy and SciPy. The detector is optional and swappable.

**Across four scenes with known ground truth: identity purity 1.000, 0 ID
switches, and exactly the right number of track IDs on every one.** MOTA
0.980-0.985. Full numbers and ablations in [RESULTS.md](RESULTS.md).

```bash
python cli.py --scene occlusion --evaluate
python test_tracker.py      # 23/23
python bench.py             # which mechanisms actually earn their place
```

---

## The rule the whole thing turns on

> **One physical object keeps one track ID for as long as it is visible, and
> no two objects ever share an ID at the same time.**

That is what tracking *means*, and it is the only thing worth measuring. A
tracker that draws boxes in the right places but renumbers them every few
frames has done detection, not tracking — and **every single frame of its
output looks perfect**. Precision, recall, even MOTA can all be excellent
while the identities are worthless.

So `metrics.py` reports **ID switches** and **identity purity** separately and
prominently, and IDF1 alongside MOTA rather than instead of it.

---

## The two-stage idea

ByteTrack's contribution is embarrassingly simple: **do not throw away
low-confidence detections.**

Everyone filters detections at ~0.5 confidence and tracks what survives. But an
object becoming partially occluded does not vanish — its confidence *drops*.
Discarding it loses the track precisely when tracking is hard, and the object
returns with a new ID.

```
stage 1   high-confidence detections  ->  all active tracks
stage 2   LOW-confidence detections   ->  only the tracks stage 1 missed
```

A weak box is not trusted enough to **start** a track, but is trusted enough to
**continue** one — because a track already carries accumulated evidence that
something is there, and a single weak detection carries none. That asymmetry
is the whole method.

Counter-intuitively, stage 2 requires a *higher* IoU (0.5) than stage 1 (0.2):
a less trustworthy box must overlap better before it may continue a track.

---

## Why synthetic scenes

Tracking quality is measured against ground truth: which detection belongs to
which real object, in every frame. Hand-labelling that is the expensive part
of every MOT dataset, and without it "the tracker works" is an impression.

Generating the scene makes ground truth exact and free, and — more usefully —
lets the hard cases be produced on demand:

| Scene | What it tests |
|---|---|
| `walkers` | the baseline: straight lines, measurement noise |
| `crossing` | two objects swap sides; boxes overlap almost completely at the midpoint |
| `occlusion` | 16 frames with no detections at all, with confidence fading in and out either side |
| `crowd` | 10 objects, 8% missed detections, false positives throughout |

`crossing` is the sharpest. At the crossing point IoU cannot separate the two
objects at all — the only thing that can is the motion model, which knows one
is heading left and the other right. A tracker without prediction swaps them
essentially every time.

For a real video, `detect.py` writes the same JSON format from YOLOv8, and
`cli.py --detections` reads it. Neither the tracker nor its tests need
ultralytics installed.

---

## Tests

```bash
python test_tracker.py     # 23/23, about two seconds
```

| Group | Tests | Representative |
|---|---|---|
| **The invariant** | 6 | purity and ID switches on all four scenes, plus six seeds |
| Association | 4 | weak detections continue but never start tracks; assignment is optimal, not greedy |
| Kalman filter | 4 | constant-velocity prediction; uncertainty grows without measurements |
| Zones | 4 | membership uses the box **bottom**, not its centre; dwell is not double counted |
| Metrics | 5 | injected false positives are not counted as misses; MOTA may go negative |

### The three bugs the tests and ground truth caught

**The IoU threshold was inverted.** ByteTrack states its match thresholds as
IoU *distances* (0.8, 0.5). I read them as minimum IoU and computed
`max_cost = 1 - threshold`, which demanded **IoU ≥ 0.8 for every match**.
Almost nothing satisfies that for a moving object, so the tracker reported
nearly nothing — MOTA **0.010**, with 193 of 200 boxes missed on `crossing` —
while every individual component still looked correct in isolation. The
parameters are now named `min_iou` and documented as minimum overlap.

**Lost tracks were never offered for re-association.** `is_active` excluded
`LOST`, so an occluded object could never reclaim its identity and always came
back as a new ID — while `max_age` sat in the code looking like it did
something. Fixing it took `crowd` from **86 track IDs and 76 ID switches** to
**exactly 10 IDs and 0 switches**.

**Dwell time was double counted.** It was accrued frame-by-frame *and* again on
exit as `frame - entered`, so every completed zone visit counted twice.

---

## The gate that did not earn its place

A Mahalanobis gate rejects associations the motion model considers impossible
— it scales by the filter's own uncertainty, which a fixed pixel threshold
cannot. It is implemented, and it is **off by default**, because that is what
the measurement said:

| Scene | Identity purity with gating | without |
|---|---|---|
| walkers | 1.00 | 1.00 |
| crossing | 1.00 | 1.00 |
| **occlusion** | **0.67** | **1.00** |
| crowd | 1.00 | 1.00 |

It never improved a single metric and it cost identity outright on occlusion,
by interfering with reacquisition through the confidence fade.

It is kept behind `--gating` rather than deleted, because the case it defends
against — dense crowds of similarly sized objects, where IoU will happily
match the wrong one — **is not represented in these scenes**. That absence is
a limitation of the evaluation, not evidence the gate is useless. Both halves
of that are in RESULTS.md.

---

## What is not here

- **No detector.** The tracker takes boxes and scores. `detect.py` adapts
  YOLOv8 if you install ultralytics; anything that emits boxes works. Keeping
  them separate is why the tests can produce a controlled occlusion at all.
- **No appearance features / re-ID.** Association is motion and overlap only.
  This is the biggest real omission: an appearance embedding is what lets a
  track survive a long occlusion or a full exit and re-entry, and no amount of
  motion modelling substitutes for it.
- **No video rendering.** `cli.py --trajectories` prints motion trails as
  text; there is no annotated MP4 writer, because that needs OpenCV for
  something that is presentation rather than tracking.
- **No camera motion compensation.** A panning camera moves every box at once,
  which the constant-velocity model reads as every object accelerating
  together.
- **No class-aware association.** Labels are carried through but a car may be
  matched to a person's track if the boxes line up.
- **The scenes are synthetic** — see RESULTS.md section 5 for exactly what
  that does and does not transfer.
