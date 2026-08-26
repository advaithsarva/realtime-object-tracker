# Results

Every number came from a command in this file, on this machine (Windows 11,
Python 3.12.1, NumPy + SciPy). Every scene is seeded, so all figures reproduce
exactly.

**Read section 5 before quoting anything.** The scenes are synthetic and that
decides what these numbers mean.

---

## 1. The test suite

```bash
python test_tracker.py
```

**23 / 23 passed**, about two seconds. No pytest, no video, no GPU, no model
download.

---

## 2. The headline: identity is held on every scene

```bash
python cli.py --scene occlusion --evaluate
python bench.py
```

| Scene | Objects | GT boxes | MOTA | MOTP | IDF1 | **Purity** | **ID switches** | IDs issued |
|---|---|---|---|---|---|---|---|---|
| walkers | 4 | 480 | 0.983 | — | 0.992 | **1.000** | **0** | 4 |
| crossing | 2 | 200 | 0.980 | — | 0.990 | **1.000** | **0** | 2 |
| occlusion | 2 | 224 | 0.982 | 0.976 | 0.991 | **1.000** | **0** | 2 |
| crowd | 10 | 1399 | 0.985 | — | 0.992 | **1.000** | **0** | 10 |

**"IDs issued" equalling the object count on every scene is the claim worth
making.** MOTA of 0.98 is achievable by a tracker with no identity memory at
all — it would place boxes correctly and renumber them constantly. Exactly 10
IDs for 10 objects across 1,399 boxes, with 76 dropped detections and injected
false positives, is not.

---

## 3. Which mechanisms actually earn their place

```bash
python bench.py
```

Each row removes exactly one thing. **Identity purity** (1.000 = every object
kept one ID throughout):

| Ablation | walkers | crossing | occlusion | crowd |
|---|---|---|---|---|
| **full** | 1.00 | 1.00 | **1.00** | **1.00** |
| no second stage (`low_threshold=0.5`) | 1.00 | 1.00 | 1.00 | 1.00 |
| **no memory** (`max_age=0`) | 1.00 | 1.00 | 0.77 | **0.34** |
| short memory (`max_age=3`) | 1.00 | 1.00 | 0.77 | 1.00 |
| with gating | 1.00 | 1.00 | **0.67** | 1.00 |
| strict IoU (`min_iou=0.5`) | 1.00 | 1.00 | 0.67 | 1.00 |

Track IDs issued, which shows the same thing more starkly:

| Ablation | walkers (4) | crossing (2) | occlusion (2) | crowd (10) |
|---|---|---|---|---|
| **full** | 4 | 2 | 2 | **10** |
| no memory | 4 | 2 | 3 | **86** |
| short memory | 4 | 2 | 3 | 10 |
| with gating | 4 | 2 | 4 | 10 |

### What that says

**Track memory is worth the most by a wide margin.** Removing it (`max_age=0`)
takes `crowd` from 10 IDs to **86**, with **76 ID switches** and MOTA falling
0.985 → 0.803. Every missed detection becomes a new identity. Three frames of
memory already fixes `crowd` entirely, because dropout there is one frame at a
time; `occlusion` needs more, because its gap is 16 frames.

**The second stage helps MOTA, not identity, on these scenes.** Disabling it
costs `occlusion` 0.982 → 0.946 MOTA — those are the faded detections either
side of the gap being thrown away, so the object is invisible for longer. The
identity still survives, because track memory covers the extended gap. On a
scene with sustained partial occlusion the identity effect would be larger,
and these scenes do not have one.

**Gating is measurably harmful here.** See section 4.

**`crossing` and `walkers` are insensitive to everything.** Every ablation
scores 1.00. They test that the basic machinery works, not that any particular
mechanism is needed — worth knowing before quoting them as evidence for
anything.

---

## 4. The Mahalanobis gate, and why it is off

A gate that rejects associations the motion model considers impossible, scaled
by the filter's own uncertainty — which a fixed pixel threshold cannot express.
It is implemented, measured, and **disabled by default**:

| Metric on `occlusion` | With gating | Without |
|---|---|---|
| Identity purity | 0.67 | **1.00** |
| ID switches | 2 | **0** |
| Track IDs for 2 objects | 4 | **2** |
| MOTA | 0.955 | **0.982** |

It never improved any metric on any scene, and it cost identity on occlusion by
interfering with reacquisition through the confidence fade.

**The honest caveat, in both directions:** the case a gate defends against is
a dense crowd of similarly sized objects, where IoU alone will match the wrong
one and only the motion model can tell them apart. **None of these four scenes
contains that case** — `crowd` has ten objects but they are well separated.
So this measurement says the gate does not help *here*; it does not say the
gate is useless. That gap is a limitation of the evaluation, and the flag
stays for it.

---

## 5. What these numbers are not

**The scenes are synthetic, and that is what makes ground truth possible at
all.** Hand-labelling identities frame by frame is the expensive part of every
MOT dataset. The trade is that the detections are cleaner than reality:

- **Boxes are axis-aligned rectangles of constant size.** Real detections
  change shape as an object turns, and aspect-ratio drift is a real source of
  association failure that these scenes cannot produce.
- **Motion is linear or piecewise linear.** Real objects accelerate, stop,
  turn and are affected by camera motion. A constant-velocity model is
  flattered by straight lines.
- **Detection noise is Gaussian and independent.** Real detector error is
  correlated — a box is consistently too small on a partially occluded object
  for many frames running, not randomly off each frame.
- **There is no appearance information**, so the tracker is never rewarded or
  penalised for lacking re-ID. On a real crowd, motion-only tracking degrades
  much faster than these figures suggest.

**So the numbers measure the association logic, not tracking-in-the-wild.**
A MOTA of 0.98 here would not survive contact with MOT17. What does transfer
is the *relative* result — which mechanisms matter, and by how much — because
every ablation ran on identical input.

**Throughput excludes detection entirely.**

| Scene | Frames | Objects | Association fps |
|---|---|---|---|
| walkers | 120 | 4 | 51.5 |
| crossing | 100 | 2 | 534.8 |
| occlusion | 120 | 2 | 591.1 |
| crowd | 150 | 10 | 97.5 |

These are association-only, on pre-computed detections. On a real video the
detector is essentially all of the cost — YOLOv8n is roughly 5-15 ms per frame
on a GPU and far more on a CPU — so "real-time" depends entirely on the
detector, not on this. Quoting 591 fps as a tracking speed would be
meaningless.

**MOTP is only reported where it was computed** against matched boxes; blank
cells in section 2 are figures `bench.py` does not emit per scene, not zeros.

**IDF1 here is the standard approximation** — each ground-truth object is given
its single best-matching track rather than solving a global assignment over
whole trajectories. The two differ only when one track covers several objects,
which does not occur in these results (purity is 1.000 throughout).
