"""MOT metrics: the numbers that tell tracking apart from detection.

The one that matters
--------------------
**ID switches.** A tracker that puts boxes in exactly the right places but
renumbers them every few frames has done detection, not tracking -- and every
single frame of its output looks perfect. Precision, recall and even MOTA can
all be excellent while the identities are worthless.

So `evaluate` reports ID switches separately and prominently, and
`IDF1` -- which scores identity consistency over whole trajectories rather
than per frame -- is reported alongside MOTA rather than instead of it.

MOTA
----
    MOTA = 1 - (misses + false positives + id switches) / ground truth boxes

Note it can be **negative**: a tracker producing more errors than there are
objects scores below zero, which is correct and worth preserving rather than
clamping. Note also that it weights an ID switch the same as a single missed
box, which badly under-penalises identity errors. That is a known criticism of
MOTA and the reason IDF1 exists.

Matching
--------
Detections are matched to ground truth by IoU with a threshold (0.5 by
convention), using optimal assignment rather than greedy nearest-neighbour --
greedy matching inflates the score by letting one good match steal a box that
another track needed.
"""

from collections import defaultdict

import numpy as np

from kalman import iou
from tracker import linear_assignment

IOU_THRESHOLD = 0.5


def match_frame(truth, tracks, threshold=IOU_THRESHOLD):
    """Optimal IoU matching between ground truth and reported tracks.

    Returns (matches as {gt_id: track_id}, unmatched gt ids, unmatched track
    ids).
    """
    gt_ids = sorted(truth)
    if not gt_ids or not tracks:
        return {}, set(gt_ids), {t.id for t in tracks}

    gt_boxes = np.array([truth[g] for g in gt_ids], dtype=float)
    cost = np.ones((len(gt_ids), len(tracks)))
    for i, box in enumerate(gt_boxes):
        cost[i] = 1.0 - iou(box, np.array([t.box for t in tracks], dtype=float))

    pairs, unmatched_gt, unmatched_tr = linear_assignment(cost, 1 - threshold)
    matches = {gt_ids[i]: tracks[j].id for i, j in pairs}
    return (matches,
            {gt_ids[i] for i in unmatched_gt},
            {tracks[j].id for j in unmatched_tr})


def evaluate(scene, tracker_factory, threshold=IOU_THRESHOLD):
    """Run a tracker over a scene and score it against the ground truth.

    `tracker_factory` is a callable returning a fresh tracker, so the same
    scene can be scored against several configurations without any state
    leaking between runs.
    """
    tracker = tracker_factory()

    total_gt = misses = false_positives = id_switches = matched = 0
    total_iou = 0.0
    last_assignment = {}                    # gt id -> track id, previous frame
    gt_to_tracks = defaultdict(lambda: defaultdict(int))   # gt -> track -> frames
    track_to_gts = defaultdict(lambda: defaultdict(int))
    fragmentations = 0
    was_tracked = {}

    for index in range(len(scene)):
        detections = scene.detections(index)
        tracks = tracker.update(detections)

        # Ground-truth id -1 marks an injected false positive: it is a
        # detection with no real object behind it, so it must not count as
        # something the tracker failed to find.
        truth = {g: b for g, b in scene.truth(index).items() if g >= 0}
        total_gt += len(truth)

        matches, unmatched_gt, unmatched_tracks = match_frame(truth, tracks, threshold)
        misses += len(unmatched_gt)
        false_positives += len(unmatched_tracks)
        matched += len(matches)

        for gt_id, track_id in matches.items():
            gt_to_tracks[gt_id][track_id] += 1
            track_to_gts[track_id][gt_id] += 1

            box_by_track = {t.id: t.box for t in tracks}
            total_iou += float(iou(truth[gt_id], box_by_track[track_id])[0])

            previous = last_assignment.get(gt_id)
            if previous is not None and previous != track_id:
                id_switches += 1
            last_assignment[gt_id] = track_id

            if was_tracked.get(gt_id) is False:
                fragmentations += 1
            was_tracked[gt_id] = True

        for gt_id in unmatched_gt:
            was_tracked[gt_id] = False

    mota = 1.0 - (misses + false_positives + id_switches) / max(1, total_gt)
    motp = total_iou / matched if matched else 0.0

    return {
        "frames": len(scene),
        "ground_truth_boxes": total_gt,
        "matched": matched,
        "misses": misses,
        "false_positives": false_positives,
        "id_switches": id_switches,
        "fragmentations": fragmentations,
        "mota": round(mota, 4),
        "motp": round(motp, 4),
        "idf1": round(idf1(gt_to_tracks, track_to_gts, total_gt, matched,
                           false_positives), 4),
        "recall": round(matched / total_gt, 4) if total_gt else 0.0,
        "precision": round(matched / max(1, matched + false_positives), 4),
        "unique_track_ids": len(track_to_gts),
        "unique_gt_objects": len(gt_to_tracks),
        "id_purity": round(_purity(gt_to_tracks), 4),
    }


def idf1(gt_to_tracks, track_to_gts, total_gt, matched, false_positives):
    """Identity F1: how much of each trajectory kept one consistent ID.

    Computed by giving each ground-truth object its single best-matching
    track (the one it spent most frames assigned to) and counting those frames
    as identity-true positives. Everything else is an identity error.

    This is the approximation of the full IDF1, which solves a bipartite
    assignment over whole trajectories. The difference shows only when one
    track covers several objects, and the exact version is a scipy assignment
    away if that case matters.
    """
    if not gt_to_tracks:
        return 0.0
    idtp = sum(max(tracks.values()) for tracks in gt_to_tracks.values())
    idfn = total_gt - idtp
    idfp = matched + false_positives - idtp
    denominator = 2 * idtp + idfp + idfn
    return (2 * idtp / denominator) if denominator else 0.0


def _purity(gt_to_tracks):
    """Fraction of each object's tracked frames spent under its dominant ID.

    1.0 means every object kept one ID throughout. This is the most direct
    statement of the invariant, and it does not average away the way MOTA
    does -- one badly switched object visibly drags it down.
    """
    if not gt_to_tracks:
        return 0.0
    scores = []
    for tracks in gt_to_tracks.values():
        total = sum(tracks.values())
        scores.append(max(tracks.values()) / total if total else 0.0)
    return sum(scores) / len(scores)


def compare(scene, configurations, threshold=IOU_THRESHOLD):
    """Score several tracker configurations on the same scene."""
    return {name: evaluate(scene, factory, threshold)
            for name, factory in configurations.items()}
