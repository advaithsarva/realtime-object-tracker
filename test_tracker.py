"""Plain asserts, no pytest, no video, no GPU. About two seconds.

    python test_tracker.py

Every scene is generated with known ground-truth identities, so "the tracker
works" is a number rather than an impression. The first group is the
invariant -- one object, one ID -- measured as identity purity and ID
switches, because a tracker that renumbers objects every few frames looks
perfect on any single frame.
"""

import sys

import numpy as np

import metrics
import synth
from kalman import KalmanBoxFilter, iou, to_xyah, to_xyxy
from tracker import ByteTracker, Detection, Zone, ZoneMonitor, linear_assignment

results = []


def check(name, fn):
    try:
        fn()
    except AssertionError as exc:
        results.append((name, False, str(exc)))
    except Exception as exc:
        results.append((name, False, f"{type(exc).__name__}: {exc}"))
    else:
        results.append((name, True, ""))


def score(scene, **kwargs):
    return metrics.evaluate(scene, lambda: ByteTracker(**kwargs))


# --------------------------------------------------------------------------
# THE INVARIANT: one object, one ID
# --------------------------------------------------------------------------

def test_ids_are_stable_on_a_simple_scene():
    """Four objects on straight lines. If identity is not held here, nothing
    else in this file matters."""
    r = score(synth.walkers())
    assert r["id_switches"] == 0, f"{r['id_switches']} ID switches on a clean scene"
    assert r["id_purity"] == 1.0, f"identity purity {r['id_purity']}"
    assert r["unique_track_ids"] == r["unique_gt_objects"] == 4, \
        f"{r['unique_track_ids']} track IDs for {r['unique_gt_objects']} objects"


def test_crossing_objects_keep_their_ids():
    """THE test. Two objects swap sides through the middle of the frame.

    At the crossing point the boxes overlap almost completely, so IoU alone
    cannot separate them -- the only thing that can is the motion model, which
    knows one is heading left and the other right. A tracker without
    prediction swaps them essentially every time."""
    r = score(synth.crossing())
    assert r["id_switches"] == 0, \
        f"{r['id_switches']} ID switches through the crossing -- the motion model is not being used"
    assert r["unique_track_ids"] == 2, \
        f"2 objects produced {r['unique_track_ids']} IDs through a crossing"
    assert r["id_purity"] == 1.0


def test_an_occluded_object_reclaims_its_id():
    """It vanishes for 16 frames, then comes back. Keeping the ID across that
    gap is the entire purpose of `max_age` and of the second association
    stage -- the object fades to 0.15 confidence on the way in and out."""
    r = score(synth.occlusion())
    assert r["unique_track_ids"] == 2, \
        f"2 objects produced {r['unique_track_ids']} IDs across an occlusion"
    assert r["id_switches"] == 0, f"{r['id_switches']} ID switches across the occlusion"
    assert r["id_purity"] == 1.0


def test_identity_survives_a_crowd():
    """Ten objects, 8% missed detections, false positives throughout."""
    r = score(synth.crowd())
    assert r["id_purity"] >= 0.95, f"identity purity fell to {r['id_purity']} in a crowd"
    assert r["unique_track_ids"] <= 12, \
        f"{r['unique_track_ids']} IDs for 10 objects -- identities are fragmenting"


def test_the_invariant_holds_across_seeds():
    """One seed passing is luck."""
    for seed in range(6):
        r = score(synth.walkers(seed=seed, dropout=0.05))
        assert r["id_purity"] >= 0.95, \
            f"seed {seed}: purity {r['id_purity']}, {r['id_switches']} switches"


def test_a_lost_track_is_offered_for_reassociation():
    """REGRESSION. `is_active` once excluded LOST, so a lost track was never a
    candidate for matching -- an occluded object could never recover its ID
    and always came back as a new one, while `max_age` sat in the code looking
    like it did something. Purity on the occlusion scene was 0.67."""
    tracker = ByteTracker(min_hits=1)
    box = np.array([100.0, 100.0, 170.0, 250.0])
    for _ in range(5):
        tracker.update([Detection(box.copy(), 0.9)])
    original = tracker.tracks[0].id

    for _ in range(5):                      # nothing detected: goes lost
        tracker.update([])
    assert any(t.state == "lost" for t in tracker.tracks), "the track was not marked lost"
    assert any(t.is_active for t in tracker.tracks), \
        "a lost track is not offered for association, so it can never be recovered"

    tracker.update([Detection(box.copy(), 0.9)])
    assert tracker.tracks[0].id == original, "the track did not reclaim its ID"


# --------------------------------------------------------------------------
# association
# --------------------------------------------------------------------------

def test_the_iou_threshold_is_a_minimum_overlap():
    """REGRESSION. `min_iou` is a minimum IoU, and the assignment works in
    distance space, so the cost ceiling is `1 - min_iou`.

    Reading ByteTrack's 0.8 as an IoU rather than an IoU *distance* demands
    IoU >= 0.8 for every match. Almost nothing satisfies that for a moving
    object, so the tracker reports nearly nothing -- while every individual
    component still looks correct. It scored MOTA 0.010 with 193 of 200 boxes
    missed."""
    r = score(synth.crossing())
    assert r["recall"] > 0.9, \
        f"recall {r['recall']} -- the match threshold is rejecting valid associations"

    strict = score(synth.crossing(), min_iou=0.95)
    assert strict["recall"] < r["recall"], \
        "raising min_iou to 0.95 did not reduce recall, so it is not being applied"


def test_low_confidence_detections_continue_tracks_but_never_start_them():
    """The asymmetry the two-stage design turns on. A weak box carries no
    evidence on its own, but a track already carries evidence that something
    is there."""
    tracker = ByteTracker(min_hits=1, new_track_threshold=0.6)
    weak = Detection(np.array([100.0, 100.0, 170.0, 250.0]), 0.3)

    for _ in range(5):
        tracker.update([weak])
    assert not tracker.tracks, "a 0.3-confidence detection started a track on its own"

    strong = Detection(np.array([100.0, 100.0, 170.0, 250.0]), 0.9)
    tracker.update([strong])
    assert len(tracker.tracks) == 1, "a confident detection did not start a track"
    established = tracker.tracks[0].id

    for _ in range(3):
        tracker.update([weak])
    assert tracker.tracks[0].id == established, \
        "a weak detection failed to continue an established track"
    assert tracker.tracks[0].state == "tracked", \
        "the track was not kept alive by the second association stage"


def test_assignment_is_optimal_not_greedy():
    """Greedy commits to the cheapest single pair and can be forced into a bad
    second choice. This cost matrix is built so the two differ."""
    cost = np.array([[0.30, 0.35],
                     [0.31, 0.90]])
    pairs, _, _ = linear_assignment(cost, 0.95)
    total = sum(cost[r, c] for r, c in pairs)
    assert len(pairs) == 2, f"only {len(pairs)} pairs assigned"
    assert abs(total - 0.66) < 1e-9, \
        f"total cost {total:.3f}; the optimal assignment is 0.35 + 0.31 = 0.66"


def test_more_detections_than_tracks_is_handled():
    tracker = ByteTracker(min_hits=1)
    boxes = [np.array([x, 100.0, x + 60, 240.0]) for x in (100.0, 300.0, 500.0)]
    tracker.update([Detection(boxes[0], 0.9)])
    tracker.update([Detection(b, 0.9) for b in boxes])
    assert len(tracker.tracks) == 3, f"{len(tracker.tracks)} tracks for 3 objects"
    assert len({t.id for t in tracker.tracks}) == 3, "duplicate IDs were issued"


# --------------------------------------------------------------------------
# the Kalman filter
# --------------------------------------------------------------------------

def test_the_filter_predicts_constant_velocity():
    """After seeing a steady motion it must extrapolate it. Without this a
    track cannot survive a single missed frame."""
    kf = KalmanBoxFilter()
    mean, cov = kf.initiate(to_xyah([100, 100, 170, 250]))
    for step in range(1, 12):
        mean, cov = kf.predict(mean, cov)
        mean, cov = kf.update(mean, cov, to_xyah(
            [100 + step * 10, 100, 170 + step * 10, 250]))

    predicted, _ = kf.predict(mean, cov)
    expected_cx = 100 + 12 * 10 + 35        # centre of a 70-wide box
    assert abs(predicted[0] - expected_cx) < 12, \
        f"predicted centre {predicted[0]:.1f}, expected about {expected_cx}"


def test_uncertainty_grows_without_measurements():
    """That growth is what lets a track survive an occlusion -- and why a
    track must eventually age out, since a wide enough gate matches
    anything."""
    kf = KalmanBoxFilter()
    mean, cov = kf.initiate(to_xyah([100, 100, 170, 250]))
    first = np.trace(cov)
    for _ in range(10):
        mean, cov = kf.predict(mean, cov)
    assert np.trace(cov) > first, "covariance did not grow across 10 blind predictions"


def test_an_update_reduces_uncertainty():
    kf = KalmanBoxFilter()
    mean, cov = kf.initiate(to_xyah([100, 100, 170, 250]))
    mean, cov = kf.predict(mean, cov)
    before = np.trace(cov)
    mean, cov = kf.update(mean, cov, to_xyah([100, 100, 170, 250]))
    assert np.trace(cov) < before, "an update did not reduce uncertainty"


def test_box_conversions_round_trip():
    box = [100.0, 150.0, 180.0, 350.0]
    assert np.allclose(to_xyxy(to_xyah(box)), box), \
        f"round trip gave {to_xyxy(to_xyah(box))}"
    try:
        to_xyah([10, 10, 20, 10])
        raise AssertionError("a zero-height box was accepted")
    except ValueError:
        pass


def test_iou_is_zero_for_disjoint_boxes():
    """THE classic IoU bug. Without clipping at zero, two non-overlapping
    boxes give a negative width times a negative height -- a POSITIVE
    intersection. Two objects at opposite corners then look like a perfect
    match."""
    a = np.array([0.0, 0.0, 10.0, 10.0])
    far = np.array([[100.0, 100.0, 110.0, 110.0]])
    assert iou(a, far)[0] == 0.0, f"disjoint boxes gave IoU {iou(a, far)[0]}"

    diagonal = np.array([[20.0, 20.0, 30.0, 30.0]])
    assert iou(a, diagonal)[0] == 0.0, "diagonally separated boxes gave positive IoU"

    assert abs(iou(a, np.array([a]))[0] - 1.0) < 1e-9, "a box does not overlap itself fully"
    half = np.array([[5.0, 0.0, 15.0, 10.0]])
    assert abs(iou(a, half)[0] - 1 / 3) < 1e-9, f"expected 1/3, got {iou(a, half)[0]}"


# --------------------------------------------------------------------------
# zones
# --------------------------------------------------------------------------

def test_zone_membership_uses_the_bottom_of_the_box():
    """A floor zone is a region of the ground, and an object touches the
    ground at the bottom edge of its box. Testing the centre puts a tall
    person inside a zone their feet are well outside of."""
    zone = Zone("floor", [(0, 200), (100, 200), (100, 300), (0, 300)])
    standing = [20.0, 50.0, 80.0, 250.0]        # feet at y=250, inside
    assert zone.contains(standing), "an object standing in the zone was not detected"

    above = [20.0, 0.0, 80.0, 150.0]            # feet at y=150, outside
    assert not zone.contains(above), \
        "an object above the zone was counted as inside -- centre used instead of bottom"


def test_a_zone_needs_three_points():
    try:
        Zone("bad", [(0, 0), (1, 1)])
        raise AssertionError("a two-point zone was accepted")
    except ValueError:
        pass


def test_dwell_time_is_not_double_counted():
    """REGRESSION. Dwell was accrued frame by frame AND again on exit as
    `frame - entered`, so every completed visit counted twice."""
    zone = Zone("box", [(0, 0), (500, 0), (500, 500), (0, 500)])
    monitor = ZoneMonitor([zone], fps=10.0)
    tracker = ByteTracker(min_hits=1)

    inside = np.array([100.0, 100.0, 170.0, 250.0])
    outside = np.array([900.0, 900.0, 970.0, 1050.0])

    for frame in range(1, 11):
        tracks = tracker.update([Detection(inside.copy(), 0.9)])
        monitor.update(frame, tracks)
    track = tracker.tracks[0]
    assert track.dwell["box"] == 10, \
        f"10 frames inside recorded as {track.dwell['box']}"

    for frame in range(11, 16):
        monitor.update(frame, [track])          # unchanged position: still inside
    assert track.dwell["box"] == 15

    track.mean[:4] = to_xyah(outside)
    monitor.update(16, [track])
    assert track.dwell["box"] == 15, \
        f"leaving the zone changed the dwell count to {track.dwell['box']}"
    assert monitor.dwell_seconds(track, "box") == 1.5, "fps conversion is wrong"


def test_zone_entries_and_exits_are_recorded():
    zone = Zone("box", [(0, 0), (500, 0), (500, 500), (0, 500)])
    monitor = ZoneMonitor([zone], fps=30.0)
    tracker = ByteTracker(min_hits=1)

    tracks = tracker.update([Detection(np.array([100.0, 100.0, 170.0, 250.0]), 0.9)])
    monitor.update(1, tracks)
    track = tracker.tracks[0]
    track.mean[:4] = to_xyah([900.0, 900.0, 970.0, 1050.0])
    monitor.update(2, [track])

    actions = [e[3] for e in monitor.events]
    assert actions == ["enter", "exit"], f"events were {monitor.events}"
    assert monitor.summary([track])["box"]["entries"] == 1


# --------------------------------------------------------------------------
# metrics and determinism
# --------------------------------------------------------------------------

def test_injected_false_positives_do_not_count_as_misses():
    """A clutter detection belongs to no real object, so failing to track it
    is correct. Counting it as a miss would penalise the right behaviour."""
    scene = synth.walkers(n_objects=3, clutter=2.0, seed=5)
    r = score(scene)
    real_boxes = sum(1 for f in scene.frames for g, _, _ in f if g >= 0)
    assert r["ground_truth_boxes"] == real_boxes, \
        f"counted {r['ground_truth_boxes']} ground-truth boxes, {real_boxes} are real"


def test_mota_can_go_negative():
    """A tracker producing more errors than there are objects scores below
    zero. Clamping it at zero hides how bad a bad result is."""
    scene = synth.walkers(n_objects=2, n_frames=30)
    r = metrics.evaluate(scene, lambda: ByteTracker(min_iou=0.999, min_hits=1,
                                                    new_track_threshold=0.0))
    assert r["mota"] < 0.5, f"a deliberately broken tracker scored MOTA {r['mota']}"


def test_metrics_notice_a_renumbering_tracker():
    """The whole point of ID switches as a metric: a tracker with perfect
    boxes and no identity memory must score badly on IDF1 while looking fine
    on recall."""
    # Dropout is needed to make tracks go unmatched at all -- with a detection
    # present every frame, max_age never fires because nothing is ever lost.
    scene = synth.walkers(n_frames=60, n_objects=3, dropout=0.25, seed=3)
    forgetful = metrics.evaluate(scene, lambda: ByteTracker(max_age=0, min_hits=1))
    remembering = metrics.evaluate(scene, lambda: ByteTracker(max_age=30, min_hits=1))

    assert forgetful["unique_track_ids"] > remembering["unique_track_ids"], \
        (f"a tracker that forgets immediately produced {forgetful['unique_track_ids']} IDs, "
         f"one that remembers produced {remembering['unique_track_ids']} -- "
         f"identity memory is having no effect")
    assert forgetful["idf1"] < remembering["idf1"], \
        f"IDF1 did not notice the renumbering: {forgetful['idf1']} vs {remembering['idf1']}"


def test_tracking_is_deterministic():
    scene = synth.crowd()
    runs = [score(scene) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2], "the tracker is not deterministic"


TESTS = [
    ("ids are stable on a simple scene", test_ids_are_stable_on_a_simple_scene),
    ("crossing objects keep their ids", test_crossing_objects_keep_their_ids),
    ("an occluded object reclaims its id", test_an_occluded_object_reclaims_its_id),
    ("identity survives a crowd", test_identity_survives_a_crowd),
    ("the invariant holds across seeds", test_the_invariant_holds_across_seeds),
    ("a lost track can be reassociated", test_a_lost_track_is_offered_for_reassociation),
    ("min_iou is a minimum overlap", test_the_iou_threshold_is_a_minimum_overlap),
    ("weak detections continue but never start", test_low_confidence_detections_continue_tracks_but_never_start_them),
    ("assignment is optimal not greedy", test_assignment_is_optimal_not_greedy),
    ("more detections than tracks", test_more_detections_than_tracks_is_handled),
    ("the filter predicts constant velocity", test_the_filter_predicts_constant_velocity),
    ("uncertainty grows without measurements", test_uncertainty_grows_without_measurements),
    ("an update reduces uncertainty", test_an_update_reduces_uncertainty),
    ("box conversions round trip", test_box_conversions_round_trip),
    ("iou is zero for disjoint boxes", test_iou_is_zero_for_disjoint_boxes),
    ("zones use the bottom of the box", test_zone_membership_uses_the_bottom_of_the_box),
    ("a zone needs three points", test_a_zone_needs_three_points),
    ("dwell time is not double counted", test_dwell_time_is_not_double_counted),
    ("zone entries and exits are recorded", test_zone_entries_and_exits_are_recorded),
    ("false positives are not misses", test_injected_false_positives_do_not_count_as_misses),
    ("mota can go negative", test_mota_can_go_negative),
    ("metrics notice a renumbering tracker", test_metrics_notice_a_renumbering_tracker),
    ("tracking is deterministic", test_tracking_is_deterministic),
]


def main():
    for name, fn in TESTS:
        check(name, fn)
    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, err in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            print(f"      {err}")
    print(f"\n{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
