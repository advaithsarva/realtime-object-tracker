"""Multi-object tracking: ByteTrack-style two-stage association, plus zones.

THE INVARIANT
-------------
**One physical object keeps one track ID for as long as it is visible, and no
two objects ever share an ID at the same time.**

That is what "tracking" means, and it is the only thing worth measuring. A
tracker that draws boxes in the right places but renumbers them every few
frames has done detection, not tracking -- and it *looks* perfect on a single
frame, which is how the failure hides. `metrics.py` counts ID switches for
exactly this reason.

THE TWO-STAGE IDEA
------------------
The insight ByteTrack contributed is embarrassingly simple: **do not throw
away low-confidence detections.**

Everyone filters detections at, say, 0.5 confidence and tracks what is left.
But an object that becomes partially occluded does not vanish -- its detection
confidence *drops*. Discarding it loses the track precisely at the moment
tracking is hard, and the object comes back afterwards with a new ID.

So association happens twice:

    stage 1   high-confidence detections  ->  all active tracks
    stage 2   LOW-confidence detections   ->  only the tracks stage 1 missed

A low-confidence box is not trusted enough to start a new track, but it is
trusted enough to *continue* an existing one, because a track already carries
evidence that something is there. That asymmetry is the whole method.
"""

from dataclasses import dataclass, field

import numpy as np

from kalman import CHI2_95, KalmanBoxFilter, iou, to_xyah, to_xyxy

NEW = "new"
TRACKED = "tracked"
LOST = "lost"
REMOVED = "removed"


@dataclass
class Detection:
    box: np.ndarray          # [x1, y1, x2, y2]
    score: float
    label: str = "object"


@dataclass
class Track:
    id: int
    mean: np.ndarray
    covariance: np.ndarray
    label: str
    score: float
    state: str = NEW
    hits: int = 1            # frames matched
    age: int = 0             # frames since last match
    frames: int = 0          # frames alive
    start_frame: int = 0
    history: list = field(default_factory=list)     # (frame, box)
    zone_entries: dict = field(default_factory=dict)  # zone -> entry frame
    dwell: dict = field(default_factory=dict)         # zone -> frames inside

    @property
    def box(self):
        return to_xyxy(self.mean)

    @property
    def centre(self):
        return float(self.mean[0]), float(self.mean[1])

    @property
    def is_active(self):
        """Alive enough to be offered for association.

        LOST is included on purpose. A lost track is one the tracker still
        believes in but cannot currently see, and re-associating it when the
        object reappears is the ENTIRE point of `max_age` -- excluding lost
        tracks here means an occluded object can never recover its identity
        and always comes back as a new ID, while `max_age` sits in the code
        looking like it does something.

        `reported()` is separate and stricter: a lost track is not shown,
        because the tracker should not claim to see something it cannot.
        """
        return self.state in (NEW, TRACKED, LOST)


class ByteTracker:
    """Two-stage association with a Kalman motion model.

    Parameters are all thresholds, and every one of them is a real trade-off
    rather than a magic number -- see the comments on each.
    """

    def __init__(self, high_threshold=0.5, low_threshold=0.1,
                 min_iou=0.2, second_min_iou=0.5,
                 new_track_threshold=0.6, max_age=30, min_hits=3,
                 use_gating=False, std_position=1.0 / 20, std_velocity=1.0 / 160):
        if not 0 <= low_threshold <= high_threshold <= 1:
            raise ValueError(
                f"need 0 <= low ({low_threshold}) <= high ({high_threshold}) <= 1")

        self.high_threshold = high_threshold
        self.low_threshold = low_threshold

        # MINIMUM IoU to accept a match. Note these are stated as IoU, not as
        # the IoU *distance* the ByteTrack paper uses -- its 0.8 and 0.5 are
        # distances, i.e. minimum IoU of 0.2 and 0.5. Reading one as the other
        # demands IoU >= 0.8 for every match, which almost nothing satisfies
        # for a moving object, and the tracker silently reports nearly
        # nothing while every individual component looks correct.
        #
        # Stage 2 is STRICTER, which is the opposite of the intuition: a
        # low-confidence box is less trustworthy, so it must overlap better
        # before it is allowed to continue a track.
        self.min_iou = min_iou
        self.second_min_iou = second_min_iou
        self.new_track_threshold = new_track_threshold

        # How long a track survives with no detection. Too short and every
        # occlusion becomes an ID switch; too long and a departed object's
        # ghost steals the ID of whatever walks past next.
        self.max_age = max_age
        # Frames before a track is reported. Suppresses one-frame false
        # positives at the cost of a short delay on every genuine new object.
        self.min_hits = min_hits

        # OFF by default, and that is a measured decision rather than an
        # oversight. The Mahalanobis gate rejects associations the motion
        # model considers impossible. Measured across all four scenes it
        # never improved a single metric, and on the occlusion scene it cost
        # identity purity outright (0.67 with the gate, 1.00 without) by
        # interfering with reacquisition through the fade.
        #
        # It is kept behind this flag rather than deleted because the case it
        # defends against -- dense crowds of similarly sized objects, where
        # IoU alone will happily match the wrong one -- is NOT represented in
        # these scenes. That absence is a limitation of the evaluation, not
        # evidence the gate is useless. RESULTS.md says both halves.
        self.use_gating = use_gating

        self.kf = KalmanBoxFilter(std_position, std_velocity)
        self.tracks = []
        self.frame = 0
        self._next_id = 1
        self.id_history = {}          # id -> (first frame, last frame)

    def _new_id(self):
        i = self._next_id
        self._next_id += 1
        return i

    def update(self, detections):
        """Advance one frame. Returns the tracks worth reporting."""
        self.frame += 1

        high = [d for d in detections if d.score >= self.high_threshold]
        low = [d for d in detections
               if self.low_threshold <= d.score < self.high_threshold]

        # Predict every active track forward before matching. Associating
        # against last frame's position instead is the single biggest source
        # of ID switches on fast-moving objects.
        active = [t for t in self.tracks if t.is_active]
        for track in active:
            track.mean, track.covariance = self.kf.predict(track.mean, track.covariance)
            track.age += 1
            track.frames += 1

        # --- stage 1: high-confidence detections against all active tracks
        matches, unmatched_tracks, unmatched_high = self._associate(
            active, high, self.min_iou)
        for track_index, det_index in matches:
            self._apply(active[track_index], high[det_index])

        # --- stage 2: low-confidence detections against what stage 1 missed
        remaining = [active[i] for i in unmatched_tracks]
        matches2, still_unmatched, _ = self._associate(
            remaining, low, self.second_min_iou)
        for track_index, det_index in matches2:
            self._apply(remaining[track_index], low[det_index])

        # Tracks matched by nothing this frame. They stay in the pool and keep
        # being predicted forward, so a reappearing object can reclaim its ID,
        # until they age out.
        for i in still_unmatched:
            track = remaining[i]
            track.state = LOST
            if track.age > self.max_age:
                track.state = REMOVED

        # --- new tracks, from confident detections only.
        # A low-confidence box may continue a track but never start one:
        # a track carries accumulated evidence that something is there, a
        # single weak detection carries none.
        for i in unmatched_high:
            detection = high[i]
            if detection.score >= self.new_track_threshold:
                self._start(detection)

        self.tracks = [t for t in self.tracks if t.state != REMOVED]
        for track in self.tracks:
            if track.state == TRACKED:
                track.history.append((self.frame, track.box.copy()))
                self.id_history[track.id] = (
                    self.id_history.get(track.id, (self.frame, self.frame))[0], self.frame)

        return self.reported()

    def reported(self):
        """Tracks confirmed enough to show.

        `min_hits` is a delay, and a track that is currently lost is not
        reported even though it still exists -- the tracker keeps believing in
        it, but does not claim to see it.
        """
        return [t for t in self.tracks
                if t.state == TRACKED and t.hits >= self.min_hits]

    # -- association -----------------------------------------------------

    def _associate(self, tracks, detections, min_iou):
        """Match tracks to detections by IoU, gated by the motion model.

        `min_iou` is the minimum overlap to accept; the assignment works in
        distance space, so the cost ceiling is `1 - min_iou`.

        Returns (matches, unmatched track indices, unmatched detection
        indices).
        """
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        det_boxes = np.array([d.box for d in detections], dtype=float)
        cost = np.ones((len(tracks), len(detections)))

        for i, track in enumerate(tracks):
            overlaps = iou(track.box, det_boxes)
            cost[i] = 1.0 - overlaps

            if self.use_gating:
                # Reject matches the motion model considers impossible, before
                # the assignment sees them. Without this, the assignment will
                # happily pair a track with a detection on the far side of the
                # frame if nothing else is available -- an ID switch that the
                # IoU threshold alone does not always catch, because a large
                # box can overlap a distant small one.
                measurements = np.array([to_xyah(d.box) for d in detections])
                distances = self.kf.gating_distance(
                    track.mean, track.covariance, measurements)
                cost[i][distances > CHI2_95[4]] = 1e5

        matches, unmatched_t, unmatched_d = linear_assignment(cost, 1 - min_iou)
        return matches, unmatched_t, unmatched_d

    def _apply(self, track, detection):
        track.mean, track.covariance = self.kf.update(
            track.mean, track.covariance, to_xyah(detection.box))
        track.state = TRACKED
        track.hits += 1
        track.age = 0
        track.score = detection.score

    def _start(self, detection):
        mean, covariance = self.kf.initiate(to_xyah(detection.box))
        track = Track(id=self._new_id(), mean=mean, covariance=covariance,
                      label=detection.label, score=detection.score,
                      state=TRACKED, start_frame=self.frame)
        self.tracks.append(track)
        return track


def linear_assignment(cost, max_cost):
    """Hungarian assignment, falling back to greedy without scipy.

    scipy's `linear_sum_assignment` is optimal; the greedy fallback is not. On
    the crossing-objects case that is exactly where they differ -- greedy
    commits to the cheapest single pair and can be forced into a bad second
    choice, which shows up as an ID switch. `RESULTS.md` reports both so the
    cost of the fallback is a number rather than a caveat.
    """
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))

    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(cost)
        pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= max_cost]
    except ImportError:
        pairs = _greedy(cost, max_cost)

    matched_t = {r for r, _ in pairs}
    matched_d = {c for _, c in pairs}
    return (pairs,
            [i for i in range(cost.shape[0]) if i not in matched_t],
            [j for j in range(cost.shape[1]) if j not in matched_d])


def _greedy(cost, max_cost):
    """Repeatedly take the cheapest remaining pair."""
    pairs = []
    used_rows, used_cols = set(), set()
    order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
    for r, c in order:
        if cost[r, c] > max_cost:
            break
        if r in used_rows or c in used_cols:
            continue
        pairs.append((int(r), int(c)))
        used_rows.add(r)
        used_cols.add(c)
    return pairs


# --------------------------------------------------------------------------
# zones
# --------------------------------------------------------------------------

class Zone:
    """A named polygon, with dwell-time accounting.

    Membership is tested on the box's **bottom-centre** point, not its centre.
    For a person or vehicle seen from a normal camera angle, the bottom edge
    is where they touch the ground, and a floor zone is a region of the
    ground. Using the box centre puts a tall person "inside" a zone their feet
    are well outside of.
    """

    def __init__(self, name, polygon):
        if len(polygon) < 3:
            raise ValueError(f"zone {name!r} needs at least 3 points, got {len(polygon)}")
        self.name = name
        self.polygon = [(float(x), float(y)) for x, y in polygon]

    def contains(self, box):
        x1, y1, x2, y2 = box
        return self._point_inside((x1 + x2) / 2, y2)

    def _point_inside(self, x, y):
        """Ray casting. Odd crossings means inside.

        The `(yi > y) != (yj > y)` test uses strict-versus-non-strict
        comparison deliberately: it counts a vertex exactly on the ray once
        rather than twice, which is what stops a point level with a vertex
        being reported as outside.
        """
        inside = False
        n = len(self.polygon)
        for i in range(n):
            xi, yi = self.polygon[i]
            xj, yj = self.polygon[(i - 1) % n]
            if (yi > y) != (yj > y):
                x_cross = (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
                if x < x_cross:
                    inside = not inside
        return inside


class ZoneMonitor:
    """Tracks which objects are in which zones, and for how long."""

    def __init__(self, zones=None, fps=30.0):
        self.zones = list(zones or [])
        self.fps = fps
        self.events = []          # (frame, track id, zone, "enter"/"exit")

    def update(self, frame, tracks):
        for track in tracks:
            for zone in self.zones:
                inside = zone.contains(track.box)
                was_inside = zone.name in track.zone_entries

                if inside and not was_inside:
                    track.zone_entries[zone.name] = frame
                    track.dwell[zone.name] = track.dwell.get(zone.name, 0) + 1
                    self.events.append((frame, track.id, zone.name, "enter"))
                elif inside:
                    # Accrue one frame at a time, so a track still inside when
                    # the video ends has a dwell time. Counting only on exit
                    # loses every object that never leaves, which on a fixed
                    # camera is often the interesting ones.
                    track.dwell[zone.name] = track.dwell.get(zone.name, 0) + 1
                elif was_inside:
                    # Exit: just close the entry. Dwell was already accrued
                    # frame by frame above -- adding (frame - entered) here as
                    # well would double count every zone visit.
                    track.zone_entries.pop(zone.name)
                    self.events.append((frame, track.id, zone.name, "exit"))

    def dwell_seconds(self, track, zone_name):
        return track.dwell.get(zone_name, 0) / self.fps

    def summary(self, tracks):
        out = {}
        for zone in self.zones:
            entries = [e for e in self.events if e[2] == zone.name and e[3] == "enter"]
            dwells = [t.dwell.get(zone.name, 0) / self.fps for t in tracks
                      if t.dwell.get(zone.name)]
            out[zone.name] = {
                "entries": len(entries),
                "unique_objects": len({e[1] for e in entries}),
                "total_dwell_seconds": round(sum(dwells), 2),
                "mean_dwell_seconds": round(sum(dwells) / len(dwells), 2) if dwells else 0.0,
                "max_dwell_seconds": round(max(dwells), 2) if dwells else 0.0,
            }
        return out
