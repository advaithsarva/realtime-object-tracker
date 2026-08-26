"""A constant-velocity Kalman filter for boxes, written out.

State is 8-dimensional: `[cx, cy, a, h, vx, vy, va, vh]` -- centre, aspect
ratio, height, and the velocity of each. Width is derived as `a * h` rather
than tracked, because width and height are strongly correlated for a rigid
object and tracking both independently lets a box drift into nonsense shapes
during an occlusion.

WHY A FILTER AT ALL
-------------------
A tracker could just match each detection to the nearest box in the previous
frame. That works until something is occluded for three frames, and then the
track is lost and the object comes back with a new ID.

The filter provides a *prediction* -- where the object should be now, given
where it was going -- so a track survives frames with no detection at all, and
so association is against the predicted position rather than a stale one. On
fast-moving objects that difference is most of the tracker's accuracy.

THE TUNING KNOB
---------------
`std_position` and `std_velocity` are noise scales, and they are the honest
version of "the physical world needs tuning a minimal model cannot see". They
say how much to trust the motion model versus the detector. Too much trust in
the model and the box lags behind a manoeuvring object; too little and it
jitters with every noisy detection. The defaults come from the SORT/DeepSORT
line of work; the right value depends on the camera, the frame rate and what
is being tracked, so they are constructor arguments, not constants.
"""

import numpy as np

# Chi-square 95% confidence bounds by degrees of freedom. Used to reject
# associations that are implausible given the filter's own uncertainty --
# a gate that adapts to how confident the track is, unlike a fixed pixel
# threshold.
CHI2_95 = {1: 3.841, 2: 5.991, 3: 7.815, 4: 9.488}


class KalmanBoxFilter:
    """Tracks one box through time."""

    def __init__(self, std_position=1.0 / 20, std_velocity=1.0 / 160):
        self.ndim = 4
        self.std_position = std_position
        self.std_velocity = std_velocity

        # Constant velocity: position += velocity * dt, with dt = 1 frame.
        self.motion = np.eye(8)
        for i in range(4):
            self.motion[i, i + 4] = 1.0

        # We observe position only; velocity is inferred.
        self.observation = np.eye(4, 8)

    def initiate(self, measurement):
        """Start a track from one detection. Velocity starts at zero.

        The initial covariance is deliberately large on the velocity terms --
        we have seen one frame and know nothing about how the object moves, so
        claiming otherwise makes the first few predictions confidently wrong.
        """
        mean = np.zeros(8)
        mean[:4] = measurement

        height = measurement[3]
        std = np.array([
            2 * self.std_position * height,      # cx
            2 * self.std_position * height,      # cy
            1e-2,                                # aspect ratio: nearly constant
            2 * self.std_position * height,      # h
            10 * self.std_velocity * height,     # vx: unknown, so wide
            10 * self.std_velocity * height,     # vy
            1e-5,                                # va
            10 * self.std_velocity * height,     # vh
        ])
        return mean, np.diag(np.square(std))

    def predict(self, mean, covariance):
        """Advance one frame. Uncertainty always grows here.

        That growth is what lets a track survive an occlusion: each frame
        without a measurement widens the gate, so the object can reappear
        further from where it was last seen and still be matched. It also
        means a track that goes unmatched for long enough will eventually
        match almost anything, which is exactly why tracks have a maximum age.
        """
        height = mean[3]
        std = np.array([
            self.std_position * height, self.std_position * height,
            1e-2, self.std_position * height,
            self.std_velocity * height, self.std_velocity * height,
            1e-5, self.std_velocity * height,
        ])
        noise = np.diag(np.square(std))

        mean = self.motion @ mean
        covariance = self.motion @ covariance @ self.motion.T + noise
        return mean, covariance

    def project(self, mean, covariance):
        """Map the state into measurement space, adding detector noise."""
        height = mean[3]
        std = np.array([
            self.std_position * height, self.std_position * height,
            1e-1, self.std_position * height,
        ])
        noise = np.diag(np.square(std))

        projected_mean = self.observation @ mean
        projected_cov = self.observation @ covariance @ self.observation.T
        return projected_mean, projected_cov + noise

    def update(self, mean, covariance, measurement):
        """Fold in a detection.

        The Kalman gain decides how far to move toward the measurement: high
        when the filter is uncertain, low when it is confident. That is the
        whole idea -- it is a weighted average whose weights come from the
        covariances rather than from a hand-picked constant.
        """
        projected_mean, projected_cov = self.project(mean, covariance)

        # Solve rather than invert. np.linalg.inv on a near-singular
        # covariance produces large, plausible-looking garbage; solve at least
        # raises. Covariances go near-singular when a track has been updated
        # many times with identical measurements, which happens with a static
        # object.
        gain = np.linalg.solve(
            projected_cov.T, (covariance @ self.observation.T).T).T

        innovation = measurement - projected_mean
        new_mean = mean + gain @ innovation
        new_covariance = covariance - gain @ projected_cov @ gain.T
        return new_mean, new_covariance

    def gating_distance(self, mean, covariance, measurements):
        """Squared Mahalanobis distance to each measurement.

        Mahalanobis rather than Euclidean because it is scaled by the filter's
        own uncertainty: 20 pixels is a huge error for a confidently-tracked
        object and nothing at all for one that has been occluded for ten
        frames. A fixed pixel threshold cannot express that.
        """
        projected_mean, projected_cov = self.project(mean, covariance)
        measurements = np.atleast_2d(measurements)
        delta = measurements - projected_mean

        try:
            factor = np.linalg.cholesky(projected_cov)
        except np.linalg.LinAlgError:
            # Not positive definite -- numerically degenerate. Refuse to gate
            # rather than returning a distance that means nothing.
            return np.full(len(measurements), np.inf)

        z = np.linalg.solve(factor, delta.T)
        return np.sum(z * z, axis=0)


# --------------------------------------------------------------------------
# box conversions
# --------------------------------------------------------------------------

def to_xyah(box):
    """`[x1, y1, x2, y2]` -> `[cx, cy, aspect, height]`."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if height <= 0:
        raise ValueError(f"box has non-positive height: {box}")
    return np.array([x1 + width / 2, y1 + height / 2, width / height, height])


def to_xyxy(xyah):
    """`[cx, cy, aspect, height]` -> `[x1, y1, x2, y2]`."""
    cx, cy, aspect, height = xyah[:4]
    width = aspect * height
    return np.array([cx - width / 2, cy - height / 2,
                     cx + width / 2, cy + height / 2])


def iou(box, boxes):
    """Intersection over union of one box against many.

    Clipped at zero on both axes: without the clip, two non-overlapping boxes
    produce a negative width times a negative height, which is a *positive*
    intersection area. Two objects at opposite corners of the frame then look
    like a perfect match. It is the classic IoU bug and it is silent.
    """
    boxes = np.atleast_2d(boxes)
    if len(boxes) == 0:
        return np.zeros(0)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * \
        np.clip(boxes[:, 3] - boxes[:, 1], 0, None)

    union = area + areas - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
