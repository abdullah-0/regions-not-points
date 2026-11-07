from dataclasses import dataclass, replace

import cv2
import numpy as np

from motion_gate.stereo import LEFT_CAMERA, RIGHT_CAMERA, stereo_frame

CUT_OFFS = {95: 7.81, 99: 11.34}
GATE_CONFIDENCE = 99
PIXEL_SIGMA_PX = 1.0
DISPARITY_SIGMA_PX = 0.5
ROUND_TRIP_LIMIT_PX = 1.0
TRACKING_WINDOW_PX = 21
TRACKING_LEVELS = 3
SEEDED_TRACKING_LEVELS = 0
FALLBACK_REACH_PX = 50.0
FOLLOW_ROUNDS = 4
SETTLED_M = 0.01
NOWHERE_PX = -1.0e4


@dataclass(frozen=True)
class PointMotions:
    first_px: np.ndarray
    second_px: np.ndarray
    first_position_m: np.ndarray
    second_position_m: np.ndarray
    first_covariance: np.ndarray
    second_covariance: np.ndarray
    mahalanobis_squared: np.ndarray

    @property
    def first_depth_m(self):
        return self.first_position_m[:, 2]

    @property
    def tested(self):
        return np.isfinite(self.mahalanobis_squared)

    def flagged(self, confidence):
        return self.tested & (np.nan_to_num(self.mahalanobis_squared) > CUT_OFFS[confidence])


def no_points():
    return PointMotions(
        np.empty((0, 2), dtype=np.float32),
        np.empty((0, 2), dtype=np.float32),
        np.empty((0, 3)),
        np.empty((0, 3)),
        np.empty((0, 3, 3)),
        np.empty((0, 3, 3)),
        np.empty(0),
    )


def cross_matrices(vectors):
    x, y, z = vectors.T
    zero = np.zeros_like(x)
    return np.stack(
        [np.stack([zero, -z, y], -1), np.stack([z, zero, -x], -1), np.stack([-y, x, zero], -1)],
        -2,
    )


def inside(points_px, picture):
    height, width = picture.shape
    return (points_px >= 0).all(axis=1) & (points_px[:, 0] <= width - 1) & (points_px[:, 1] <= height - 1)


def landing_px(rig, first_to_second, disparity_px, corners_px):
    columns, rows = np.rint(corners_px).astype(int).T
    disparity = disparity_px[rows, columns].astype(float)
    rays = np.column_stack(
        [
            (corners_px[:, 0] - rig.centre_x_px) / rig.focal_x_px,
            (corners_px[:, 1] - rig.centre_y_px) / rig.focal_y_px,
            np.ones(len(corners_px)),
        ]
    )
    turn, shift = first_to_second[:3, :3], first_to_second[:3, 3]
    with_depth = disparity > 0
    moved = rays @ turn.T
    depth = rig.focal_x_px * rig.baseline_m / disparity[with_depth]
    moved[with_depth] = (rays[with_depth] * depth[:, None]) @ turn.T + shift
    with np.errstate(divide="ignore", invalid="ignore"):
        landing = np.column_stack(
            [
                rig.focal_x_px * moved[:, 0] / moved[:, 2] + rig.centre_x_px,
                rig.focal_y_px * moved[:, 1] / moved[:, 2] + rig.centre_y_px,
            ]
        ).astype(np.float32)
    landing[~np.isfinite(landing).all(axis=1)] = NOWHERE_PX
    return landing


def followed(first, second, corners_px, seed_px=None):
    if seed_px is None:
        return round_trip(first, second, corners_px, None, TRACKING_LEVELS)
    forward, kept = round_trip(first, second, corners_px, seed_px, SEEDED_TRACKING_LEVELS)
    kept &= inside(seed_px, second)
    # A corner the seeded search loses may sit on something that moves; the wide search is trusted only within reach.
    fallback = np.flatnonzero(~kept & (np.linalg.norm(seed_px - corners_px, axis=1) <= FALLBACK_REACH_PX))
    if len(fallback):
        wide_forward, wide_kept = round_trip(first, second, corners_px[fallback], None, TRACKING_LEVELS)
        forward[fallback[wide_kept]] = wide_forward[wide_kept]
        kept[fallback[wide_kept]] = True
    return forward, kept


def round_trip(first, second, corners_px, seed_px, levels):
    window = (TRACKING_WINDOW_PX, TRACKING_WINDOW_PX)
    seeded = seed_px is not None
    flags = cv2.OPTFLOW_USE_INITIAL_FLOW if seeded else 0
    forward, found, _ = cv2.calcOpticalFlowPyrLK(
        first, second, corners_px, seed_px.copy() if seeded else None, winSize=window, maxLevel=levels, flags=flags
    )
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(
        second, first, forward, corners_px.copy() if seeded else None, winSize=window, maxLevel=levels, flags=flags
    )
    round_trip_px = np.linalg.norm(back - corners_px, axis=1)
    kept = (
        (found[:, 0] == 1) & (found_back[:, 0] == 1) & (round_trip_px < ROUND_TRIP_LIMIT_PX) & inside(forward, second)
    )
    return forward, kept


def tracked(first, second, corners_px, seed_px=None):
    forward, kept = followed(first, second, corners_px, seed_px)
    return corners_px[kept], forward[kept]


def positions(rig, points_px, disparity_px):
    columns, rows = np.rint(points_px).astype(int).T
    disparity = disparity_px[rows, columns].astype(float)
    disparity[disparity <= 0] = np.nan
    depth = rig.focal_x_px * rig.baseline_m / disparity
    x = (points_px[:, 0] - rig.centre_x_px) * depth / rig.focal_x_px
    y = (points_px[:, 1] - rig.centre_y_px) * depth / rig.focal_y_px
    position = np.column_stack([x, y, depth])
    jacobian = np.zeros((len(points_px), 3, 3))
    jacobian[:, 0, 0] = depth / rig.focal_x_px
    jacobian[:, 1, 1] = depth / rig.focal_y_px
    jacobian[:, :, 2] = -position / disparity[:, None]
    noise = np.array([PIXEL_SIGMA_PX, PIXEL_SIGMA_PX, DISPARITY_SIGMA_PX]) ** 2
    covariance = (jacobian * noise) @ jacobian.transpose(0, 2, 1)
    return position, covariance


def point_motions(rig, detector, pair, first, second, refit=None):
    corners = detector.detect(first.left)
    if not corners:
        return no_points()
    corners_px = cv2.KeyPoint_convert(corners).astype(np.float32)
    seed = pair.first_to_second
    for _ in range(FOLLOW_ROUNDS if refit is not None else 0):
        seed_px = landing_px(rig, seed, first.disparity_px, corners_px)
        forward, kept = round_trip(first.left, second.left, corners_px, seed_px, SEEDED_TRACKING_LEVELS)
        kept &= inside(seed_px, second.left)
        seeded_pair = replace(pair, first_to_second=seed)
        fit = refit(tested_motions(rig, seeded_pair, first, second, corners_px[kept], forward[kept]), seed)
        if fit is None:
            break
        moved_m = np.linalg.norm(fit[0][:3, 3] - seed[:3, 3])
        seed = fit[0]
        if moved_m < SETTLED_M:
            break
    seed_px = landing_px(rig, seed, first.disparity_px, corners_px)
    first_px, second_px = tracked(first.left, second.left, corners_px, seed_px)
    return tested_motions(rig, pair, first, second, first_px, second_px)


def tested_motions(rig, pair, first, second, first_px, second_px):
    first_position, first_covariance = positions(rig, first_px, first.disparity_px)
    second_position, second_covariance = positions(rig, second_px, second.disparity_px)

    turn, shift = pair.first_to_second[:3, :3], pair.first_to_second[:3, 3]
    with_depth = np.isfinite(first_position[:, 2]) & np.isfinite(second_position[:, 2])
    gap = second_position[with_depth] - (first_position[with_depth] @ turn.T + shift)
    turn_effect = turn @ cross_matrices(first_position[with_depth])
    gap_covariance = (
        second_covariance[with_depth]
        + turn @ first_covariance[with_depth] @ turn.T
        + pair.shift_covariance
        + turn_effect @ pair.turn_covariance @ turn_effect.transpose(0, 2, 1)
    )
    mahalanobis_squared = np.full(len(first_px), np.nan)
    mahalanobis_squared[with_depth] = np.einsum(
        "ni,ni->n", gap, np.linalg.solve(gap_covariance, gap[..., None])[..., 0]
    )
    return PointMotions(
        first_px,
        second_px,
        first_position,
        second_position,
        first_covariance,
        second_covariance,
        mahalanobis_squared,
    )


def tested_pairs(rig, detector, motion, recording, stamps):
    first = stereo_frame(rig, recording, stamps[0])
    for stamp in stamps[1:]:
        second = stereo_frame(rig, recording, stamp)
        pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
        motions = point_motions(rig, detector, pair, first, second, motion.refit)
        motion.after_test(motions, first, second)
        yield first, second, pair, motions
        first = second


@dataclass(frozen=True)
class FlaggedMasks:
    shape: tuple
    points_px: dict

    def flagged_count(self, camera, stamp_ns):
        return len(self.points_px.get((camera, stamp_ns), ()))

    def mask(self, camera, stamp_ns):
        mask = np.zeros(self.shape, dtype=bool)
        points_px = self.points_px.get((camera, stamp_ns))
        if points_px is None or not len(points_px):
            return mask
        columns, rows = np.rint(points_px).astype(int).T
        on_picture = (columns >= 0) & (columns < self.shape[1]) & (rows >= 0) & (rows < self.shape[0])
        mask[rows[on_picture], columns[on_picture]] = True
        return mask


def flagged_masks(rig, detector, motion, recording, stamps):
    if rig.straightening_maps is not None:
        raise SystemExit(
            "The point gate hides points on the pictures as stored, so their cameras must need no straightening"
        )
    points_px, shape = {}, None
    for _, second, _, motions in tested_pairs(rig, detector, motion, recording, stamps):
        shape = second.left.shape
        left_px = motions.second_px[motions.flagged(GATE_CONFIDENCE)].astype(float)
        columns, rows = np.rint(left_px).astype(int).T
        right_px = left_px.copy()
        right_px[:, 0] -= second.disparity_px[rows, columns]
        points_px[(LEFT_CAMERA, second.stamp_ns)] = left_px
        points_px[(RIGHT_CAMERA, second.stamp_ns)] = right_px
    return FlaggedMasks(shape, points_px)
