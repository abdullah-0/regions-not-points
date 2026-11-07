import cv2
import numpy as np

from motion_gate.point_test import followed, landing_px, no_points, tested_motions
from ours.regions import without_clamp

WINDOW_PICTURES = 5


def window_motions(rig, detector, motion, frames):
    first, last = without_clamp(frames[0]), without_clamp(frames[-1])
    corners = detector.detect(first.left)
    if not corners:
        return no_points()
    start_px = cv2.KeyPoint_convert(corners).astype(np.float32)
    current_px, alive = start_px, np.ones(len(start_px), dtype=bool)
    for earlier, later in zip(frames[:-1], frames[1:]):
        step = motion.pair_motion(earlier.stamp_ns, later.stamp_ns).first_to_second
        seed_px = landing_px(rig, step, earlier.disparity_px, current_px)
        current_px, kept = followed(earlier.left, later.left, current_px, seed_px)
        alive &= kept
        current_px = np.where(alive[:, None], current_px, start_px)
    pair = motion.pair_motion(first.stamp_ns, last.stamp_ns)
    return tested_motions(rig, pair, first, last, start_px[alive], current_px[alive])
