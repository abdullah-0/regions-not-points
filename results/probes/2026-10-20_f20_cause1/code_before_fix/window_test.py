import cv2
import numpy as np

from motion_gate.point_test import followed, no_points, tested_motions

WINDOW_PICTURES = 5


def window_motions(rig, detector, motion, frames):
    first, last = frames[0], frames[-1]
    corners = detector.detect(first.left)
    if not corners:
        return no_points()
    start_px = cv2.KeyPoint_convert(corners).astype(np.float32)
    current_px, alive = start_px, np.ones(len(start_px), dtype=bool)
    for earlier, later in zip(frames[:-1], frames[1:]):
        current_px, kept = followed(earlier.left, later.left, current_px)
        alive &= kept
        current_px = np.where(alive[:, None], current_px, start_px)
    pair = motion.pair_motion(first.stamp_ns, last.stamp_ns)
    return tested_motions(rig, pair, first, last, start_px[alive], current_px[alive])
