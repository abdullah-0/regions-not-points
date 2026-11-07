from dataclasses import fields

import cv2
import numpy as np
from scipy.spatial import cKDTree

from motion_gate.point_test import PointMotions, followed, no_points, tested_motions

WINDOW_PICTURES = 5
SAME_CORNER_PX = 3.0


def found_px(detector, picture):
    return cv2.KeyPoint_convert(detector.detect(picture)).astype(np.float32).reshape(-1, 2)


def new_corners(found, followed_px):
    if not len(found) or not len(followed_px):
        return found
    distance, _ = cKDTree(followed_px).query(found)
    return found[distance > SAME_CORNER_PX]


def joined(parts):
    return PointMotions(*(np.concatenate([getattr(part, field.name) for part in parts]) for field in fields(PointMotions)))


def window_motions(rig, detector, motion, frames):
    start_px = current_px = np.empty((0, 2), dtype=np.float32)
    alive, started = np.empty(0, dtype=bool), np.empty(0, dtype=int)
    for index, frame in enumerate(frames):
        if index and len(current_px):
            moved_px, kept = followed(frames[index - 1].left, frame.left, current_px)
            alive &= kept
            current_px = np.where(alive[:, None], moved_px, start_px)
        if index < len(frames) - 1:
            new_px = new_corners(found_px(detector, frame.left), current_px[alive])
            start_px, current_px = (np.concatenate([px, new_px]) for px in (start_px, current_px))
            alive = np.concatenate([alive, np.ones(len(new_px), dtype=bool)])
            started = np.concatenate([started, np.full(len(new_px), index)])

    parts = []
    for index in np.unique(started[alive]):
        chosen = alive & (started == index)
        pair = motion.pair_motion(frames[index].stamp_ns, frames[-1].stamp_ns)
        parts.append(tested_motions(rig, pair, frames[index], frames[-1], start_px[chosen], current_px[chosen]))
    return joined(parts) if parts else no_points()
