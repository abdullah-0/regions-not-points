# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin.
# How far does a corner found again in a later picture of the window sit from the older corner being followed?
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.point_test import followed
from motion_gate.stereo import stereo_rig
from region_score import window_frames

MOMENTS = {"viode_parking_lot_mid": [20.0, 41.75, 42.69], "viode_parking_lot_high": [30.55, 52.04]}
EDGES = [0.5, 1, 1.5, 2, 3, 4, 6, 10, np.inf]

for case in selected_cases(CASES, list(MOMENTS)):
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    motion = TrueMotion(true_path(case.recording), rig.camera_in_body)
    stamps = case.recording.image_timestamps_ns()
    for at_s in MOMENTS[case.recording.name]:
        frames = window_frames(rig, case.recording, motion, stamps, at_s)
        start = cv2.KeyPoint_convert(detector.detect(frames[0].left)).astype(np.float32)
        current, alive = start, np.ones(len(start), dtype=bool)
        for k in range(1, len(frames)):
            current, kept = followed(frames[k - 1].left, frames[k].left, current)
            alive &= kept
            current = np.where(alive[:, None], current, start)
            found = cv2.KeyPoint_convert(detector.detect(frames[k].left))
            distance, _ = cKDTree(current[alive]).query(found)
            counts = np.histogram(distance, bins=[0] + EDGES)[0]
            cumulative = np.cumsum(counts) / len(found) * 100
            print(
                f"{case.recording.name} {at_s:6.2f} s picture {k}: older alive {alive.sum():4d}, found {len(found):4d}, "
                + " ".join(f"<{e}:{c:5.1f}%" for e, c in zip(EDGES[:-1], cumulative[:-1]))
            )
