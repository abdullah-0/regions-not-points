# Scratch check, not part of the repo. Runs inside the uav container, fed on stdin.
# The corners found in the oldest picture must give the same results as before the F-09 fix.
import importlib.util
import sys
from dataclasses import fields

import numpy as np

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.point_test import GATE_CONFIDENCE
from motion_gate.stereo import stereo_rig
from ours import window_test
from region_score import window_frames

spec = importlib.util.spec_from_file_location(
    "window_before", "/home/ubuntu/results/probes/2026-10-15_16/code_before_each_fix/window_test_before_F-09.py"
)
before = importlib.util.module_from_spec(spec)
spec.loader.exec_module(before)

MOMENTS = {"viode_parking_lot_mid": [20.0, 42.69], "viode_parking_lot_high": [30.55]}

for case in selected_cases(CASES, list(MOMENTS)):
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    motion = TrueMotion(true_path(case.recording), rig.camera_in_body)
    stamps = case.recording.image_timestamps_ns()
    for at_s in MOMENTS[case.recording.name]:
        frames = window_frames(rig, case.recording, motion, stamps, at_s)
        old = before.window_motions(rig, detector, motion, frames)
        new = window_test.window_motions(rig, detector, motion, frames)
        count = len(old.first_px)
        same = all(
            np.array_equal(getattr(old, f.name), getattr(new, f.name)[:count], equal_nan=True) for f in fields(old)
        )
        print(
            f"{case.recording.name} {at_s:6.2f} s: oldest-picture corners identical: {same}. "
            f"tested before {old.tested.sum()}, after {new.tested.sum()}; "
            f"called moving before {old.flagged(GATE_CONFIDENCE).sum()}, after {new.flagged(GATE_CONFIDENCE).sum()}"
        )
