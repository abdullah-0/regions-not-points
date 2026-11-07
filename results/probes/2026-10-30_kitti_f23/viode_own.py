"""D-44: our own motion on VIODE after the port, pair by pair against the true motion, as verify_port.py of 2026-10-17.

Frozen numbers then: parking lot mid median 0.39 cm, worst 5% 1.28 cm; city high median 2.90 cm, worst 5% 23.78 cm.
Run in the container: PYTHONPATH=~/src:. python3 viode_own.py <reach px> <recording...>
"""

import sys

import numpy as np

import motion_gate.point_test as point_test
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.point_test import tested_pairs
from motion_gate.stereo import stereo_rig
from ours.own_motion import OwnMotion


def main():
    point_test.FALLBACK_REACH_PX = float(sys.argv[1])
    for case in selected_cases(CASES, sys.argv[2:]):
        recording = case.recording
        rig = stereo_rig(case.settings_file)
        truth = TrueMotion(true_path(recording), rig.camera_in_body)
        stamps = [stamp for stamp in recording.image_timestamps_ns() if truth.covers(stamp)]
        motion = OwnMotion(imu_rows(recording), rig, stamps[0])
        stamps = [stamp for stamp in stamps if motion.covers(stamp)]
        errors, refreshed = [], 0
        for first, second, pair, _ in tested_pairs(rig, corner_detector(case.settings_file), motion, recording, stamps):
            true_shift = truth.first_to_second(first.stamp_ns, second.stamp_ns)[:3, 3]
            errors.append(np.linalg.norm(pair.first_to_second[:3, 3] - true_shift) * 100)
            refreshed += motion.refreshed
        errors = np.array(errors)
        print(
            f"{recording.name}, reach {sys.argv[1]} px: {len(errors)} pairs, median {np.median(errors):.2f} cm, worst 5% "
            f"{np.percentile(errors, 95):.2f} cm, max {errors.max():.2f} cm, refreshed {refreshed / len(errors):.0%}",
            flush=True,
        )


if __name__ == "__main__":
    main()
