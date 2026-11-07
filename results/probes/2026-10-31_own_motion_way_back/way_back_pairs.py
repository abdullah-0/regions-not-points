"""Our own motion pair by pair on one recording, without the way back, with both branches, or with the offered-fit branch
only: its error per pair against the true motion and each use of the way back. No masks, no SLAM.
Also the speed change each correction makes (jump_m_s).
Run in the container from this folder: PYTHONPATH=~/src python3 way_back_pairs.py <without|both|offered|guard:<m/s>> <recording> <out csv>
"""

import csv
import sys

import numpy as np

import way_back
from baseline_kitti import CASES as KITTI_CASES
from baseline_viode import CASES as VIODE_CASES
from corners import corner_detector
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.point_test import tested_pairs
from motion_gate.stereo import stereo_rig
from ours import own_motion
from recording import NANOSECONDS_PER_SECOND


def main():
    mode, name, out_file = sys.argv[1:4]
    if mode.startswith("guard:"):
        way_back.patch(max_jump_m_s=float(mode.split(":")[1]))
    elif mode != "without":
        way_back.patch(("own fit", "offered fit") if mode == "both" else ("offered fit",))
    case = next(case for case in VIODE_CASES + KITTI_CASES if case.recording.name == name)
    rig = stereo_rig(case.settings_file)
    truth = TrueMotion(true_path(case.recording), rig.camera_in_body)
    imu = imu_rows(case.recording)
    stamps = [stamp for stamp in case.recording.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    motion = own_motion.OwnMotion(imu, rig, stamps[0])
    rows = []
    for first, second, pair, _ in tested_pairs(rig, corner_detector(case.settings_file), motion, case.recording, stamps):
        true_step = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        duration_s = (second.stamp_ns - first.stamp_ns) / NANOSECONDS_PER_SECOND
        rows.append(
            {
                "time_s": f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:.2f}",
                "own_speed_m_s": f"{np.linalg.norm(motion.speed_and_gravity[:3]):.3f}",
                "true_speed_m_s": f"{np.linalg.norm(true_step[:3, 3]) / duration_s:.3f}",
                "jump_m_s": f"{getattr(motion, 'jump_m_s', 0.0) if motion.refreshed else 0.0:.3f}",
                "step_error_cm": f"{np.linalg.norm(pair.first_to_second[:3, 3] - true_step[:3, 3]) * 100:.2f}",
                "true_step_cm": f"{np.linalg.norm(true_step[:3, 3]) * 100:.2f}",
                "refreshed": int(motion.refreshed),
                "way_back": getattr(motion, "way_back", ""),
                "guarded_so_far": getattr(motion, "guarded", 0),
            }
        )
    with open(out_file, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
