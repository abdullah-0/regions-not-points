"""KITTI drive 01 with our own motion's second way back (way_back.py), or without it: our masks over the whole drive as
src/region_gate.py --test window --motion own makes them, and our own motion per pair against the true motion. No SLAM.
Without it, the masks should equal S3 after D-45 (12.6 percent hidden). Changes nothing in src/.
Run in the container from this folder: PYTHONPATH=~/src python3 way_back_kitti.py <with|without|guard:<m/s>|spread:<ratio>> <out csv>
"""

import csv
import sys
from pathlib import Path

import numpy as np

import way_back
from corners import corner_detector
from experiment import DATASETS
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.point_test import point_motions
from motion_gate.stereo import stereo_rig, stereo_windows
from ours import own_motion
from ours.regions import moving_area
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND, Recording

RECORDING = Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01")
SETTINGS = Path.home() / "src" / "settings" / "kitti_2011_10_03_stereo.yaml"


def main():
    if sys.argv[1] == "with":
        way_back.patch()
    elif sys.argv[1].startswith("guard:"):
        way_back.patch(max_jump_m_s=float(sys.argv[1].split(":")[1]))
    elif sys.argv[1].startswith("spread:"):
        way_back.patch(depth_spread=float(sys.argv[1].split(":")[1]))
    out_file = Path(sys.argv[2])
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = RECORDING.image_timestamps_ns()
    motion, rows = None, []
    for frames in stereo_windows(rig, RECORDING, stamps, WINDOW_PICTURES, lambda s: truth.covers(s) and imu.covers(s)):
        first, second = frames[-2], frames[-1]
        if motion is None:
            motion = own_motion.chained_own_motion(imu, rig, detector, frames)
        pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
        motions = point_motions(rig, detector, pair, first, second, motion.refit)
        motion.after_test(motions, first, second)
        own = motion.motion
        true_step = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        duration_s = (second.stamp_ns - first.stamp_ns) / NANOSECONDS_PER_SECOND
        area = moving_area(second, window_motions(rig, detector, motion, frames))
        rows.append(
            {
                "time_s": f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:.2f}",
                "own_speed_m_s": f"{np.linalg.norm(own.speed_and_gravity[:3]):.2f}",
                "true_speed_m_s": f"{np.linalg.norm(true_step[:3, 3]) / duration_s:.2f}",
                "step_error_cm": f"{np.linalg.norm(pair.first_to_second[:3, 3] - true_step[:3, 3]) * 100:.1f}",
                "speed_sigma_m_s": f"{np.sqrt(np.trace(own.state_covariance[:3, :3]) / 3):.3f}",
                "refreshed": int(own.refreshed),
                "way_back": getattr(own, "way_back", ""),
                "hidden_percent": f"{CHOSEN_HIDING.hidden_area(area).mean() * 100:.2f}",
            }
        )
        if len(rows) % 100 == 0:
            print(f"{sys.argv[1]}: {len(rows)} pictures", flush=True)
    with open(out_file, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
