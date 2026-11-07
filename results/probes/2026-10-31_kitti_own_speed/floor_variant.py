"""Would honest fit uncertainty keep our own motion right, and the bridge's masks near the true motion's 13 percent?

Sets the fit's shift floor (FIT_SHIFT_FLOOR_M, 5 mm in src) to the given value in this process only, then makes our
masks exactly as src/region_gate.py's area_masks does with --test window --motion own, from the drive's start to the
end second. Records per pair our own motion's speed against the true speed, its claimed uncertainty, refusals, and per
picture inside the bridge stretch the hidden share after the 15 px growth. With 0.005 it should give S5's masks.
Changes nothing in src/.
Run in the container: PYTHONPATH=~/src python3 floor_variant.py <floor m> <end s> <bridge start s> <out csv>
"""

import csv
import sys
from pathlib import Path

import numpy as np

import motion_gate.camera_motion as camera_motion
from corners import corner_detector
from experiment import DATASETS
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.point_test import point_motions
from motion_gate.stereo import stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.regions import moving_area
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND, Recording

RECORDING = Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01")
SETTINGS = Path.home() / "src" / "settings" / "kitti_2011_10_03_stereo.yaml"


def main():
    camera_motion.FIT_SHIFT_FLOOR_M = float(sys.argv[1])
    end_s, bridge_s, out_file = float(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    rows_imu = imu_rows(RECORDING)
    covers = lambda stamp: truth.covers(stamp) and rows_imu.covers(stamp)  # noqa: E731
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if (stamp - RECORDING.image_timestamps_ns()[0]) / NANOSECONDS_PER_SECOND <= end_s]
    start_ns = stamps[0]
    motion, rows = None, []
    for frames in stereo_windows(rig, RECORDING, stamps, WINDOW_PICTURES, covers):
        first, second = frames[-2], frames[-1]
        if motion is None:
            motion = chained_own_motion(rows_imu, rig, detector, frames)
        # As area_masks: our own motion steps through this pair with the 1-pair test, then the 5-picture test makes the mask.
        pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
        motions = point_motions(rig, detector, pair, first, second, motion.refit)
        motion.after_test(motions, first, second)
        own = motion.motion
        true_step = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        duration_s = (second.stamp_ns - first.stamp_ns) / NANOSECONDS_PER_SECOND
        time_s = (second.stamp_ns - start_ns) / NANOSECONDS_PER_SECOND
        row = {
            "time_s": f"{time_s:.2f}",
            "own_speed_m_s": f"{np.linalg.norm(own.speed_and_gravity[:3]):.2f}",
            "true_speed_m_s": f"{np.linalg.norm(true_step[:3, 3]) / duration_s:.2f}",
            "step_error_cm": f"{np.linalg.norm(pair.first_to_second[:3, 3] - true_step[:3, 3]) * 100:.1f}",
            "speed_sigma_m_s": f"{np.sqrt(np.trace(own.state_covariance[:3, :3]) / 3):.3f}",
            "refreshed": int(own.refreshed),
            "refused_in_row": own.refused_in_row,
            "hidden_percent": "",
        }
        if time_s >= bridge_s:
            area = moving_area(second, window_motions(rig, detector, motion, frames))
            row["hidden_percent"] = f"{CHOSEN_HIDING.hidden_area(area).mean() * 100:.2f}"
        rows.append(row)
        if len(rows) % 50 == 0:
            print(f"floor {sys.argv[1]} m: {time_s:.1f} s", flush=True)
    with open(out_file, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
