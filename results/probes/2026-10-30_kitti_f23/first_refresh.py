"""F-23: inside the first refreshes of our own motion on KITTI drive 01.

Wraps OwnMotion.refresh_speed to print what the fit measured, the guess, and how the speed and its uncertainty moved.
Changes nothing in src/.
Run in the container: PYTHONPATH=~/src python3 first_refresh.py <end s>
"""

import sys

import numpy as np

from corners import corner_detector
from motion_gate.camera_motion import TrueMotion, imu_rows, shift_jacobian, true_path
from motion_gate.point_test import tested_pairs
from motion_gate.stereo import stereo_rig
from own_motion_pairs import RECORDING, SETTINGS
from ours.own_motion import OwnMotion
from recording import NANOSECONDS_PER_SECOND


class WatchedMotion(OwnMotion):
    def refresh_speed(self, moved, fused, fused_covariance):
        second_in_first = self.second_in_first_body(fused)
        jacobian = shift_jacobian(moved.duration_s)
        predicted = jacobian @ self.speed_and_gravity + moved.shift_m
        speed_before = np.linalg.norm(self.speed_and_gravity[:3])
        sigma_before = np.sqrt(np.trace(self.state_covariance[:3, :3]) / 3)
        refreshed = super().refresh_speed(moved, fused, fused_covariance)
        print(
            f"    fit says {np.linalg.norm(second_in_first[:3, 3]):.3f} m (shift sigma "
            f"{np.sqrt(np.trace(fused_covariance[3:, 3:]) / 3) * 100:.1f} cm), guess {np.linalg.norm(predicted):.3f} m; "
            f"{'taken' if refreshed else 'refused'}: speed {speed_before:.2f} -> "
            f"{np.linalg.norm(self.speed_and_gravity[:3]):.2f} m/s, sigma {sigma_before:.2f} -> "
            f"{np.sqrt(np.trace(self.state_covariance[:3, :3]) / 3):.2f}"
        )
        return refreshed


def main():
    end_s = float(sys.argv[1])
    rig = stereo_rig(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    motion = WatchedMotion(imu, rig, stamps[0])
    stamps = [stamp for stamp in stamps if (stamp - stamps[0]) / NANOSECONDS_PER_SECOND <= end_s]
    for first, second, pair, motions in tested_pairs(rig, corner_detector(SETTINGS), motion, RECORDING, stamps):
        true_m = np.linalg.norm(truth.first_to_second(first.stamp_ns, second.stamp_ns)[:3, 3])
        kept = motions.tested & ~motions.flagged(99)
        near = motions.tested & (motions.first_position_m[:, 2] < 20)
        print(
            f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:5.2f} s: true {true_m:.3f} m; "
            f"corners tested {motions.tested.sum()}, kept for the fit {kept.sum()}, nearer than 20 m {near.sum()} "
            f"of which kept {(near & kept).sum()}"
        )


if __name__ == "__main__":
    main()
