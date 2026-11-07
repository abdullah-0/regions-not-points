"""F-23: why the first fit on KITTI drive 01 says 0.587 m when the car moved 1.000 m.

Wraps the fit our own motion calls and prints, for the first pairs: what each group of corners says on its own, the
fit before and after pruning, and the fused result. Changes nothing in src/.
Run in the container: PYTHONPATH=~/src:. python3 fit_inside.py <end s>
"""

import sys

import numpy as np

import ours.own_motion
from corners import corner_detector
from motion_gate.camera_motion import FIT_CONFIDENCE, TrueMotion, fitted_motion, imu_rows, true_path, with_turn_prior
from motion_gate.point_test import tested_pairs
from motion_gate.stereo import stereo_rig
from own_motion_pairs import RECORDING, SETTINGS
from ours.own_motion import OwnMotion
from recording import NANOSECONDS_PER_SECOND

BANDS_M = ((0, 10), (10, 20), (20, 40), (40, 1000))


def forward_m(motions, chosen):
    return float(np.median(motions.first_position_m[chosen, 2] - motions.second_position_m[chosen, 2]))


def watched_fit(motions, guess):
    kept = motions.tested & ~motions.flagged(FIT_CONFIDENCE)
    print(f"    guess {np.linalg.norm(guess[:3, 3]):.3f} m; kept {kept.sum()} of {motions.tested.sum()} tested")
    for near_m, far_m in BANDS_M:
        band = kept & (motions.first_position_m[:, 2] >= near_m) & (motions.first_position_m[:, 2] < far_m)
        if band.sum():
            print(f"      {near_m:>3} to {far_m:>4} m: {band.sum():>4} corners, median forward move {forward_m(motions, band):.3f} m")
    result = fitted_motion(motions, guess)
    if result is not None:
        fitted, covariance = result
        print(
            f"    fit {np.linalg.norm(fitted[:3, 3]):.3f} m, shift sigma "
            f"{np.sqrt(np.trace(covariance[3:, 3:]) / 3) * 100:.2f} cm"
        )
        fused, _ = with_turn_prior(guess, fitted, covariance, 1e-6)
        print(f"    fused with the IMU's turn: {np.linalg.norm(fused[:3, 3]):.3f} m")
    return result


ours.own_motion.fitted_motion = watched_fit


def main():
    end_s = float(sys.argv[1])
    rig = stereo_rig(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    motion = OwnMotion(imu, rig, stamps[0])
    stamps = [stamp for stamp in stamps if (stamp - stamps[0]) / NANOSECONDS_PER_SECOND <= end_s]
    for first, second, _, _ in tested_pairs(rig, corner_detector(SETTINGS), motion, RECORDING, stamps):
        true_step = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        print(
            f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:5.2f} s: true {np.linalg.norm(true_step[:3, 3]):.3f} m "
            f"(forward {-true_step[2, 3]:.3f} m); refreshed {motion.refreshed}"
        )


if __name__ == "__main__":
    main()
