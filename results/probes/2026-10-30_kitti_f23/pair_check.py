"""F-23: on one KITTI pair, is a corner followed to the wrong place, or is its depth wrong?

With the true motion, moves each corner's first 3D position into the second picture and compares it with what our
code measured there: the followed pixel and the depth at it. By distance band. Changes nothing in src/.
Run in the container: PYTHONPATH=~/src:. python3 pair_check.py <seconds>
"""

import sys

import numpy as np

from corners import corner_detector
from fit_inside import BANDS_M
from motion_gate.camera_motion import FIT_CONFIDENCE, TrueMotion, imu_rows, true_path
from motion_gate.point_test import point_motions
from motion_gate.stereo import stereo_frame, stereo_rig
from own_motion_pairs import RECORDING, SETTINGS
from recording import NANOSECONDS_PER_SECOND


def main():
    at_s = float(sys.argv[1])
    rig = stereo_rig(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    index = int(np.argmin([abs((stamp - stamps[0]) / NANOSECONDS_PER_SECOND - at_s) for stamp in stamps]))
    first, second = stereo_frame(rig, RECORDING, stamps[index - 1]), stereo_frame(rig, RECORDING, stamps[index])
    pair = truth.pair_motion(first.stamp_ns, second.stamp_ns)
    motions = point_motions(rig, corner_detector(SETTINGS), pair, first, second)
    turn, shift = pair.first_to_second[:3, :3], pair.first_to_second[:3, 3]
    print(f"pair ending {at_s:.2f} s, true step {np.linalg.norm(shift):.3f} m, focal {rig.focal_x_px:.1f} px, baseline {rig.baseline_m:.4f} m")

    expected = motions.first_position_m @ turn.T + shift
    expected_px = np.stack(
        [
            rig.focal_x_px * expected[:, 0] / expected[:, 2] + rig.centre_x_px,
            rig.focal_y_px * expected[:, 1] / expected[:, 2] + rig.centre_y_px,
        ],
        axis=1,
    )
    follow_error_px = np.linalg.norm(motions.second_px - expected_px, axis=1)
    focal_baseline = rig.focal_x_px * rig.baseline_m
    expected_disparity = focal_baseline / expected[:, 2]
    measured_disparity = focal_baseline / motions.second_position_m[:, 2]
    flagged = motions.flagged(FIT_CONFIDENCE)
    for near_m, far_m in BANDS_M:
        band = motions.tested & (motions.first_position_m[:, 2] >= near_m) & (motions.first_position_m[:, 2] < far_m)
        if not band.sum():
            continue
        print(
            f"  {near_m:>3} to {far_m:>4} m: {band.sum():>4} corners; followed off by {np.median(follow_error_px[band]):5.2f} px "
            f"(median), over 3 px: {(follow_error_px[band] > 3).sum():>3}; disparity measured minus expected "
            f"{np.median(measured_disparity[band] - expected_disparity[band]):+6.2f} px; depth measured minus expected "
            f"{np.median(motions.second_position_m[band, 2] - expected[band, 2]):+6.2f} m; flagged with the true motion "
            f"{flagged[band].sum()}"
        )


if __name__ == "__main__":
    main()
