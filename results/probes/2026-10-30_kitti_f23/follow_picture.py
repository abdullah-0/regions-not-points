"""F-22 and F-23: where each corner was followed to, against where the true motion puts it, on one KITTI pair.

Draws on the second left picture: for corners nearer than 20 m, a green dot where the true motion puts the corner, a
red dot where our follower found it, and a yellow line between. Far corners are small blue dots. Also prints how
often a far corner's disparity is the same in both pictures. Changes nothing in src/.
Run in the container: PYTHONPATH=~/src:. python3 follow_picture.py <seconds>
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from corners import corner_detector
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.point_test import DISPARITY_SIGMA_PX, point_motions
from motion_gate.stereo import stereo_frame, stereo_rig
from own_motion_pairs import RECORDING, SETTINGS
from recording import NANOSECONDS_PER_SECOND

NEAR_M = 20.0
FAR_M = 40.0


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
    expected = motions.first_position_m @ turn.T + shift
    with np.errstate(invalid="ignore", divide="ignore"):
        expected_px = np.stack(
            [
                rig.focal_x_px * expected[:, 0] / expected[:, 2] + rig.centre_x_px,
                rig.focal_y_px * expected[:, 1] / expected[:, 2] + rig.centre_y_px,
            ],
            axis=1,
        )

    picture = cv2.cvtColor(second.left, cv2.COLOR_GRAY2BGR)
    depth_m = motions.first_position_m[:, 2]
    near = motions.tested & (depth_m < NEAR_M)
    far = motions.tested & (depth_m >= FAR_M)
    for at in motions.second_px[far]:
        cv2.circle(picture, tuple(np.rint(at).astype(int)), 2, (255, 150, 0), -1)
    for found, should in zip(motions.second_px[near], expected_px[near]):
        found, should = tuple(np.rint(found).astype(int)), tuple(np.rint(should).astype(int))
        cv2.line(picture, found, should, (0, 230, 255), 1)
        cv2.circle(picture, should, 3, (0, 200, 0), -1)
        cv2.circle(picture, found, 3, (0, 0, 255), -1)
    caption = (
        f"{at_s:.2f} s, true step {np.linalg.norm(shift):.2f} m. Nearer than {NEAR_M:.0f} m: green where the true motion "
        f"puts it, red where it was followed. Blue: corners beyond {FAR_M:.0f} m"
    )
    cv2.rectangle(picture, (0, 0), (picture.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(picture, caption, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    out = Path(f"follow_{at_s:06.2f}s.jpg")
    cv2.imwrite(str(out), picture)

    focal_baseline = rig.focal_x_px * rig.baseline_m
    first_disparity = focal_baseline / motions.first_position_m[far, 2]
    second_disparity = focal_baseline / motions.second_position_m[far, 2]
    expected_change = focal_baseline / expected[far, 2] - first_disparity
    print(
        f"{out}: {near.sum()} near corners drawn. Far corners: {far.sum()}, disparity the same in both pictures for "
        f"{np.mean(np.isclose(first_disparity, second_disparity)):.0%}; expected change median "
        f"{np.median(expected_change):.3f} px; noise assumed {DISPARITY_SIGMA_PX} px; distinct disparity steps seen "
        f"{np.min(np.diff(np.unique(np.round(second_disparity, 4)))):.4f} px"
    )


if __name__ == "__main__":
    main()
