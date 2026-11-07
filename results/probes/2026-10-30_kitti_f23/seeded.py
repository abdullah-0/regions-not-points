"""F-22 and F-23, option 1 (Abdullah, 2026-10-30): the follower starts each corner's search where the motion puts it.

The landing spot comes from the corner's depth in the first picture and the pair's motion; a corner with no depth
gets the turn alone. The search back starts at the corner itself. Changes nothing in src/: point_motions is replaced
in this process only.
Run in the container: PYTHONPATH=~/src:. python3 seeded.py pairs <seconds...>   (true motion, both followers)
                      PYTHONPATH=~/src:. python3 seeded.py own <end s>          (our own motion, seeded follower)
"""

import os
import sys

import cv2
import numpy as np

import motion_gate.point_test as point_test
from corners import corner_detector
from fit_inside import BANDS_M
from motion_gate.camera_motion import FIT_CONFIDENCE, TrueMotion, imu_rows, true_path
from motion_gate.point_test import (
    ROUND_TRIP_LIMIT_PX,
    TRACKING_LEVELS,
    TRACKING_WINDOW_PX,
    inside,
    no_points,
    tested_motions,
)
from motion_gate.stereo import stereo_frame, stereo_rig
from own_motion_pairs import RECORDING, SETTINGS
from recording import NANOSECONDS_PER_SECOND

UNSEEDED_POINT_MOTIONS = point_test.point_motions
SEEDED_LEVELS = int(os.environ.get("SEEDED_LEVELS", TRACKING_LEVELS))


def landing_px(rig, pair, disparity_px, corners_px):
    columns, rows = np.rint(corners_px).astype(int).T
    disparity = disparity_px[rows, columns].astype(float)
    rays = np.column_stack(
        [
            (corners_px[:, 0] - rig.centre_x_px) / rig.focal_x_px,
            (corners_px[:, 1] - rig.centre_y_px) / rig.focal_y_px,
            np.ones(len(corners_px)),
        ]
    )
    turn, shift = pair.first_to_second[:3, :3], pair.first_to_second[:3, 3]
    with_depth = disparity > 0
    moved = rays @ turn.T
    moved[with_depth] = (rays[with_depth] * (rig.focal_x_px * rig.baseline_m / disparity[with_depth])[:, None]) @ turn.T + shift
    return np.column_stack(
        [
            rig.focal_x_px * moved[:, 0] / moved[:, 2] + rig.centre_x_px,
            rig.focal_y_px * moved[:, 1] / moved[:, 2] + rig.centre_y_px,
        ]
    ).astype(np.float32)


def seeded_followed(first, second, corners_px, seed_px):
    window = (TRACKING_WINDOW_PX, TRACKING_WINDOW_PX)
    forward, found, _ = cv2.calcOpticalFlowPyrLK(
        first, second, corners_px, seed_px.copy(), winSize=window, maxLevel=SEEDED_LEVELS, flags=cv2.OPTFLOW_USE_INITIAL_FLOW
    )
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(
        second, first, forward, corners_px.copy(), winSize=window, maxLevel=SEEDED_LEVELS, flags=cv2.OPTFLOW_USE_INITIAL_FLOW
    )
    round_trip_px = np.linalg.norm(back - corners_px, axis=1)
    kept = (
        (found[:, 0] == 1) & (found_back[:, 0] == 1) & (round_trip_px < ROUND_TRIP_LIMIT_PX) & inside(forward, second)
        & inside(seed_px, second)
    )
    return corners_px[kept], forward[kept]


def seeded_point_motions(rig, detector, pair, first, second):
    corners = detector.detect(first.left)
    if not corners:
        return no_points()
    corners_px = cv2.KeyPoint_convert(corners).astype(np.float32)
    seed_px = landing_px(rig, pair, first.disparity_px, corners_px)
    first_px, second_px = seeded_followed(first.left, second.left, corners_px, seed_px)
    return tested_motions(rig, pair, first, second, first_px, second_px)


def band_lines(rig, pair, motions):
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
    off_px = np.linalg.norm(motions.second_px - expected_px, axis=1)
    flagged = motions.flagged(FIT_CONFIDENCE)
    lines = []
    for near_m, far_m in BANDS_M:
        band = motions.tested & (motions.first_position_m[:, 2] >= near_m) & (motions.first_position_m[:, 2] < far_m)
        if band.sum():
            lines.append(
                f"{near_m:>3} to {far_m:>4} m: {band.sum():>4} corners, off {np.median(off_px[band]):6.2f} px, "
                f"flagged {flagged[band].sum():>4}"
            )
    return lines, expected_px


def draw(rig, pair, motions, expected_px, label, at_s, second):
    picture = cv2.cvtColor(second.left, cv2.COLOR_GRAY2BGR)
    near = motions.tested & (motions.first_position_m[:, 2] < 20)
    flagged = motions.flagged(FIT_CONFIDENCE)
    for found, should, moving in zip(motions.second_px[near], expected_px[near], flagged[near]):
        found, should = tuple(np.rint(found).astype(int)), tuple(np.rint(should).astype(int))
        cv2.line(picture, found, should, (0, 230, 255), 1)
        cv2.circle(picture, should, 3, (0, 200, 0), -1)
        cv2.circle(picture, found, 3, (0, 0, 255) if moving else (255, 255, 0), -1)
    caption = (
        f"{at_s:.2f} s, {label} follower, true motion. Nearer than 20 m: green where the true motion puts it; "
        f"followed to red (called moving) or cyan (still)"
    )
    cv2.rectangle(picture, (0, 0), (picture.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(picture, caption, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(f"seeded_{label}_{at_s:06.2f}s.jpg", picture)


def check_pairs(times_s):
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    for at_s in times_s:
        index = int(np.argmin([abs((stamp - stamps[0]) / NANOSECONDS_PER_SECOND - at_s) for stamp in stamps]))
        first, second = stereo_frame(rig, RECORDING, stamps[index - 1]), stereo_frame(rig, RECORDING, stamps[index])
        pair = truth.pair_motion(first.stamp_ns, second.stamp_ns)
        print(f"pair ending {at_s:.2f} s, true step {np.linalg.norm(pair.first_to_second[:3, 3]):.2f} m")
        for label, follow in (("plain", UNSEEDED_POINT_MOTIONS), (f"seeded{SEEDED_LEVELS}", seeded_point_motions)):
            motions = follow(rig, detector, pair, first, second)
            lines, expected_px = band_lines(rig, pair, motions)
            print(f"  {label}: tested {motions.tested.sum()}, flagged {motions.flagged(FIT_CONFIDENCE).sum()}")
            for line in lines:
                print(f"    {line}")
            draw(rig, pair, motions, expected_px, label, at_s, second)


def check_own(end_s):
    import own_motion_pairs

    point_test.point_motions = seeded_point_motions
    sys.argv = ["own_motion_pairs.py", str(end_s), "seeded_own"]
    own_motion_pairs.main()


if __name__ == "__main__":
    if sys.argv[1] == "pairs":
        check_pairs([float(at) for at in sys.argv[2:]])
    else:
        check_own(float(sys.argv[2]))
