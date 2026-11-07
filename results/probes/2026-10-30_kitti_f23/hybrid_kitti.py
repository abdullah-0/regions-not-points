"""F-22 and F-23 on KITTI with the hybrid follower (viode_check.py): seeded, and the repo's follower for lost corners.

pairs <seconds...>: true motion, corners called moving per pair with the plain, seeded and hybrid followers, and a
picture of the hybrid at each moment. own <end s>: our own motion with following again, the start gravity set again,
and the hybrid for the corners handed to the test; pair table in hybrid_own/. Changes nothing in src/.
Run in the container: SEEDED_LEVELS=0 PYTHONPATH=~/src:. python3 hybrid_kitti.py pairs|own ...
"""

import sys
from collections import Counter

import cv2
import numpy as np

import motion_gate.point_test as point_test
import own_motion_pairs
import refollow
from corners import corner_detector
from motion_gate.camera_motion import FIT_CONFIDENCE, PairMotion, TrueMotion, fitted_motion, imu_rows, true_path
from motion_gate.point_test import followed, no_points, tested_motions
from motion_gate.stereo import stereo_frame, stereo_rig
from own_motion_pairs import RECORDING, SETTINGS
from recording import NANOSECONDS_PER_SECOND
from seeded import draw, band_lines, landing_px, seeded_followed, seeded_point_motions
from start_in_motion import StartInMotion
from viode_check import PLAIN, hybrid_point_motions


def hybrid_followed(rig, first, second, corners_px, seed_pair):
    seeded_first, seeded_second = seeded_followed(
        first.left, second.left, corners_px, landing_px(rig, seed_pair, first.disparity_px, corners_px)
    )
    found = {tuple(at) for at in seeded_first.tolist()}
    plain_second, plain_kept = followed(first.left, second.left, corners_px)
    lost = plain_kept & np.array([tuple(at) not in found for at in corners_px.tolist()])
    return np.concatenate([seeded_first, corners_px[lost]]), np.concatenate([seeded_second, plain_second[lost]])


def refollowed_hybrid_point_motions(rig, detector, pair, first, second):
    corners = detector.detect(first.left)
    if not corners:
        return no_points()
    corners_px = cv2.KeyPoint_convert(corners).astype(np.float32)
    seed = pair.first_to_second
    for round_number in range(1, refollow.MAX_ROUNDS + 1):
        seed_pair = PairMotion(seed, pair.shift_covariance, pair.turn_covariance)
        first_px, second_px = seeded_followed(
            first.left, second.left, corners_px, landing_px(rig, seed_pair, first.disparity_px, corners_px)
        )
        result = fitted_motion(tested_motions(rig, seed_pair, first, second, first_px, second_px), seed)
        if result is None:
            break
        moved_m = np.linalg.norm(result[0][:3, 3] - seed[:3, 3])
        seed = result[0]
        if moved_m < refollow.SETTLED_M:
            break
    refollow.ROUNDS.append(round_number)
    first_px, second_px = hybrid_followed(rig, first, second, corners_px, PairMotion(seed, pair.shift_covariance, pair.turn_covariance))
    return tested_motions(rig, pair, first, second, first_px, second_px)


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
        counts = []
        for name, follow in (("plain", PLAIN), ("seeded", seeded_point_motions), ("hybrid", hybrid_point_motions)):
            motions = follow(rig, detector, pair, first, second)
            counts.append(f"{name} {motions.flagged(FIT_CONFIDENCE).sum()} of {motions.tested.sum()}")
            if name == "hybrid":
                lines, expected_px = band_lines(rig, pair, motions)
                draw(rig, pair, motions, expected_px, "hybrid", at_s, second)
        print(f"{at_s:6.2f} s, called moving with the true motion: " + "; ".join(counts))
        for line in lines:
            print(f"    hybrid {line}")


def check_own(end_s):
    point_test.point_motions = refollowed_hybrid_point_motions
    own_motion_pairs.OwnMotion = StartInMotion
    sys.argv = ["own_motion_pairs.py", str(end_s), "hybrid_own"]
    own_motion_pairs.main()
    print(f"rounds per pair: {sorted(Counter(refollow.ROUNDS).items())}")


if __name__ == "__main__":
    if sys.argv[1] == "pairs":
        check_pairs([float(at) for at in sys.argv[2:]])
    else:
        check_own(float(sys.argv[2]))
