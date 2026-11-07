"""F-23, second fix, option 1 (Abdullah, 2026-10-30: "test with 1"): follow the pair again from the fitted motion.

Each pair: seed the follower from the motion's guess (seeded.py, no shrunk levels), fit, and if the fit moved the
step by more than SETTLED_M, seed again from the fit and follow the same pair again, up to MAX_ROUNDS. The last
followed corners are then tested against the guess and handed to our own motion exactly as before; only where the
follower looks changes. Changes nothing in src/.
Run in the container: SEEDED_LEVELS=0 PYTHONPATH=~/src:. python3 refollow.py <end s>
"""

import sys
from collections import Counter

import cv2
import numpy as np

import motion_gate.camera_motion as camera_motion
import motion_gate.point_test as point_test
import ours.own_motion
from motion_gate.camera_motion import PairMotion, fitted_motion
from motion_gate.point_test import no_points, tested_motions
from seeded import landing_px, seeded_followed

ours.own_motion.fitted_motion = camera_motion.fitted_motion
MAX_ROUNDS = 4
SETTLED_M = 0.01
ROUNDS = []


def refollowed_point_motions(rig, detector, pair, first, second):
    corners = detector.detect(first.left)
    if not corners:
        return no_points()
    corners_px = cv2.KeyPoint_convert(corners).astype(np.float32)
    seed = pair.first_to_second
    for round_number in range(1, MAX_ROUNDS + 1):
        seed_pair = PairMotion(seed, pair.shift_covariance, pair.turn_covariance)
        first_px, second_px = seeded_followed(
            first.left, second.left, corners_px, landing_px(rig, seed_pair, first.disparity_px, corners_px)
        )
        result = fitted_motion(tested_motions(rig, seed_pair, first, second, first_px, second_px), seed)
        if result is None:
            break
        moved_m = np.linalg.norm(result[0][:3, 3] - seed[:3, 3])
        seed = result[0]
        if moved_m < SETTLED_M:
            break
    ROUNDS.append(round_number)
    return tested_motions(rig, pair, first, second, first_px, second_px)


def main():
    import own_motion_pairs

    point_test.point_motions = refollowed_point_motions
    end_s = sys.argv[1]
    sys.argv = ["own_motion_pairs.py", end_s, "refollow_own"]
    own_motion_pairs.main()
    print(f"rounds per pair: {sorted(Counter(ROUNDS).items())}")


if __name__ == "__main__":
    main()
