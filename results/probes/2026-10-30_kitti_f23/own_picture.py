"""F-23: the test on one picture pair, driven by our own motion, frozen or with the three fixes of 2026-10-30.

Runs our own motion from the start of drive 01 to the asked moment and draws, on the second picture of that pair,
each tested corner: red if the test calls it moving, cyan if still. Changes nothing in src/.
Run in the container: SEEDED_LEVELS=0 PYTHONPATH=~/src:. python3 own_picture.py <seconds> frozen|fixed
"""

import sys

import cv2
import numpy as np

import motion_gate.point_test as point_test
from corners import corner_detector
from motion_gate.camera_motion import FIT_CONFIDENCE, TrueMotion, imu_rows, true_path
from motion_gate.point_test import tested_pairs
from motion_gate.stereo import stereo_rig
from ours.own_motion import OwnMotion
from own_motion_pairs import RECORDING, SETTINGS
from recording import NANOSECONDS_PER_SECOND
from refollow import refollowed_point_motions
from start_in_motion import StartInMotion


def main():
    at_s, version = float(sys.argv[1]), sys.argv[2]
    rig = stereo_rig(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    if version == "fixed":
        point_test.point_motions = refollowed_point_motions
        motion = StartInMotion(imu, rig, stamps[0])
    else:
        motion = OwnMotion(imu, rig, stamps[0])
    stamps = [stamp for stamp in stamps if (stamp - stamps[0]) / NANOSECONDS_PER_SECOND <= at_s + 0.05]
    for first, second, pair, motions in tested_pairs(rig, corner_detector(SETTINGS), motion, RECORDING, stamps):
        pass
    true_m = np.linalg.norm(truth.first_to_second(first.stamp_ns, second.stamp_ns)[:3, 3])
    flagged = motions.flagged(FIT_CONFIDENCE)
    picture = cv2.cvtColor(second.left, cv2.COLOR_GRAY2BGR)
    for at, moving in zip(motions.second_px[motions.tested], flagged[motions.tested]):
        cv2.circle(picture, tuple(np.rint(at).astype(int)), 3, (0, 0, 255) if moving else (255, 255, 0), -1)
    caption = (
        f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:.2f} s, our own motion {version}: says "
        f"{np.linalg.norm(pair.first_to_second[:3, 3]):.2f} m, true {true_m:.2f} m. Red: called moving "
        f"({flagged.sum()} of {motions.tested.sum()}); cyan: still"
    )
    cv2.rectangle(picture, (0, 0), (picture.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(picture, caption, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    out = f"own_{version}_{at_s:06.2f}s.jpg"
    cv2.imwrite(out, picture)
    print(f"{out}: {caption}")


if __name__ == "__main__":
    main()
