"""F-22: does the seeded follower lose corners on moving cars? VIODE has the answer key.

Runs src/point_test_score.py's score_recording with the true motion on VIODE flights, with three followers: the
repo's (plain), seeded with no shrunk levels (seeded), and seeded with the repo's follower for the corners the seeded
one loses (hybrid). Prints, per distance band, the moving-car points tested and caught, and still points flagged.
Changes nothing in src/; writes nothing under results/point_test_score/.
Run in the container: SEEDED_LEVELS=0 PYTHONPATH=~/src:. python3 viode_check.py <recording...>
"""

import sys

import cv2
import numpy as np

import motion_gate.point_test as point_test
from baseline_viode import CASES
from experiment import selected_cases
from motion_gate.point_test import followed, no_points, tested_motions
from point_test_score import score_recording
from seeded import landing_px, seeded_followed, seeded_point_motions

PLAIN = point_test.point_motions


def hybrid_point_motions(rig, detector, pair, first, second):
    corners = detector.detect(first.left)
    if not corners:
        return no_points()
    corners_px = cv2.KeyPoint_convert(corners).astype(np.float32)
    seeded_first, seeded_second = seeded_followed(
        first.left, second.left, corners_px, landing_px(rig, pair, first.disparity_px, corners_px)
    )
    found = {tuple(at) for at in seeded_first.tolist()}
    plain_second, plain_kept = followed(first.left, second.left, corners_px)
    lost = plain_kept & np.array([tuple(at) not in found for at in corners_px.tolist()])
    first_px = np.concatenate([seeded_first, corners_px[lost]])
    second_px = np.concatenate([seeded_second, plain_second[lost]])
    return tested_motions(rig, pair, first, second, first_px, second_px)


FOLLOWERS = {"plain": PLAIN, "seeded": seeded_point_motions, "hybrid": hybrid_point_motions}


def main():
    for case in selected_cases(CASES, sys.argv[1:]):
        for name, follow in FOLLOWERS.items():
            point_test.point_motions = follow
            _, summary, _ = score_recording(case, "true")
            for row in summary:
                if row["band"] in ("under_5m", "5_to_10m", "10_to_20m", "all"):
                    caught = round(float(row["recall_99"] or 0) * row["moving"])
                    print(
                        f"{case.recording.name} {name:>6} {row['band']:>10}: points {row['points']:>6}, on moving cars "
                        f"{row['moving']:>5}, caught {caught:>5} (recall {row['recall_99']}), still flagged "
                        f"{row['false_alarm_percent_99']} per 100",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
