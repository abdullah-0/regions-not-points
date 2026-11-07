"""F-22: the hybrid follower, with the repo's follower used only within its reach.

Seeded first (no shrunk levels). For a corner the seeded search loses, the repo's follower is used only if a still
point would land within FALLBACK_REACH_PX of where it started; farther, the corner is dropped, since the repo's
follower cannot reach a still landing spot that far and lands on a look-alike (a rail post, a dash). Corners on cars
that move with us move little, so they keep the fallback. Changes nothing in src/.
Run in the container: SEEDED_LEVELS=0 PYTHONPATH=~/src:. python3 reach_hybrid.py kitti <seconds...> | viode <recording...> | own <end s>
own: our own motion with following again, the start gravity set again, and this follower for the corners handed to
the test; pair table in reach_hybrid_own/.
"""

import os
import sys
from collections import Counter

import cv2
import numpy as np

import motion_gate.point_test as point_test
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import FIT_CONFIDENCE, TrueMotion, imu_rows, true_path
from motion_gate.point_test import followed, no_points, tested_motions
from motion_gate.stereo import stereo_frame, stereo_rig
from own_motion_pairs import RECORDING, SETTINGS
from point_test_score import score_recording
from recording import NANOSECONDS_PER_SECOND
from seeded import band_lines, draw, landing_px, seeded_followed

FALLBACK_REACH_PX = float(os.environ.get("FALLBACK_REACH_PX", 30))


def reach_hybrid_followed(rig, first, second, corners_px, pair):
    seed_px = landing_px(rig, pair, first.disparity_px, corners_px)
    seeded_first, seeded_second = seeded_followed(first.left, second.left, corners_px, seed_px)
    found = {tuple(at) for at in seeded_first.tolist()}
    plain_second, plain_kept = followed(first.left, second.left, corners_px)
    within_reach = np.linalg.norm(seed_px - corners_px, axis=1) <= FALLBACK_REACH_PX
    lost = plain_kept & within_reach & np.array([tuple(at) not in found for at in corners_px.tolist()])
    return np.concatenate([seeded_first, corners_px[lost]]), np.concatenate([seeded_second, plain_second[lost]])


def reach_hybrid_point_motions(rig, detector, pair, first, second):
    corners = detector.detect(first.left)
    if not corners:
        return no_points()
    corners_px = cv2.KeyPoint_convert(corners).astype(np.float32)
    first_px, second_px = reach_hybrid_followed(rig, first, second, corners_px, pair)
    return tested_motions(rig, pair, first, second, first_px, second_px)


def check_kitti(times_s):
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    for at_s in times_s:
        index = int(np.argmin([abs((stamp - stamps[0]) / NANOSECONDS_PER_SECOND - at_s) for stamp in stamps]))
        first, second = stereo_frame(rig, RECORDING, stamps[index - 1]), stereo_frame(rig, RECORDING, stamps[index])
        pair = truth.pair_motion(first.stamp_ns, second.stamp_ns)
        motions = reach_hybrid_point_motions(rig, detector, pair, first, second)
        lines, expected_px = band_lines(rig, pair, motions)
        draw(rig, pair, motions, expected_px, f"reach{FALLBACK_REACH_PX:.0f}", at_s, second)
        print(f"{at_s:6.2f} s, reach {FALLBACK_REACH_PX:.0f} px, true motion: called moving {motions.flagged(FIT_CONFIDENCE).sum()} of {motions.tested.sum()}")
        for line in lines:
            print(f"    {line}")


def check_viode(names):
    point_test.point_motions = reach_hybrid_point_motions
    for case in selected_cases(CASES, names):
        _, summary, _ = score_recording(case, "true")
        for row in summary:
            if row["band"] in ("under_5m", "5_to_10m", "10_to_20m", "all"):
                caught = round(float(row["recall_99"] or 0) * row["moving"])
                print(
                    f"{case.recording.name} reach{FALLBACK_REACH_PX:.0f} {row['band']:>10}: points {row['points']:>6}, on moving "
                    f"cars {row['moving']:>5}, caught {caught:>5} (recall {row['recall_99']}), still flagged "
                    f"{row['false_alarm_percent_99']} per 100",
                    flush=True,
                )


def check_own(end_s):
    import hybrid_kitti

    hybrid_kitti.hybrid_followed = reach_hybrid_followed
    point_test.point_motions = hybrid_kitti.refollowed_hybrid_point_motions
    hybrid_kitti.own_motion_pairs.OwnMotion = hybrid_kitti.StartInMotion
    sys.argv = ["own_motion_pairs.py", str(end_s), "reach_hybrid_own"]
    hybrid_kitti.own_motion_pairs.main()
    print(f"rounds per pair: {sorted(Counter(hybrid_kitti.refollow.ROUNDS).items())}")


if __name__ == "__main__":
    if sys.argv[1] == "kitti":
        check_kitti([float(at) for at in sys.argv[2:]])
    elif sys.argv[1] == "viode":
        check_viode(sys.argv[2:])
    else:
        check_own(float(sys.argv[2]))
