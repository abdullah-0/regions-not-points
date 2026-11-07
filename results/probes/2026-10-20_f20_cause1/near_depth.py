"""F-20 cause 1 probe: how trustworthy the distance is under each corner our 5-picture test calls moving.

Mirrors src/region_score.py --motion own (same motion, same test, same region step), changes nothing in src/.
Writes one row per tested corner and one row per picture, so a rule for an untrusted distance can be judged on
EuRoC (every call is still world) and on VIODE (calls on cars are right).
Run in the container: PYTHONPATH=~/src python3 near_depth.py <recording> <from s> <to s> <out folder>
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases, write_table
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.labels import moving_labels
from motion_gate.point_test import GATE_CONFIDENCE, point_motions
from motion_gate.stereo import DISPARITY_RANGE_PX, LEFT_CAMERA, stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.regions import NO_PIECE, region_decision
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND

STILL_SCENE = "euroc_mh_01_easy"
AROUND_PX = 20


def at(values, points_px):
    columns, rows = np.rint(points_px).astype(int).T
    return values[rows, columns]


def depth_around(disparity_px, points_px):
    with_depth = (disparity_px > 0).astype(np.float32)
    height, width = with_depth.shape
    shares = []
    for column, row in np.rint(points_px).astype(int):
        box = with_depth[max(row - AROUND_PX, 0):row + AROUND_PX + 1, max(column - AROUND_PX, 0):column + AROUND_PX + 1]
        shares.append(box.mean())
    return np.array(shares)


def share_percent(part, whole):
    return round(part / whole * 100, 2) if whole else ""


def main():
    name, from_s, to_s, out_folder = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
    out_folder.mkdir(parents=True, exist_ok=True)
    (case,) = selected_cases(CASES, [name])
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(case.recording), rig.camera_in_body)
    imu = imu_rows(case.recording)
    labels = None if name == STILL_SCENE else moving_labels(case.recording)
    stamps = case.recording.image_timestamps_ns()
    covers = lambda stamp_ns: truth.covers(stamp_ns) and imu.covers(stamp_ns)

    corner_rows, picture_rows, motion, started = [], [], None, time.monotonic()
    for frames in stereo_windows(rig, case.recording, stamps, WINDOW_PICTURES, covers):
        if motion is None:
            motion = chained_own_motion(imu, rig, detector, frames)
        first, second = frames[-2], frames[-1]
        pair = point_motions(rig, detector, motion.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
        motion.after_test(pair, first, second)
        time_s = (second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND
        if time_s < from_s:
            continue
        if time_s > to_s:
            break
        window = window_motions(rig, detector, motion, frames)
        decision = region_decision(second, window)
        car = np.zeros(second.left.shape, dtype=bool) if labels is None else labels.mask(LEFT_CAMERA, second.stamp_ns)

        tested = window.tested
        called = window.flagged(GATE_CONFIDENCE)[tested]
        first_px, last_px = window.first_px[tested], window.second_px[tested]
        piece = at(decision.pieces, last_px)
        piece_size = np.bincount(decision.pieces.ravel())[piece]
        usable = piece != NO_PIECE
        voted = np.zeros(len(last_px), dtype=bool)
        voted[usable] = decision.voted_calls
        first_disparity, last_disparity = at(frames[0].disparity_px, first_px), at(second.disparity_px, last_px)
        around_first, around_last = depth_around(frames[0].disparity_px, first_px), depth_around(second.disparity_px, last_px)
        on_car = at(car, last_px)
        for index in range(len(last_px)):
            corner_rows.append({
                "time_s": f"{time_s:.2f}",
                "called": int(called[index]),
                "voted": int(voted[index]),
                "on_car": int(on_car[index]),
                "first_disparity_px": f"{first_disparity[index]:.2f}",
                "last_disparity_px": f"{last_disparity[index]:.2f}",
                "first_depth_m": f"{window.first_position_m[tested][index, 2]:.3f}",
                "last_depth_m": f"{window.second_position_m[tested][index, 2]:.3f}",
                "mahalanobis_squared": f"{window.mahalanobis_squared[tested][index]:.2f}",
                "piece_pixels": int(piece_size[index]) if usable[index] else 0,
                "depth_around_first": f"{around_first[index]:.3f}",
                "depth_around_last": f"{around_last[index]:.3f}",
            })

        hidden = CHOSEN_HIDING.hidden_area(decision.area)
        still = ~CHOSEN_HIDING.hidden_area(car)
        picture_rows.append({
            "time_s": f"{time_s:.2f}",
            "followed": len(window.first_px),
            "tested": int(tested.sum()),
            "called": int(called.sum()),
            "voted": int(voted.sum()),
            "depth_share_last": f"{(second.disparity_px > 0).mean():.3f}",
            "near_edge_share_last": f"{(second.disparity_px >= DISPARITY_RANGE_PX - 1).mean():.4f}",
            "pieces": int(decision.pieces.max()),
            "still_hidden_percent": share_percent((hidden & still).sum(), still.sum()),
            "car_hidden_percent": share_percent((hidden & car).sum(), car.sum()),
        })
        if len(picture_rows) % 100 == 0:
            print(f"{name}: {len(picture_rows)} pictures, {time.monotonic() - started:.0f} s", flush=True)

    write_table(out_folder / f"{name}_corners.csv", corner_rows)
    write_table(out_folder / f"{name}_pictures.csv", picture_rows)
    print(f"{name}: {len(picture_rows)} pictures, {len(corner_rows)} tested corners, {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
