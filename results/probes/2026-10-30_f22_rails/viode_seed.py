"""F-22: does seeding each step of the 5-picture test from the corner's first depth lose moving cars? VIODE, true motion.

For each moment, two ways to seed each step: from the depth read where the corner now is (src) and from its depth in
the first picture; and the mix: seeded from the first depth, the old search's reach judged from the step. Counts, with VIODE's answer key, the tested corners on moving cars and how many the test calls
moving, the still corners it calls moving, and, through region_score.picture_row with the window test swapped, the
corners ORB-SLAM3 would find on cars after hiding. Sheets in sheets/<way>/. Changes nothing in src/.
Run in the container from this folder: PYTHONPATH=~/src python3 viode_seed.py <recording> <seconds...>
"""

import sys
from functools import partial
from pathlib import Path

import cv2
import numpy as np

import region_score
from baseline_viode import CASES
from corners import corner_detector
from experiment import print_table, selected_cases, write_table
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import (
    FALLBACK_REACH_PX,
    GATE_CONFIDENCE,
    SEEDED_TRACKING_LEVELS,
    TRACKING_LEVELS,
    followed,
    inside,
    landing_px,
    no_points,
    round_trip,
    tested_motions,
)
from motion_gate.stereo import LEFT_CAMERA, stereo_rig
from ours.regions import without_clamp
from ours.window_test import window_motions


def mixed_followed(first, second, corners_px, seed_px, step_px):
    forward, kept = round_trip(first, second, corners_px, seed_px, SEEDED_TRACKING_LEVELS)
    kept &= inside(seed_px, second)
    fallback = np.flatnonzero(~kept & (np.linalg.norm(step_px - corners_px, axis=1) <= FALLBACK_REACH_PX))
    if len(fallback):
        wide_forward, wide_kept = round_trip(first, second, corners_px[fallback], None, TRACKING_LEVELS)
        forward[fallback[wide_kept]] = wide_forward[wide_kept]
        kept[fallback[wide_kept]] = True
    return forward, kept


def first_depth_window_motions(rig, detector, motion, frames, mixed=False):
    first, last = without_clamp(frames[0]), without_clamp(frames[-1])
    corners = detector.detect(first.left)
    if not corners:
        return no_points()
    start_px = cv2.KeyPoint_convert(corners).astype(np.float32)
    current_px, alive = start_px, np.ones(len(start_px), dtype=bool)
    for earlier, later in zip(frames[:-1], frames[1:]):
        from_start = motion.pair_motion(frames[0].stamp_ns, later.stamp_ns).first_to_second
        seed_px = landing_px(rig, from_start, frames[0].disparity_px, start_px)
        if mixed:
            step = motion.pair_motion(earlier.stamp_ns, later.stamp_ns).first_to_second
            step_px = landing_px(rig, step, earlier.disparity_px, current_px)
            current_px, kept = mixed_followed(earlier.left, later.left, current_px, seed_px, step_px)
        else:
            current_px, kept = followed(earlier.left, later.left, current_px, seed_px)
        alive &= kept
        current_px = np.where(alive[:, None], current_px, start_px)
    pair = motion.pair_motion(first.stamp_ns, last.stamp_ns)
    return tested_motions(rig, pair, first, last, start_px[alive], current_px[alive])


WAYS = {
    "each_step": window_motions,
    "first_depth": first_depth_window_motions,
    "mix": partial(first_depth_window_motions, mixed=True),
}


def main():
    name, moments_s = sys.argv[1], [float(value) for value in sys.argv[2:]]
    case = selected_cases(CASES, [name])[0]
    labels = moving_labels(case.recording)
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(case.recording), rig.camera_in_body)
    stamps = case.recording.image_timestamps_ns()
    rows = []
    for way, window_test in WAYS.items():
        region_score.window_motions = window_test
        sheets = Path("sheets") / way
        sheets.mkdir(parents=True, exist_ok=True)
        for at_s in moments_s:
            frames = region_score.window_frames(rig, case.recording, truth, stamps, at_s)
            motions = window_test(rig, detector, truth, frames)
            car = labels.mask(LEFT_CAMERA, frames[0].stamp_ns)
            columns, rows_px = np.rint(motions.first_px).astype(int).T
            on_car = car[rows_px, columns] & motions.tested
            called = motions.flagged(GATE_CONFIDENCE)
            row = region_score.picture_row(case, rig, detector, truth, labels, stamps[0], frames, sheets)
            rows.append({
                "way": way,
                "time_s": row["time_s"],
                "tested_on_cars": int(on_car.sum()),
                "called_on_cars": int((called & on_car).sum()),
                "tested_still": int((motions.tested & ~on_car).sum()),
                "called_still": int((called & ~on_car).sum()),
                "car_corners_left": row["ours_window_on_cars"],
                "car_corners_no_gate": row["no_gate_on_cars"],
                "still_hidden_percent": row["ours_window_still_hidden_percent"],
            })
    region_score.window_motions = window_motions
    write_table(Path(f"{name}_seed.csv"), rows)
    print_table(rows)


if __name__ == "__main__":
    main()
