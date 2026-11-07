"""F-21 candidate fix: a reach for the piece decision, beside the frozen method, true camera motion, no SLAM.

Frozen: inside a piece with a moving call, every pixel takes its nearest corner's call, however far (src/ours/regions.py).
Reach R: a pixel takes a call only from a corner within R px; farther pixels stay unhidden. The no-depth fill keeps
its 20 px. Share R: a piece where more than MOVING_SHARE of its corners are called moving is hidden as frozen (a car
filling the view); in any other piece the reach is R. region_score.picture_row is reused with region_decision swapped for each variant; changes nothing in src/.
Run in the container: PYTHONPATH=~/src:~/results/probes/2026-10-23_kitti_s3 python3 reach.py <recording> <seconds...>
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

import region_score
from baseline_viode import CASES
from corners import corner_detector
from experiment import print_table, selected_cases, write_table
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import GATE_CONFIDENCE
from motion_gate.stereo import stereo_rig
from ours.regions import (
    MOVING_SHARE,
    NO_PIECE,
    NO_PIECE_PX,
    RegionDecision,
    depth_pieces,
    nearest_call,
    neighbour_calls,
    piece_at,
    pixels_of,
    region_decision,
    without_clamp,
)
from s3 import CASE as KITTI_CASE

VARIANTS = {"frozen": None, "reach_10": 10, "reach_20": 20, "reach_40": 40, "share_20": ("share", 20)}
KEPT = ("time_s", "ours_window_still_hidden_percent", "ours_window_car_hidden_percent", "ours_window_corners", "ours_window_on_cars", "no_gate_on_cars")


def reach_decision(second, motions, reach_px, by_share=False):
    pieces = depth_pieces(without_clamp(second).disparity_px)
    nearest_moving, no_piece_fill = (np.zeros(pieces.shape, dtype=bool) for _ in range(2))
    usable = motions.tested & (piece_at(pieces, motions.second_px) != NO_PIECE)
    points_px = motions.second_px[usable]
    test_calls = motions.flagged(GATE_CONFIDENCE)[usable]
    if not len(points_px):
        return RegionDecision(pieces, points_px, test_calls, test_calls, nearest_moving, no_piece_fill)
    piece_of_point = piece_at(pieces, points_px)
    calls = neighbour_calls(points_px, piece_of_point, test_calls)

    for piece in np.unique(piece_of_point[calls]):
        in_piece = piece_of_point == piece
        rows, columns, pixels = pixels_of(pieces, piece)
        reach = np.inf if by_share and calls[in_piece].mean() > MOVING_SHARE else reach_px
        hidden = nearest_call(pixels, points_px[in_piece], calls[in_piece], reach)
        nearest_moving[rows[hidden], columns[hidden]] = True

    if calls.any():
        rows, columns, pixels = pixels_of(pieces, NO_PIECE)
        hidden = nearest_call(pixels, points_px[calls], np.ones(calls.sum(), dtype=bool), NO_PIECE_PX)
        no_piece_fill[rows[hidden], columns[hidden]] = True
    return RegionDecision(pieces, points_px, test_calls, calls, nearest_moving, no_piece_fill)


def main():
    name, moments_s = sys.argv[1], [float(value) for value in sys.argv[2:]]
    case = KITTI_CASE if name == KITTI_CASE.recording.name else selected_cases(CASES, [name])[0]
    labels = None if name in (KITTI_CASE.recording.name, region_score.STILL_SCENE) else moving_labels(case.recording)
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(case.recording), rig.camera_in_body)
    stamps = case.recording.image_timestamps_ns()

    rows = []
    for variant, reach_px in VARIANTS.items():
        if reach_px is None:
            region_score.region_decision = region_decision
        elif isinstance(reach_px, tuple):
            region_score.region_decision = partial(reach_decision, reach_px=reach_px[1], by_share=True)
        else:
            region_score.region_decision = partial(reach_decision, reach_px=reach_px)
        sheets = Path("sheets") / variant
        sheets.mkdir(parents=True, exist_ok=True)
        for at_s in moments_s:
            frames = region_score.window_frames(rig, case.recording, truth, stamps, at_s)
            row = region_score.picture_row(case, rig, detector, truth, labels, stamps[0], frames, sheets)
            rows.append({"variant": variant, **{column: row[column] for column in KEPT}})
    region_score.region_decision = region_decision
    write_table(Path(f"{name}_reach.csv"), rows)
    print_table(rows)


if __name__ == "__main__":
    main()
