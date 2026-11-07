# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin.
# Where does the gap between our method (0.215 m) and the ceiling (0.137 m) come from: the regions, or the moving/still answers?
#   test 1: our regions, given the true answer for every tested point (on a moving car or not, from the labels).
#   test 2: the true shape of every object (one region per colour of the label picture), hidden whole when most of
#           its tested points are called moving by our test.
# Version A of the 5-picture test (the code behind every ORB-SLAM3 result so far). True camera motion. No SLAM run.
import csv
import importlib.util
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases, write_table
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.labels import moving_labels, packed
from motion_gate.point_test import GATE_CONFIDENCE
from motion_gate.stereo import LEFT_CAMERA, stereo_rig, stereo_windows
from ours.regions import region_decision
from recording import NANOSECONDS_PER_SECOND
from region_score import car_mask, corner_counts, crowded, hidden_shares, on_cars_percent, share_percent, still_corners_mean

OUT = Path("/home/ubuntu/results/probes/2026-10-16_region_tests")
FLIGHTS = ["viode_parking_lot_mid", "viode_parking_lot_high"]
GATES = ("no_gate", "ours", "test1", "test2", "labels")
SCORED = ("ours", "test1", "test2")
MOVING_SCORE = 1e9
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None

spec = importlib.util.spec_from_file_location(
    "window_test_a", "/home/ubuntu/results/probes/2026-10-15_16/code_before_each_fix/window_test_before_F-09.py"
)
version_a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(version_a)


def on(mask, points):
    columns, rows = np.rint(np.asarray(points).reshape(-1, 2)).astype(int).T
    return mask[rows, columns]


def true_answers(motions, car):
    score = np.where(on(car, motions.second_px), MOVING_SCORE, 0.0)
    return replace(motions, mahalanobis_squared=np.where(motions.tested, score, np.nan))


def object_regions(recording, stamp_ns):
    label = cv2.imread(str(recording.label_file(LEFT_CAMERA, stamp_ns)))
    blue, green, red = (label[..., channel].astype(np.uint32) for channel in range(3))
    colours = packed(red, green, blue)
    regions = np.zeros(colours.shape, dtype=np.int32)
    next_id = 1
    for colour in np.unique(colours):
        count, parts = cv2.connectedComponents((colours == colour).astype(np.uint8), connectivity=4)
        inside = parts > 0
        regions[inside] = parts[inside] + next_id - 1
        next_id += count - 1
    return regions


def shape_area(regions, motions):
    tested = motions.tested
    region_of_point = regions[tuple(np.rint(motions.second_px[tested][:, ::-1]).astype(int).T)]
    calls = motions.flagged(GATE_CONFIDENCE)[tested]
    area = np.zeros(regions.shape, dtype=bool)
    for region in np.unique(region_of_point):
        in_region = region_of_point == region
        if calls[in_region].mean() > 0.5:
            area |= regions == region
    return area


def summary(name, rows):
    crowded_rows = [row for row in rows if crowded(row)]
    with_car = [row for row in rows if float(row["car_pixels_percent"]) > 0]
    out = []
    for gate in GATES:
        still = [float(row[f"{gate}_still_hidden_percent"]) for row in rows] if gate in SCORED else []
        out.append({
            "recording": name,
            "gate": gate,
            "pictures": len(rows),
            "crowded_pictures": len(crowded_rows),
            "on_cars_percent_crowded": on_cars_percent(crowded_rows, gate),
            "on_cars_percent_with_car": on_cars_percent(with_car, gate),
            "still_corners_mean_crowded": still_corners_mean(crowded_rows, gate),
            "still_corners_mean_with_car": still_corners_mean(with_car, gate),
            "still_hidden_percent_mean": f"{np.mean(still):.1f}" if still else "",
            "pictures_over_20_percent_still_hidden": sum(value > 20 for value in still) if still else "",
        })
    return out


all_rows, all_summary = [], []
for case in selected_cases(CASES, FLIGHTS):
    started = time.monotonic()
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    motion = TrueMotion(true_path(recording), rig.camera_in_body)
    labels = moving_labels(recording)
    stamps = recording.image_timestamps_ns()
    rows = []
    for frames in stereo_windows(rig, recording, stamps, version_a.WINDOW_PICTURES, motion.covers):
        newest = frames[-1]
        picture = rig.straightened(cv2.imread(str(recording.image_file(LEFT_CAMERA, newest.stamp_ns))), LEFT_CAMERA)
        car = car_mask(labels, newest.stamp_ns, newest.left.shape)
        motions = version_a.window_motions(rig, detector, motion, frames)
        areas = {
            "no_gate": np.zeros(car.shape, dtype=bool),
            "ours": region_decision(newest, motions).area,
            "test1": region_decision(newest, true_answers(motions, car)).area,
            "test2": shape_area(object_regions(recording, newest.stamp_ns), motions),
            "labels": car,
        }
        row = {
            "recording": recording.name,
            "time_s": f"{(newest.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:.2f}",
            "car_pixels_percent": share_percent(car.sum(), car.size),
        }
        for gate, area in areas.items():
            row[f"{gate}_corners"], row[f"{gate}_on_cars"] = corner_counts(detector, CHOSEN_HIDING.hide(picture, area), car)
        for gate in SCORED:
            row[f"{gate}_car_hidden_percent"], row[f"{gate}_still_hidden_percent"] = hidden_shares(areas[gate], car)
        rows.append(row)
        if LIMIT and len(rows) >= LIMIT:
            break
        if len(rows) % 200 == 0:
            print(f"{recording.name}: {len(rows)} pictures, {time.monotonic() - started:.0f} s", flush=True)
    all_rows += rows
    all_summary += summary(recording.name, rows)
    write_table(OUT / "pictures.csv", all_rows)
    write_table(OUT / "summary.csv", all_summary)
    print(f"{recording.name}: {len(rows)} pictures in {time.monotonic() - started:.0f} s", flush=True)

for row in all_summary:
    print(row)
