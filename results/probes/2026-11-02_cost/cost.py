"""M4 of F6-T3: our method's time per picture, by stage, as src/region_gate.py builds its masks (5 pictures, own motion).

Mirrors region_gate.area_masks with a clock around each stage; changes nothing in src/. The first window (the start of
our own motion) is left out. Run in the container from this folder, alone on the machine, under the performance hold:
PYTHONPATH=~/src python3 cost.py <out folder> [--pictures N]
"""

import argparse
import csv
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from corners import corner_detector
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING, area_in_right
from motion_gate.point_test import point_motions
from motion_gate.stereo import stereo_frame, stereo_rig
from ours.own_motion import chained_own_motion
from ours.regions import moving_area
from ours.window_test import WINDOW_PICTURES, window_motions
from region_gate import CASES

RECORDINGS = ("viode_parking_lot_mid", "kitti_drive_0047")
STAGES = ("stereo", "own_motion", "window_test", "regions", "right_mask", "hiding")


def cpu_name():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def timed_pictures(case, pictures):
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    rows = imu_rows(recording)
    stamps = [stamp for stamp in recording.image_timestamps_ns() if truth.covers(stamp) and rows.covers(stamp)]
    frames, motion, timings = [], None, []
    for stamp_ns in stamps[: pictures + WINDOW_PICTURES]:
        clock = {}
        start = time.perf_counter()
        frames = (frames + [stereo_frame(rig, recording, stamp_ns)])[-WINDOW_PICTURES:]
        clock["stereo"] = time.perf_counter() - start
        if len(frames) < WINDOW_PICTURES:
            continue
        first, second = frames[-2], frames[-1]
        if motion is None:
            motion = chained_own_motion(rows, rig, detector, frames)
        start = time.perf_counter()
        pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
        motions = point_motions(rig, detector, pair, first, second, motion.refit)
        motion.after_test(motions, first, second)
        clock["own_motion"] = time.perf_counter() - start
        start = time.perf_counter()
        motions = window_motions(rig, detector, motion, frames)
        clock["window_test"] = time.perf_counter() - start
        start = time.perf_counter()
        area = moving_area(second, motions)
        clock["regions"] = time.perf_counter() - start
        start = time.perf_counter()
        right = area_in_right(area, second.disparity_px)
        clock["right_mask"] = time.perf_counter() - start
        start = time.perf_counter()
        CHOSEN_HIDING.hide(second.left, area)
        # A frame keeps only the left picture; it stands in for the right one, which has the same size.
        CHOSEN_HIDING.hide(second.left, right)
        clock["hiding"] = time.perf_counter() - start
        timings.append(clock)
    # The first full window carries our own motion's start; it is not a steady picture.
    return timings[1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--pictures", type=int, default=300)
    arguments = parser.parse_args()
    machine = f"{cpu_name()}, {os.cpu_count()} logical cores, OpenCV {cv2.__version__} with {cv2.getNumThreads()} threads"
    print(machine)
    rows = []
    for case in CASES:
        if case.recording.name not in RECORDINGS:
            continue
        timings = timed_pictures(case, arguments.pictures)
        totals = np.array([sum(clock.values()) for clock in timings]) * 1000
        row = {"recording": case.recording.name, "pictures": len(timings)}
        for stage in STAGES:
            row[f"{stage}_ms_median"] = f"{np.median([clock[stage] for clock in timings]) * 1000:.1f}"
        row["total_ms_median"] = f"{np.median(totals):.1f}"
        row["total_ms_95th"] = f"{np.percentile(totals, 95):.1f}"
        row["pictures_per_second"] = f"{1000 / np.median(totals):.2f}"
        print(row)
        rows.append(row)
    arguments.out.mkdir(parents=True, exist_ok=True)
    with open(arguments.out / "summary.csv", "w", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (arguments.out / "machine.txt").write_text(machine + "\n")


if __name__ == "__main__":
    main()
