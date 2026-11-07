"""F-20 cause 1 probe: hidden share per picture with a clamped distance distrusted, two ways, beside the frozen method.

A disparity of exactly the last value of the search (DISPARITY_RANGE_PX - 1) is where the matcher stops for a
surface nearer than it can reach: a clamp, not a distance.
  frozen   the method as it is
  v1       a corner with a clamped disparity in either picture is not tested; depth pieces unchanged
  v2       clamped pixels count as no depth in our method (the test and the depth pieces); our own motion unchanged
Mirrors src/region_score.py --motion own, changes nothing in src/.
Run in the container: PYTHONPATH=~/src python3 variants.py <recording> <from s> <to s> <out folder>
"""

import dataclasses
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
from motion_gate.point_test import point_motions
from motion_gate.stereo import DISPARITY_RANGE_PX, LEFT_CAMERA, stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.regions import region_decision
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND

STILL_SCENE = "euroc_mh_01_easy"
CLAMPED_PX = DISPARITY_RANGE_PX - 1
VARIANTS = ("frozen", "v1", "v2")


def at(values, points_px):
    columns, rows = np.rint(points_px).astype(int).T
    return values[rows, columns]


def clamp_untested(window, first, last):
    clamped = (at(first.disparity_px, window.first_px) >= CLAMPED_PX) | (at(last.disparity_px, window.second_px) >= CLAMPED_PX)
    return dataclasses.replace(window, mahalanobis_squared=np.where(clamped, np.nan, window.mahalanobis_squared))


def clamp_as_no_depth(frame):
    disparity_px = frame.disparity_px.copy()
    disparity_px[disparity_px >= CLAMPED_PX] = -1.0
    return dataclasses.replace(frame, disparity_px=disparity_px)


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

    rows, motion, started = [], None, time.monotonic()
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
        car = np.zeros(second.left.shape, dtype=bool) if labels is None else labels.mask(LEFT_CAMERA, second.stamp_ns)
        still = ~CHOSEN_HIDING.hidden_area(car)

        window = window_motions(rig, detector, motion, frames)
        no_clamp = [clamp_as_no_depth(frame) for frame in frames]
        areas = {
            "frozen": region_decision(second, window).area,
            "v1": region_decision(second, clamp_untested(window, frames[0], second)).area,
            "v2": region_decision(no_clamp[-1], window_motions(rig, detector, motion, no_clamp)).area,
        }
        row = {"time_s": f"{time_s:.2f}", "clamped_share": f"{(second.disparity_px >= CLAMPED_PX).mean():.4f}"}
        for variant, area in areas.items():
            hidden = CHOSEN_HIDING.hidden_area(area)
            row[f"{variant}_still_hidden_percent"] = share_percent((hidden & still).sum(), still.sum())
            row[f"{variant}_car_hidden_percent"] = share_percent((hidden & car).sum(), car.sum())
        rows.append(row)
        if len(rows) % 100 == 0:
            print(f"{name}: {len(rows)} pictures, {time.monotonic() - started:.0f} s", flush=True)

    write_table(out_folder / f"{name}_variants.csv", rows)
    print(f"{name}: {len(rows)} pictures, {time.monotonic() - started:.0f} s")
    for variant in VARIANTS:
        still = np.array([row[f"{variant}_still_hidden_percent"] for row in rows], dtype=float)
        car = np.array([row[f"{variant}_car_hidden_percent"] if row[f"{variant}_car_hidden_percent"] != "" else np.nan for row in rows], dtype=float)
        car_text = f", car hidden {np.nanmean(car):.2f} % on average" if np.isfinite(car).any() else ""
        print(f"  {variant:<7} still world hidden {still.mean():.2f} % on average, worst {still.max():.1f}, "
              f"{int((still > 20).sum())} pictures over 20 %{car_text}")


if __name__ == "__main__":
    main()
