"""F-20 1a, D-37: frozen against v2 over a whole recording, our own motion, counting where the two masks differ.

A flight whose masks are identical needs no new ORB-SLAM3 runs. Changes nothing in src/.
Run in the container: PYTHONPATH=~/src:. python3 masks_all.py <recording> <out folder>
"""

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
from motion_gate.stereo import LEFT_CAMERA, stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.regions import region_decision
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND
from variants import CLAMPED_PX, clamp_as_no_depth, share_percent

STILL_SCENE = "euroc_mh_01_easy"


def main():
    name, out_folder = sys.argv[1], Path(sys.argv[2])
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
        car = np.zeros(second.left.shape, dtype=bool) if labels is None else labels.mask(LEFT_CAMERA, second.stamp_ns)
        still = ~CHOSEN_HIDING.hidden_area(car)

        no_clamp = [clamp_as_no_depth(frame) for frame in frames]
        frozen = region_decision(second, window_motions(rig, detector, motion, frames)).area
        v2 = region_decision(no_clamp[-1], window_motions(rig, detector, motion, no_clamp)).area
        row = {
            "time_s": f"{time_s:.2f}",
            "clamped_pixels": int((second.disparity_px >= CLAMPED_PX).sum()),
            "differing_pixels": int((frozen != v2).sum()),
        }
        for variant, area in (("frozen", frozen), ("v2", v2)):
            hidden = CHOSEN_HIDING.hidden_area(area)
            row[f"{variant}_still_hidden_percent"] = share_percent((hidden & still).sum(), still.sum())
            row[f"{variant}_car_hidden_percent"] = share_percent((hidden & car).sum(), car.sum())
        rows.append(row)
        if len(rows) % 500 == 0:
            print(f"{name}: {len(rows)} pictures, {time.monotonic() - started:.0f} s", flush=True)

    write_table(out_folder / f"{name}_masks.csv", rows)
    differing = [row for row in rows if row["differing_pixels"]]
    print(f"{name}: {len(rows)} pictures in {time.monotonic() - started:.0f} s; masks differ in {len(differing)}, "
          f"pictures with clamped pixels {sum(1 for row in rows if row['clamped_pixels'])}")
    for variant in ("frozen", "v2"):
        still = np.array([row[f"{variant}_still_hidden_percent"] for row in rows], dtype=float)
        car = np.array([row[f"{variant}_car_hidden_percent"] if row[f"{variant}_car_hidden_percent"] != "" else np.nan for row in rows], dtype=float)
        car_text = f", car hidden {np.nanmean(car):.2f} %" if np.isfinite(car).any() else ""
        print(f"  {variant:<7} still world hidden {still.mean():.2f} % on average, {int((still > 20).sum())} pictures over 20 %{car_text}")


if __name__ == "__main__":
    main()
