"""F-20 1a, D-37: the repo's region method after the fix against the probe's v2, picture for picture.

v2 is the frozen code (code_before_fix/) fed frames whose clamped disparities count as no depth, as in
2026-10-20_f20_cause1/masks_all.py. Same loop and same own motion; the two masks must be identical in every picture,
and the still world hidden must match the sweep's v2 column.
Run in the container: PYTHONPATH=~/src:~/results/probes/2026-10-20_f20_cause1 python3 verify_port.py <recording> <out folder>
"""

import csv
import importlib.util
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
from variants import clamp_as_no_depth, share_percent

PROBE = Path.home() / "results/probes/2026-10-20_f20_cause1"
STILL_SCENE = "euroc_mh_01_easy"


def frozen_module(name):
    spec = importlib.util.spec_from_file_location(f"frozen_{name}", PROBE / "code_before_fix" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    name, out_folder = sys.argv[1], Path(sys.argv[2])
    out_folder.mkdir(parents=True, exist_ok=True)
    frozen_regions, frozen_window = frozen_module("regions"), frozen_module("window_test")
    with open(PROBE / "sweep" / f"{name}_masks.csv") as sweep_file:
        sweep = {row["time_s"]: row for row in csv.DictReader(sweep_file)}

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
        time_s = f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:.2f}"
        car = np.zeros(second.left.shape, dtype=bool) if labels is None else labels.mask(LEFT_CAMERA, second.stamp_ns)
        still = ~CHOSEN_HIDING.hidden_area(car)

        no_clamp = [clamp_as_no_depth(frame) for frame in frames]
        v2 = frozen_regions.region_decision(no_clamp[-1], frozen_window.window_motions(rig, detector, motion, no_clamp)).area
        repo = region_decision(second, window_motions(rig, detector, motion, frames)).area
        hidden = CHOSEN_HIDING.hidden_area(repo)
        rows.append({
            "time_s": time_s,
            "differing_pixels": int((repo != v2).sum()),
            "repo_still_hidden_percent": share_percent((hidden & still).sum(), still.sum()),
            "sweep_v2_still_hidden_percent": sweep[time_s]["v2_still_hidden_percent"] if time_s in sweep else "",
        })
        if len(rows) % 500 == 0:
            print(f"{name}: {len(rows)} pictures, {time.monotonic() - started:.0f} s", flush=True)

    write_table(out_folder / f"{name}_port.csv", rows)
    differing = sum(1 for row in rows if row["differing_pixels"])
    off_sweep = sum(1 for row in rows if f"{row['repo_still_hidden_percent']}" != row["sweep_v2_still_hidden_percent"])
    still = np.array([row["repo_still_hidden_percent"] for row in rows], dtype=float)
    print(f"{name}: {len(rows)} pictures in {time.monotonic() - started:.0f} s (sweep {len(sweep)}); "
          f"masks differ from v2 in {differing}; still share differs from the sweep's v2 in {off_sweep}")
    print(f"  repo    still world hidden {still.mean():.2f} % on average, {int((still > 20).sum())} pictures over 20 %")


if __name__ == "__main__":
    main()
