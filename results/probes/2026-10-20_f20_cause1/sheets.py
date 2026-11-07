"""F-20 cause 1 probe: stage sheets of the 5-picture test at chosen times, frozen and with clamped pixels as no depth (v2).

Run in the container: PYTHONPATH=~/src python3 sheets.py <recording> <out folder> <seconds> [<seconds> ...]
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.regions import region_decision
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND
from region_sheet import stage_sheet
from variants import clamp_as_no_depth

SHEET_QUALITY = 85
NEAR_S = 0.03


def main():
    name, out_folder, times_s = sys.argv[1], Path(sys.argv[2]), [float(value) for value in sys.argv[3:]]
    out_folder.mkdir(parents=True, exist_ok=True)
    (case,) = selected_cases(CASES, [name])
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(case.recording), rig.camera_in_body)
    imu = imu_rows(case.recording)
    stamps = case.recording.image_timestamps_ns()
    covers = lambda stamp_ns: truth.covers(stamp_ns) and imu.covers(stamp_ns)

    motion = None
    for frames in stereo_windows(rig, case.recording, stamps, WINDOW_PICTURES, covers):
        if motion is None:
            motion = chained_own_motion(imu, rig, detector, frames)
        first, second = frames[-2], frames[-1]
        pair = point_motions(rig, detector, motion.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
        motion.after_test(pair, first, second)
        time_s = (second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND
        if not any(abs(time_s - wanted) < NEAR_S for wanted in times_s):
            if time_s > max(times_s):
                break
            continue
        window_picture, picture = (
            rig.straightened(cv2.imread(str(case.recording.image_file(LEFT_CAMERA, frame.stamp_ns))), LEFT_CAMERA)
            for frame in (frames[0], second)
        )
        car = np.zeros(second.left.shape, dtype=bool)
        no_clamp = [clamp_as_no_depth(frame) for frame in frames]
        for variant, used in (("frozen", frames), ("v2", no_clamp)):
            window = window_motions(rig, detector, motion, used)
            decision = region_decision(used[-1], window)
            hidden = CHOSEN_HIDING.hidden_area(decision.area)
            still_percent = f"{hidden.mean() * 100:.1f}"
            sheet = stage_sheet(
                window_picture, picture, used[0], used[-1], window, decision, car, detector, ("", still_percent),
                first_title=f"{WINDOW_PICTURES} pictures back: corners found",
                followed_words=f"followed through all {WINDOW_PICTURES} pictures, each step there and back within 1 px",
                test_title=f"The test over {WINDOW_PICTURES} pictures ({variant})",
            )
            sheet_file = out_folder / f"{name}_{time_s:06.2f}s_{variant}.jpg"
            cv2.imwrite(str(sheet_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, SHEET_QUALITY])
            print(f"{sheet_file.name}: still world hidden {still_percent} %")


if __name__ == "__main__":
    main()
