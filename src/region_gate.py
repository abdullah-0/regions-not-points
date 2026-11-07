from dataclasses import replace

import numpy as np

from baseline_kitti import CASES as KITTI_CASES
from baseline_viode import CASES as BASELINE_CASES
from corners import corner_detector
from experiment import (
    gated_recordings_folder,
    print_table,
    run_cases,
    selected_cases,
    slam_argument_parser,
    start_session,
    write_table,
)
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING, AreaMasks, area_in_right, write_gated_recording
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, RIGHT_CAMERA, stereo_rig, stereo_windows
from ours.own_motion import OwnMotion, chained_own_motion
from ours.regions import moving_area
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND, Recording

# The eight VIODE flights and EuRoC MH_01_easy, the guard of D-16, then KITTI drive 01 on two cameras (D-36).
# The published numbers are other systems', not ours.
CASES = [replace(case, published="") for case in BASELINE_CASES + KITTI_CASES]
TESTS = {"pair": "1 picture pair", "window": f"{WINDOW_PICTURES} pictures"}
MOTIONS = {"true": "the true camera motion", "own": "its own camera motion"}


def area_masks(case, test, motion_name, true_between=None):
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    rows = imu_rows(recording) if motion_name == "own" else None
    covers = truth.covers if rows is None else (lambda stamp: truth.covers(stamp) and rows.covers(stamp))
    motion = truth if rows is None else None
    stamps = recording.image_timestamps_ns()
    packed, shape = {}, None
    for frames in stereo_windows(rig, recording, stamps, WINDOW_PICTURES, covers):
        first, second = frames[-2], frames[-1]
        if motion is None:
            motion = chained_own_motion(rows, rig, detector, frames) if test == "window" else OwnMotion(rows, rig, first.stamp_ns)
        # Our own motion steps through every pair, whichever test makes the mask.
        if test == "pair" or rows is not None:
            pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
            motions = point_motions(rig, detector, pair, first, second, motion.refit)
            motion.after_test(motions, first, second)
        if test == "window":
            motions = window_motions(rig, detector, motion, frames)
        # Our own motion has stepped through this pair; inside the stretch the true motion's mask replaces its own.
        if true_between and true_between[0] <= (second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND <= true_between[1]:
            motions = point_motions(rig, detector, truth.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
        area = moving_area(second, motions)
        shape = area.shape
        packed[(LEFT_CAMERA, second.stamp_ns)] = np.packbits(area)
        packed[(RIGHT_CAMERA, second.stamp_ns)] = np.packbits(area_in_right(area, second.disparity_px))
    return AreaMasks(shape, packed)


def hidden_row(recording, masks):
    hidden = [
        CHOSEN_HIDING.hidden_area(masks.mask(LEFT_CAMERA, stamp)).mean() for stamp in recording.image_timestamps_ns()
    ]
    return {
        "recording": recording.name,
        "pictures": len(hidden),
        "hidden_percent_mean": f"{np.mean(hidden) * 100:.2f}",
        "hidden_percent_largest": f"{np.max(hidden) * 100:.1f}",
    }


if __name__ == "__main__":
    parser = slam_argument_parser()
    parser.add_argument("--test", choices=TESTS, default="pair")
    parser.add_argument("--motion", choices=MOTIONS, default="true")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--true-between", nargs=2, type=float, metavar=("START_S", "END_S"))
    arguments = parser.parse_args()
    if arguments.true_between and (arguments.motion != "own" or arguments.test != "pair"):
        raise SystemExit("--true-between puts the true motion's masks into a 1-pair run with our own motion")
    cases = selected_cases(CASES, arguments.only)
    experiment_name = f"region_gate_{arguments.test}_{arguments.motion}_motion"
    if arguments.true_between:
        experiment_name += "_true_{:g}_to_{:g}_s".format(*arguments.true_between)
    session_folder = start_session(experiment_name)

    with gated_recordings_folder(session_folder, arguments.keep) as folder:
        gated_cases, hidden = [], []
        for case in cases:
            masks = area_masks(case, arguments.test, arguments.motion, arguments.true_between)
            gated = Recording(case.recording.name, folder / case.recording.name)
            write_gated_recording(case.recording, masks, CHOSEN_HIDING, gated)
            print(f"{gated.name}: our region gate ({TESTS[arguments.test]}) hidden in both pictures, with {MOTIONS[arguments.motion]}")
            gated_cases.append(replace(case, recording=gated))
            hidden.append(hidden_row(case.recording, masks))
            write_table(session_folder / "hidden.csv", hidden)
        print()
        print_table(hidden)
        print()
        run_cases(gated_cases, arguments.runs, session_folder)
