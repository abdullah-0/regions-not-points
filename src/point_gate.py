from dataclasses import replace

import numpy as np

from corners import corner_detector
from experiment import (
    VIODE_SETTINGS,
    Case,
    gated_recordings_folder,
    print_table,
    run_cases,
    selected_cases,
    slam_argument_parser,
    start_session,
    viode_recordings,
    write_table,
)
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING, write_gated_recording
from motion_gate.point_test import flagged_masks
from motion_gate.stereo import LEFT_CAMERA, stereo_rig
from recording import Recording

CASES = [Case(recording, VIODE_SETTINGS, "") for recording in viode_recordings()]


def hidden_row(recording, masks):
    stamps = recording.image_timestamps_ns()
    flagged = [masks.flagged_count(LEFT_CAMERA, stamp) for stamp in stamps]
    hidden = [CHOSEN_HIDING.hidden_area(masks.mask(LEFT_CAMERA, stamp)).mean() for stamp in stamps]
    return {
        "recording": recording.name,
        "pictures": len(stamps),
        "flagged_points_mean": f"{np.mean(flagged):.1f}",
        "flagged_points_largest": max(flagged),
        "hidden_percent_mean": f"{np.mean(hidden) * 100:.2f}",
        "hidden_percent_largest": f"{np.max(hidden) * 100:.1f}",
    }


def gated_by_point_test(case, folder):
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    motion = TrueMotion(true_path(recording), rig.camera_in_body)
    stamps = [stamp for stamp in recording.image_timestamps_ns() if motion.covers(stamp)]
    masks = flagged_masks(rig, corner_detector(case.settings_file), motion, recording, stamps)
    gated = Recording(recording.name, folder / recording.name)
    write_gated_recording(recording, masks, CHOSEN_HIDING, gated)
    print(f"{gated.name}: points flagged by Dynam-SLAM's test hidden, with the true camera motion")
    return replace(case, recording=gated), hidden_row(recording, masks)


if __name__ == "__main__":
    parser = slam_argument_parser()
    parser.add_argument("--keep", action="store_true")
    arguments = parser.parse_args()
    cases = selected_cases(CASES, arguments.only)
    session_folder = start_session("point_gate_true_motion")

    with gated_recordings_folder(session_folder, arguments.keep) as folder:
        gated_cases, hidden = [], []
        for case in cases:
            gated_case, row = gated_by_point_test(case, folder)
            gated_cases.append(gated_case)
            hidden.append(row)
            write_table(session_folder / "hidden.csv", hidden)
        print()
        print_table(hidden)
        print()
        run_cases(gated_cases, arguments.runs, session_folder)
