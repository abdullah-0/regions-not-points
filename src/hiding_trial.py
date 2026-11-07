import cv2
import numpy as np

from corners import corner_detector, corners_on
from experiment import (
    VIODE_SETTINGS,
    Case,
    gated_recordings_folder,
    print_table,
    run_cases,
    selected_cases,
    slam_argument_parser,
    start_session,
    viode_recording,
    write_table,
)
from motion_gate.gating import Hiding, grown, write_gated_recording
from motion_gate.labels import moving_labels
from recording import Recording

RECORDING = viode_recording("parking_lot", "mid")
HIDINGS = [Hiding("grey", 0), Hiding("grey", 15), Hiding("blur", 0), Hiding("blur", 15)]
LEFT_CAMERA = 0
BORDER_BAND_PX = 10


def grey_picture(recording, stamp):
    return cv2.imread(str(recording.image_file(LEFT_CAMERA, stamp)), cv2.IMREAD_GRAYSCALE)


def border_row(recording, gated, labels, hiding, detector):
    counts = {"inside_before": [], "inside_after": [], "border_before": [], "border_after": []}
    for stamp in recording.image_timestamps_ns():
        hidden = hiding.hidden_area(labels.mask(LEFT_CAMERA, stamp))
        if not hidden.any():
            continue
        border = grown(hidden, BORDER_BAND_PX) & grown(~hidden, BORDER_BAND_PX)
        inside = hidden & ~border
        before = detector.detect(grey_picture(recording, stamp))
        after = detector.detect(grey_picture(gated, stamp))
        counts["inside_before"].append(corners_on(inside, before))
        counts["inside_after"].append(corners_on(inside, after))
        counts["border_before"].append(corners_on(border, before))
        counts["border_after"].append(corners_on(border, after))
    return {
        "recording": gated.name,
        "frames_with_hidden_area": len(counts["inside_before"]),
        **{f"corners_{where}_mean": f"{np.mean(values):.1f}" for where, values in counts.items()},
    }


if __name__ == "__main__":
    parser = slam_argument_parser()
    parser.add_argument("--keep", action="store_true")
    arguments = parser.parse_args()
    session_folder = start_session("hiding_trial")
    labels = moving_labels(RECORDING)
    detector = corner_detector(VIODE_SETTINGS)

    with gated_recordings_folder(session_folder, arguments.keep) as folder:
        cases, border = [], []
        for hiding in HIDINGS:
            gated = Recording(f"{RECORDING.name}_{hiding.name}", folder / hiding.name)
            write_gated_recording(RECORDING, labels, hiding, gated)
            cases.append(Case(gated, VIODE_SETTINGS, ""))
            border.append(border_row(RECORDING, gated, labels, hiding, detector))
            write_table(session_folder / "border_corners.csv", border)
            print(f"{gated.name}: written")
        print()
        print_table(border)
        print()
        if arguments.runs:
            run_cases(selected_cases(cases, arguments.only), arguments.runs, session_folder)
