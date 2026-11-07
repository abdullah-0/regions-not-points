import cv2
import numpy as np

from corners import corner_detector, corners_on
from experiment import (
    VIODE_SETTINGS,
    Case,
    argument_parser,
    print_table,
    selected_cases,
    start_session,
    viode_recordings,
    write_table,
)
from motion_gate.labels import moving_labels

LEFT_CAMERA = 0
CROWDED = 0.5
CASES = [Case(recording, VIODE_SETTINGS, "") for recording in viode_recordings()]
PRINTED_PIXELS_PERCENT = {
    "viode_parking_lot_none": ("0.0", "0.0"),
    "viode_parking_lot_low": ("0.5", "13.1"),
    "viode_parking_lot_mid": ("8.9", "68.6"),
    "viode_parking_lot_high": ("10.5", "66.9"),
    "viode_city_day_none": ("0.0", "0.0"),
    "viode_city_day_low": ("1.1", "50.3"),
    "viode_city_day_mid": ("2.0", "52.1"),
    "viode_city_day_high": ("8.4", "98.8"),
}


def frame_row(recording, labels, detector, stamp):
    mask = labels.mask(LEFT_CAMERA, stamp)
    picture = cv2.imread(str(recording.image_file(LEFT_CAMERA, stamp)), cv2.IMREAD_GRAYSCALE)
    corners = detector.detect(picture)
    return {
        "recording": recording.name,
        "stamp_ns": stamp,
        "pixels_moving": f"{mask.mean():.4f}",
        "corners": len(corners),
        "corners_moving": corners_on(mask, corners),
    }


def percent(share):
    return f"{share * 100:.1f}"


def summary_row(recording, frames):
    pixels = np.array([float(frame["pixels_moving"]) for frame in frames])
    corners = np.array([frame["corners_moving"] / max(frame["corners"], 1) for frame in frames])
    printed_mean, printed_largest = PRINTED_PIXELS_PERCENT[recording.name]
    return {
        "recording": recording.name,
        "frames": len(frames),
        "pixels_mean_percent": percent(pixels.mean()),
        "pixels_largest_percent": percent(pixels.max()),
        "printed_mean_percent": printed_mean,
        "printed_largest_percent": printed_largest,
        "corners_mean_percent": percent(corners.mean()),
        "corners_largest_percent": percent(corners.max()),
        "frames_over_half_corners": int((corners > CROWDED).sum()),
    }


if __name__ == "__main__":
    arguments = argument_parser().parse_args()
    cases = selected_cases(CASES, arguments.only)
    session_folder = start_session("moving_share")

    frames, summary = [], []
    for case in cases:
        labels = moving_labels(case.recording)
        detector = corner_detector(case.settings_file)
        recording_frames = [
            frame_row(case.recording, labels, detector, stamp) for stamp in case.recording.image_timestamps_ns()
        ]
        frames += recording_frames
        summary.append(summary_row(case.recording, recording_frames))
        write_table(session_folder / "frames.csv", frames)
        write_table(session_folder / "summary.csv", summary)
        print(f"{case.recording.name}: {len(recording_frames)} frames")

    print()
    print_table(summary)
