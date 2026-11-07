"""F5-T1-S6: s6.py's moments with the true camera motion, to split the fault between our own motion and the test.

Mirrors ../2026-10-23_kitti_s3/s3_true.py with s6.py's box key; changes nothing in src/.
Run in the container from this folder: PYTHONPATH=~/src python3 s6_true.py <out folder>
"""

import sys
from pathlib import Path

import cv2

from corners import corner_detector
from experiment import print_table, write_table
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.stereo import LEFT_CAMERA, stereo_rig
from region_score import window_frames
from s6 import CASE, MOMENTS_S, SHEET_CUT_M_S, BoxKey, picture_rows

COLUMNS = (
    "time_s",
    "their_gate_still_hidden_percent",
    "ours_still_hidden_percent",
    "ours_window_still_hidden_percent",
    "ours_window_car_hidden_percent",
)


def main():
    out_folder = Path(sys.argv[1])
    pictures_folder = out_folder / "pictures_true_motion"
    pictures_folder.mkdir(parents=True, exist_ok=True)
    rig = stereo_rig(CASE.settings_file)
    detector = corner_detector(CASE.settings_file)
    truth = TrueMotion(true_path(CASE.recording), rig.camera_in_body)
    stamps = CASE.recording.image_timestamps_ns()
    frame_of = {stamp_ns: frame for frame, stamp_ns in enumerate(stamps)}
    key = BoxKey(cv2.imread(str(CASE.recording.image_file(LEFT_CAMERA, stamps[0])), cv2.IMREAD_GRAYSCALE).shape)
    rows = []
    for at_s in MOMENTS_S:
        frames = window_frames(rig, CASE.recording, truth, stamps, at_s)
        rows.append(picture_rows(rig, detector, truth, key, frame_of, stamps[0], frames, pictures_folder)[SHEET_CUT_M_S])
    write_table(out_folder / "moments_true_motion.csv", rows)
    print_table([{column: row[column] for column in COLUMNS} for row in rows])


if __name__ == "__main__":
    main()
