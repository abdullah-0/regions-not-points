"""F5-T1-S3: the same moments with the true camera motion, to split the fault between our own motion and the test.

Mirrors src/region_score.py --at with the true motion; changes nothing in src/.
Run in the container: PYTHONPATH=~/src python3 s3_true.py <out folder>
"""

import sys
from pathlib import Path

from corners import corner_detector
from experiment import print_table, write_table
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.stereo import stereo_rig
from region_score import picture_row, window_frames
from s3 import CASE, MOMENTS_S

COLUMNS = ("time_s", "their_gate_still_hidden_percent", "ours_still_hidden_percent", "ours_window_still_hidden_percent")


def main():
    out_folder = Path(sys.argv[1])
    pictures_folder = out_folder / "pictures_true_motion"
    pictures_folder.mkdir(parents=True, exist_ok=True)
    rig = stereo_rig(CASE.settings_file)
    detector = corner_detector(CASE.settings_file)
    truth = TrueMotion(true_path(CASE.recording), rig.camera_in_body)
    stamps = CASE.recording.image_timestamps_ns()
    rows = []
    for at_s in MOMENTS_S:
        frames = window_frames(rig, CASE.recording, truth, stamps, at_s)
        rows.append(picture_row(CASE, rig, detector, truth, None, stamps[0], frames, pictures_folder))
    write_table(out_folder / "moments_true_motion.csv", rows)
    print_table([{column: row[column] for column in COLUMNS} for row in rows])


if __name__ == "__main__":
    main()
