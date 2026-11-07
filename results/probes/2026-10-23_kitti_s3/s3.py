"""F5-T1-S3: our method as frozen on KITTI drive 01, its own camera motion, no SLAM.

Mirrors src/region_score.py --motion own with a KITTI case; changes nothing in src/. Drive 01 has no labels, so as
on EuRoC every hidden pixel is counted as still world (moving cars included). Stage sheets at MOMENTS_S.
Run in the container: PYTHONPATH=~/src python3 s3.py <out folder>
"""

import sys
import time
from pathlib import Path

from corners import corner_detector
from experiment import DATASETS, Case, print_table, write_table
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.stereo import stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.window_test import WINDOW_PICTURES
from recording import Recording
from region_score import PROGRESS_EVERY, nearest_index, picture_row, summary_rows, worst_rows

CASE = Case(
    Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01"),
    Path.home() / "src" / "settings" / "kitti_2011_10_03_stereo.yaml",
    "",
)
MOMENTS_S = (10.0, 20.0, 35.0, 50.0, 100.0)


def main():
    out_folder = Path(sys.argv[1])
    pictures_folder = out_folder / "pictures"
    pictures_folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rig = stereo_rig(CASE.settings_file)
    detector = corner_detector(CASE.settings_file)
    truth = TrueMotion(true_path(CASE.recording), rig.camera_in_body)
    imu = imu_rows(CASE.recording)
    covers = lambda stamp_ns: truth.covers(stamp_ns) and imu.covers(stamp_ns)
    stamps = CASE.recording.image_timestamps_ns()
    sheet_stamps = {stamps[nearest_index(stamps, at_s)] for at_s in MOMENTS_S}

    rows, motion = [], None
    for frames in stereo_windows(rig, CASE.recording, stamps, WINDOW_PICTURES, covers):
        if motion is None:
            motion = chained_own_motion(imu, rig, detector, frames)
        sheet_folder = pictures_folder if frames[-1].stamp_ns in sheet_stamps else None
        rows.append(picture_row(CASE, rig, detector, motion, None, stamps[0], frames, sheet_folder))
        if len(rows) % PROGRESS_EVERY == 0:
            print(f"{CASE.recording.name}: {len(rows)} pictures, {time.monotonic() - started:.0f} s", flush=True)

    write_table(out_folder / "pictures.csv", rows)
    summary = summary_rows(CASE.recording, rows)
    write_table(out_folder / "summary.csv", summary)
    write_table(out_folder / "worst.csv", worst_rows(CASE.recording, rows))
    print(f"{CASE.recording.name}: {len(rows)} pictures in {time.monotonic() - started:.0f} s\n")
    print_table(summary)


if __name__ == "__main__":
    main()
