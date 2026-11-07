import argparse
import itertools
import statistics
from pathlib import Path

from baseline_kitti import CASES
from experiment import DATASETS, LOST, print_table, run_folder, write_table
from orb_slam3 import SlamRun
from scoring import drift_run, read_kitti_poses

KITTI_POSES = DATASETS / "kitti" / "odometry" / "dataset" / "poses"
TRUE_POSES_FILES = {"kitti_odometry_01": KITTI_POSES / "01.txt"}
# ORB-SLAM2's Table I, two cameras: translation percent, rotation degrees per 100 m.
PUBLISHED_DRIFT = {"kitti_odometry_01": ("1.39", "0.21")}


def saved_runs(case, session_folder):
    for run_number in itertools.count(1):
        folder = run_folder(case, run_number, session_folder)
        if not folder.is_dir():
            return
        yield run_number, SlamRun(folder, timed_out=False)


def drift_rows(case, session_folder):
    true_poses = read_kitti_poses(TRUE_POSES_FILES[case.recording.name])
    rows = []
    for run_number, slam_run in saved_runs(case, session_folder):
        drift = drift_run(slam_run, case.recording, true_poses)
        rows.append(
            {
                "recording": case.recording.name,
                "run": run_number,
                "translation_percent": LOST if drift is None else f"{drift.translation_percent:.3f}",
                "rotation_deg_per_100m": LOST if drift is None else f"{drift.rotation_deg_per_100m:.4f}",
            }
        )
    return rows


def summary_row(case, rows):
    translations = [float(row["translation_percent"]) for row in rows if row["translation_percent"] != LOST]
    rotations = [float(row["rotation_deg_per_100m"]) for row in rows if row["rotation_deg_per_100m"] != LOST]
    published_translation, published_rotation = PUBLISHED_DRIFT[case.recording.name]
    return {
        "recording": case.recording.name,
        "runs": len(rows),
        "lost": len(rows) - len(translations),
        "median_translation_percent": f"{statistics.median(translations):.3f}" if translations else LOST,
        "min_translation_percent": f"{min(translations):.3f}" if translations else "",
        "max_translation_percent": f"{max(translations):.3f}" if translations else "",
        "median_rotation_deg_per_100m": f"{statistics.median(rotations):.4f}" if rotations else LOST,
        "min_rotation_deg_per_100m": f"{min(rotations):.4f}" if rotations else "",
        "max_rotation_deg_per_100m": f"{max(rotations):.4f}" if rotations else "",
        "published_translation_percent": published_translation,
        "published_rotation_deg_per_100m": published_rotation,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session_folder", type=Path, help="a session of baseline_kitti.py, its runs already saved")
    session_folder = parser.parse_args().session_folder
    runs, summary = [], []
    # Only drives with KITTI odometry poses; drive 0047's true path is its GPS/IMU.
    for case in (case for case in CASES if case.recording.name in TRUE_POSES_FILES):
        rows = drift_rows(case, session_folder)
        if not rows:
            raise SystemExit(f"{session_folder}: no saved runs of {case.recording.name}")
        runs += rows
        summary.append(summary_row(case, rows))
    write_table(session_folder / "drift_runs.csv", runs)
    write_table(session_folder / "drift_summary.csv", summary)
    print_table(runs)
    print()
    print_table(summary)
