import argparse
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface

from experiment import LOST, metres, print_table, viode_recording, write_table
from recording import NANOSECONDS_PER_SECOND
from scoring import NO_TRAJECTORY, Score, _absolute_trajectory_error_m

# Scores a session of `session.sh rival` runs as ORB-SLAM3's are scored (D-15), lost by D-52: DynaVINS's VIODE file
# sets freq: 10, so both rivals process every second of VIODE's 20 pictures a second.
PROCESSED_SHARE = 0.5


def dynavins_path(path_file):
    # Spaces: time in seconds, position, quaternion x y z w.
    rows = np.loadtxt(path_file, ndmin=2)
    return PoseTrajectory3D(
        positions_xyz=rows[:, 1:4], orientations_quat_wxyz=np.roll(rows[:, 4:8], 1, axis=1), timestamps=rows[:, 0]
    )


def vins_fusion_path(path_file):
    # Commas: time in nanoseconds, position, quaternion w x y z, then the velocity, which is not scored.
    rows = np.loadtxt(path_file, delimiter=",", usecols=range(8), ndmin=2)
    return PoseTrajectory3D(
        positions_xyz=rows[:, 1:4], orientations_quat_wxyz=rows[:, 4:8], timestamps=rows[:, 0] / NANOSECONDS_PER_SECOND
    )


PATH_READERS = {"rival_dynavins": dynavins_path, "rival_vins_fusion": vins_fusion_path}


def scored_run(run_folder, recording, read_path):
    path_file = run_folder / "vio.csv"
    if not path_file.is_file() or path_file.stat().st_size == 0:
        return NO_TRAJECTORY
    estimate = read_path(path_file)
    ground_truth = file_interface.read_euroc_csv_trajectory(str(recording.ground_truth_file))
    return Score(
        tracked_fraction=estimate.num_poses / (recording.frame_count * PROCESSED_SHARE),
        ate_rmse_m=_absolute_trajectory_error_m(estimate, ground_truth),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session_folder", type=Path)
    session_folder = parser.parse_args().session_folder
    read_path = PATH_READERS[session_folder.parent.name]

    run_folders = defaultdict(list)
    for run_folder in (session_folder / "runs").iterdir():
        name, run_number = run_folder.name.rsplit("_", 1)
        run_folders[name].append((int(run_number), run_folder))

    runs, summary = [], []
    for name, numbered in run_folders.items():
        place, level = name.removeprefix("viode_").rsplit("_", 1)
        recording = viode_recording(place, level)
        scores, timed_out = [], []
        for run_number, run_folder in sorted(numbered):
            score = scored_run(run_folder, recording, read_path)
            scores.append(score)
            timed_out.append((run_folder / "timed_out").exists())
            runs.append(
                {
                    "recording": name,
                    "run": run_number,
                    "tracked_fraction": f"{score.tracked_fraction:.4f}",
                    "ate_rmse_m": metres(score.ate_rmse_m),
                    "lost": int(score.lost),
                    "timed_out": int(timed_out[-1]),
                }
            )
        errors = [score.ate_rmse_m for score in scores if not score.lost]
        summary.append(
            {
                "recording": name,
                "runs": len(scores),
                "lost": len(scores) - len(errors),
                "timed_out": sum(timed_out),
                "median_ate_m": metres(statistics.median(errors)) if errors else LOST,
                "min_ate_m": metres(min(errors)) if errors else "",
                "max_ate_m": metres(max(errors)) if errors else "",
            }
        )

    write_table(session_folder / "runs.csv", runs)
    write_table(session_folder / "summary.csv", summary)
    print_table(summary)
