import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ORB_SLAM3_FOLDER = Path.home() / "ORB_SLAM3"
STEREO_INERTIAL_PROGRAM = ORB_SLAM3_FOLDER / "Examples" / "Stereo-Inertial" / "stereo_inertial_euroc"
STEREO_PROGRAM = ORB_SLAM3_FOLDER / "Examples" / "Stereo" / "stereo_euroc"
VOCABULARY = ORB_SLAM3_FOLDER / "Vocabulary" / "ORBvoc.txt"
EUROC_SETTINGS = ORB_SLAM3_FOLDER / "Examples" / "Stereo-Inertial" / "EuRoC.yaml"

TRAJECTORY_LABEL = "run"
NO_WINDOWS = {"PANGOLIN_WINDOW_URI": "headless://"}
STARTUP_ALLOWANCE_S = 90
PLAYBACK_SLACK = 1.5
LOG_LINES_SHOWN = 15


@dataclass(frozen=True)
class SlamRun:
    folder: Path
    timed_out: bool

    @property
    def trajectory_file(self):
        return self.folder / f"f_{TRAJECTORY_LABEL}.txt"

    @property
    def wrote_trajectory(self):
        return self.trajectory_file.is_file() and self.trajectory_file.stat().st_size > 0


def crash_report(run_folder, log_file):
    last_lines = log_file.read_text(errors="replace").splitlines()[-LOG_LINES_SHOWN:]
    return (
        f"ORB-SLAM3 stopped before the recording was played through and wrote no path: {run_folder}\n"
        "This is a crash, not a lost run. See 'Before a timed run' in README.md.\n"
        "Last lines of its log:\n" + "\n".join(last_lines)
    )


def run_stereo_inertial(recording, settings_file, run_folder):
    return _run_program(STEREO_INERTIAL_PROGRAM, recording, settings_file, run_folder)


def run_stereo(recording, settings_file, run_folder):
    return _run_program(STEREO_PROGRAM, recording, settings_file, run_folder)


def _run_program(program, recording, settings_file, run_folder):
    run_folder.mkdir(parents=True)
    timestamps_file = run_folder / "timestamps.txt"
    timestamps_file.write_text("".join(f"{timestamp}\n" for timestamp in recording.image_timestamps_ns()))

    command = [
        str(program),
        str(VOCABULARY),
        str(settings_file),
        str(recording.folder),
        str(timestamps_file),
        TRAJECTORY_LABEL,
    ]
    timeout_s = recording.duration_s * PLAYBACK_SLACK + STARTUP_ALLOWANCE_S
    timed_out = False
    log_file = run_folder / "orb_slam3.log"
    started = time.monotonic()
    with open(log_file, "w") as log:
        try:
            subprocess.run(
                command,
                cwd=run_folder,
                env={**os.environ, **NO_WINDOWS},
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            timed_out = True
    slam_run = SlamRun(run_folder, timed_out)
    stopped_early = time.monotonic() - started < recording.duration_s
    if stopped_early and not slam_run.trajectory_file.is_file():
        raise SystemExit(crash_report(run_folder, log_file))
    return slam_run
