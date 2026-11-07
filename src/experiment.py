import argparse
import csv
import itertools
import shutil
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from motion_gate.stereo import stereo_rig
from orb_slam3 import SlamRun, run_stereo, run_stereo_inertial
from recording import Recording
from scoring import Score, score_run

DATASETS = Path.home() / "datasets"
RESULTS = Path.home() / "results"
VIODE_SETTINGS = Path(__file__).parent / "settings" / "viode_stereo_inertial.yaml"
VIODE_PLACES = ("parking_lot", "city_day")
VIODE_LEVELS = ("none", "low", "mid", "high")
RUNS_PER_RECORDING = 5
LOST = "lost"


@dataclass(frozen=True)
class Case:
    recording: Recording
    settings_file: Path
    published: str
    two_cameras: bool = False
    rig_settings_file: Path | None = None


@dataclass(frozen=True)
class ScoredRun:
    slam_run: SlamRun
    score: Score


def viode_recording(place, level):
    return Recording(f"viode_{place}_{level}", DATASETS / "viode" / place / level)


def viode_recordings():
    return [viode_recording(place, level) for place in VIODE_PLACES for level in VIODE_LEVELS]


def argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=[])
    return parser


def slam_argument_parser():
    parser = argument_parser()
    parser.add_argument("--runs", type=int, default=RUNS_PER_RECORDING)
    return parser


def selected_cases(cases, names):
    known = {case.recording.name: case for case in cases}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise SystemExit(f"Unknown recording: {', '.join(unknown)}. Known: {', '.join(known)}")
    selected = [known[name] for name in names] if names else cases
    missing = [case.recording.name for case in selected if not case.recording.ground_truth_file.is_file()]
    if missing:
        raise SystemExit(f"Recording not on disk: {', '.join(missing)}")
    return selected


def start_session(experiment_name):
    experiment_folder = RESULTS / experiment_name
    experiment_folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    # Two runs started in the same second get stamp, stamp_2, ...; mkdir claims a name atomically.
    for attempt in itertools.count(1):
        session_folder = experiment_folder / (stamp if attempt == 1 else f"{stamp}_{attempt}")
        try:
            session_folder.mkdir()
            break
        except FileExistsError:
            continue
    print(f"Results in {session_folder}")
    return session_folder


@contextmanager
def gated_recordings_folder(session_folder, keep):
    folder = session_folder / "runs" / "_recordings"
    try:
        yield folder
    finally:
        if not keep:
            shutil.rmtree(folder, ignore_errors=True)


def metres(value):
    return "" if value is None else f"{value:.3f}"


def run_folder(case, run_number, session_folder):
    return session_folder / "runs" / f"{case.recording.name}_{run_number}"


def run_case(case, run_count, session_folder):
    run_slam = run_stereo if case.two_cameras else run_stereo_inertial
    rig_settings_file = case.rig_settings_file or case.settings_file
    camera_in_body = stereo_rig(rig_settings_file).camera_in_body if case.two_cameras else None
    scored_runs = []
    for run_number in range(1, run_count + 1):
        slam_run = run_slam(case.recording, case.settings_file, run_folder(case, run_number, session_folder))
        score = score_run(slam_run, case.recording, camera_in_body)
        scored_runs.append(ScoredRun(slam_run, score))
        outcome = LOST if score.lost else f"ATE {metres(score.ate_rmse_m)} m"
        print(
            f"{case.recording.name} run {run_number}/{run_count}: {outcome}, "
            f"{score.tracked_fraction:.1%} of frames tracked"
            + (", timed out" if slam_run.timed_out else "")
        )
    return scored_runs


def run_rows(case, scored_runs):
    return [
        {
            "recording": case.recording.name,
            "run": run_number,
            "tracked_fraction": f"{scored.score.tracked_fraction:.4f}",
            "ate_rmse_m": metres(scored.score.ate_rmse_m),
            "lost": int(scored.score.lost),
            "timed_out": int(scored.slam_run.timed_out),
        }
        for run_number, scored in enumerate(scored_runs, start=1)
    ]


def summary_row(case, scored_runs):
    errors = [scored.score.ate_rmse_m for scored in scored_runs if not scored.score.lost]
    return {
        "recording": case.recording.name,
        "runs": len(scored_runs),
        "lost": len(scored_runs) - len(errors),
        "timed_out": sum(scored.slam_run.timed_out for scored in scored_runs),
        "median_ate_m": metres(statistics.median(errors)) if errors else LOST,
        "min_ate_m": metres(min(errors)) if errors else "",
        "max_ate_m": metres(max(errors)) if errors else "",
        "published": case.published,
    }


def write_table(file, rows):
    with open(file, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows):
    columns = list(rows[0])
    widths = [max(len(column), *(len(str(row[column])) for row in rows)) for column in columns]
    for cells in [columns, *([row[column] for column in columns] for row in rows)]:
        print("  ".join(str(cell).ljust(width) for cell, width in zip(cells, widths)))


def run_cases(cases, run_count, session_folder):
    runs, summary = [], []
    for case in cases:
        scored_runs = run_case(case, run_count, session_folder)
        runs += run_rows(case, scored_runs)
        summary.append(summary_row(case, scored_runs))
        write_table(session_folder / "runs.csv", runs)
        write_table(session_folder / "summary.csv", summary)

    print()
    print_table(summary)
