import time
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from baseline_viode import CASES
from corners import corner_detector
from experiment import argument_parser, print_table, selected_cases, start_session, write_table
from motion_gate.camera_motion import ImuMotion, TrueMotion, imu_rows, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import CUT_OFFS, tested_pairs
from motion_gate.stereo import LEFT_CAMERA, stereo_rig

STILL_SCENE = "euroc_mh_01_easy"
BANDS_M = {"under_5m": (0, 5), "5_to_10m": (5, 10), "10_to_20m": (10, 20), "beyond_20m": (20, np.inf)}
NO_DEPTH = "no_depth"
ALL = "all"
FRAME_CONFIDENCE = 99
MOTIONS = ("true", "imu")
CROWDED = 0.5
WORST_SHARE_PERCENT = 95


def on_moving_car(labels, stamp_ns, points_px):
    if labels is None:
        return np.zeros(len(points_px), dtype=bool)
    columns, rows = np.rint(points_px).astype(int).T
    return labels.mask(LEFT_CAMERA, stamp_ns)[rows, columns]


def band_names(motions):
    depth_m = np.where(motions.tested, motions.first_depth_m, np.nan)
    names = np.full(len(depth_m), NO_DEPTH, dtype=object)
    for name, (near, far) in BANDS_M.items():
        names[(depth_m >= near) & (depth_m < far)] = name
    return names


def band_counts(in_band, moving, motions):
    counts = Counter(points=int(in_band.sum()), moving=int((in_band & moving).sum()))
    for confidence in CUT_OFFS:
        flagged = in_band & motions.flagged(confidence)
        counts[f"flagged_{confidence}"] = int(flagged.sum())
        counts[f"hits_{confidence}"] = int((flagged & moving).sum())
    return counts


def ratio(part, whole):
    return f"{part / whole:.3f}" if whole else ""


def percent(part, whole):
    return f"{part / whole * 100:.1f}" if whole else ""


def summary_row(recording, motion_name, pairs, band, counts):
    row = {
        "recording": recording.name,
        "motion": motion_name,
        "band": band,
        "pairs": pairs,
        "points": counts["points"],
        "moving": counts["moving"],
    }
    still = counts["points"] - counts["moving"]
    for confidence in CUT_OFFS:
        flagged, hits = counts[f"flagged_{confidence}"], counts[f"hits_{confidence}"]
        row |= {
            f"flagged_{confidence}": flagged,
            f"recall_{confidence}": ratio(hits, counts["moving"]),
            f"precision_{confidence}": ratio(hits, flagged),
            f"f1_{confidence}": ratio(2 * hits, counts["moving"] + flagged),
            f"false_alarm_percent_{confidence}": percent(flagged - hits, still),
        }
    return row


def motion_errors(estimated, true):
    turn_error = Rotation.from_matrix(true[:3, :3].T @ estimated[:3, :3]).magnitude()
    return np.degrees(turn_error), np.linalg.norm(estimated[:3, 3] - true[:3, 3]) * 100


def frame_row(recording, stamp_ns, moving, motions, refreshed, errors):
    flagged = motions.flagged(FRAME_CONFIDENCE)
    turn_error_deg, shift_error_cm = errors
    return {
        "recording": recording.name,
        "stamp_ns": stamp_ns,
        "points": len(moving),
        "tested": int(motions.tested.sum()),
        "moving": int(moving.sum()),
        f"flagged_{FRAME_CONFIDENCE}": int(flagged.sum()),
        f"hits_{FRAME_CONFIDENCE}": int((flagged & moving).sum()),
        "refreshed": int(refreshed),
        "turn_error_deg": f"{turn_error_deg:.4f}",
        "shift_error_cm": f"{shift_error_cm:.2f}",
    }


def longest_without_refresh_s(frames):
    longest, since_ns = 0, None
    for frame in frames:
        if frame["refreshed"]:
            since_ns = None
        else:
            since_ns = frame["stamp_ns"] if since_ns is None else since_ns
            longest = max(longest, frame["stamp_ns"] - since_ns)
    return longest / 1e9


def error_columns(prefix, frames):
    turn = np.array([float(frame["turn_error_deg"]) for frame in frames])
    shift = np.array([float(frame["shift_error_cm"]) for frame in frames])
    if not len(frames):
        return {
            f"{prefix}{name}": "" for name in ("turn_median_deg", "turn_worst_deg", "shift_median_cm", "shift_worst_cm")
        }
    return {
        f"{prefix}turn_median_deg": f"{np.median(turn):.3f}",
        f"{prefix}turn_worst_deg": f"{np.percentile(turn, WORST_SHARE_PERCENT):.3f}",
        f"{prefix}shift_median_cm": f"{np.median(shift):.2f}",
        f"{prefix}shift_worst_cm": f"{np.percentile(shift, WORST_SHARE_PERCENT):.2f}",
    }


def motion_row(recording, frames):
    crowded = [frame for frame in frames if frame["points"] and frame["moving"] / frame["points"] > CROWDED]
    return {
        "recording": recording.name,
        "pairs": len(frames),
        "refreshed_percent": percent(sum(frame["refreshed"] for frame in frames), len(frames)),
        "longest_without_refresh_s": f"{longest_without_refresh_s(frames):.2f}",
        **error_columns("", frames),
        "crowded_pairs": len(crowded),
        **error_columns("crowded_", crowded),
    }


def motion_source(motion_name, recording, rig, truth, start_ns):
    if motion_name == "true":
        return truth
    return ImuMotion(imu_rows(recording), rig.camera_in_body, start_ns)


def score_recording(case, motion_name):
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    labels = None if recording.name == STILL_SCENE else moving_labels(recording)
    stamps = [stamp for stamp in recording.image_timestamps_ns() if truth.covers(stamp)]
    if len(stamps) < 2:
        raise SystemExit(f"{recording.name}: the true path covers fewer than two pictures")
    motion = motion_source(motion_name, recording, rig, truth, stamps[0])
    stamps = [stamp for stamp in stamps if motion.covers(stamp)]

    totals = {band: Counter() for band in [*BANDS_M, NO_DEPTH]}
    frames = []
    for first, second, pair, motions in tested_pairs(rig, detector, motion, recording, stamps):
        errors = motion_errors(pair.first_to_second, truth.first_to_second(first.stamp_ns, second.stamp_ns))
        moving = on_moving_car(labels, first.stamp_ns, motions.first_px)
        bands = band_names(motions)
        for band, counts in totals.items():
            counts.update(band_counts(bands == band, moving, motions))
        frames.append(frame_row(recording, first.stamp_ns, moving, motions, motion.refreshed, errors))

    pairs = len(frames)
    everything = sum(totals.values(), Counter())
    summary = [
        summary_row(recording, motion_name, pairs, band, counts)
        for band, counts in [*totals.items(), (ALL, everything)]
    ]
    return frames, summary, motion_row(recording, frames)


if __name__ == "__main__":
    parser = argument_parser()
    parser.add_argument("--motion", choices=MOTIONS, default="true")
    arguments = parser.parse_args()
    cases = selected_cases(CASES, arguments.only)
    session_folder = start_session("point_test_score")

    frames, summary, motion = [], [], []
    for case in cases:
        started = time.monotonic()
        recording_frames, recording_summary, recording_motion = score_recording(case, arguments.motion)
        frames += recording_frames
        summary += recording_summary
        motion.append(recording_motion)
        write_table(session_folder / "frames.csv", frames)
        write_table(session_folder / "summary.csv", summary)
        if arguments.motion != "true":
            write_table(session_folder / "motion.csv", motion)
        print(f"{case.recording.name}: {len(recording_frames)} picture pairs in {time.monotonic() - started:.0f} s")

    print()
    print_table(summary)
    if arguments.motion != "true":
        print()
        print_table(motion)
