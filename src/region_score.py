import time

import cv2
import numpy as np

from baseline_viode import CASES
from corners import corner_detector, corners_on
from experiment import argument_parser, print_table, selected_cases, start_session, write_table
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.labels import moving_labels
from motion_gate.point_test import GATE_CONFIDENCE, FlaggedMasks, point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.regions import region_decision
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND
from region_gate import MOTIONS
from region_sheet import stage_sheet

STILL_SCENE = "euroc_mh_01_easy"
GATES = ("no_gate", "their_gate", "ours", "ours_window", "labels")
SCORED_GATES = ("their_gate", "ours", "ours_window")
WORST_GATES = ("ours", "ours_window")
SHEET_QUALITY = 85
CROWDED_SHARE = 0.5
WORST_COUNT = 10
MUCH_STILL_HIDDEN_PERCENT = 20
PROGRESS_EVERY = 100


def share_percent(part, whole):
    return f"{part / whole * 100:.1f}" if whole else ""


def nearest_index(stamps, at_s):
    return min(range(WINDOW_PICTURES - 1, len(stamps)), key=lambda index: abs(stamps[index] - stamps[0] - at_s * NANOSECONDS_PER_SECOND))


def car_mask(labels, stamp_ns, shape):
    return np.zeros(shape, dtype=bool) if labels is None else labels.mask(LEFT_CAMERA, stamp_ns)


def flagged_area(motions, second):
    flagged_px = motions.second_px[motions.flagged(GATE_CONFIDENCE)]
    points = FlaggedMasks(second.left.shape, {(LEFT_CAMERA, second.stamp_ns): flagged_px})
    return points.mask(LEFT_CAMERA, second.stamp_ns)


def corner_counts(detector, picture, car):
    corners = detector.detect(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    return len(corners), corners_on(car, corners)


def hidden_shares(area, car):
    hidden = CHOSEN_HIDING.hidden_area(area)
    still = ~CHOSEN_HIDING.hidden_area(car)
    return share_percent((hidden & car).sum(), car.sum()), share_percent((hidden & still).sum(), still.sum())


def window_frames(rig, recording, motion, stamps, at_s):
    index = nearest_index(stamps, at_s)
    window_stamps = stamps[index - WINDOW_PICTURES + 1:index + 1]
    if not all(motion.covers(stamp_ns) for stamp_ns in window_stamps):
        raise SystemExit(f"{recording.name}: the true path does not cover the pictures up to {at_s} s")
    return [stereo_frame(rig, recording, stamp_ns) for stamp_ns in window_stamps]


def picture_row(case, rig, detector, motion, labels, start_ns, frames, pictures_folder=None):
    recording = case.recording
    first, second = frames[-2], frames[-1]
    pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
    motions = point_motions(rig, detector, pair, first, second, motion.refit)
    motion.after_test(motions, first, second)
    window = window_motions(rig, detector, motion, frames)
    window_picture, first_picture, picture = (
        rig.straightened(cv2.imread(str(recording.image_file(LEFT_CAMERA, frame.stamp_ns))), LEFT_CAMERA)
        for frame in (frames[0], first, second)
    )
    car = car_mask(labels, second.stamp_ns, second.left.shape)
    decision = region_decision(second, motions)
    window_decision = region_decision(second, window)
    areas = {
        "no_gate": np.zeros(car.shape, dtype=bool),
        "their_gate": flagged_area(motions, second),
        "ours": decision.area,
        "ours_window": window_decision.area,
        "labels": car,
    }

    time_s = (second.stamp_ns - start_ns) / NANOSECONDS_PER_SECOND
    row = {"recording": recording.name, "time_s": f"{time_s:.2f}", "car_pixels_percent": share_percent(car.sum(), car.size)}
    for gate, area in areas.items():
        row[f"{gate}_corners"], row[f"{gate}_on_cars"] = corner_counts(detector, CHOSEN_HIDING.hide(picture, area), car)
    for gate in SCORED_GATES:
        row[f"{gate}_car_hidden_percent"], row[f"{gate}_still_hidden_percent"] = hidden_shares(areas[gate], car)
    if pictures_folder is None:
        return row

    sheets = {
        "pair": stage_sheet(
            first_picture, picture, first, second, motions, decision, car, detector,
            (row["ours_car_hidden_percent"], row["ours_still_hidden_percent"]),
        ),
        "window": stage_sheet(
            window_picture, picture, frames[0], second, window, window_decision, car, detector,
            (row["ours_window_car_hidden_percent"], row["ours_window_still_hidden_percent"]),
            first_title=f"{WINDOW_PICTURES} pictures back: corners found",
            followed_words=f"followed through all {WINDOW_PICTURES} pictures, each step there and back within 1 px",
            test_title=f"The test over {WINDOW_PICTURES} pictures",
        ),
    }
    for name, sheet in sheets.items():
        check_file = pictures_folder / f"{recording.name}_{time_s:06.2f}s_{name}.jpg"
        cv2.imwrite(str(check_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, SHEET_QUALITY])
    return row


def crowded(row):
    return int(row["no_gate_on_cars"]) > CROWDED_SHARE * int(row["no_gate_corners"])


def still_corners_mean(rows, gate):
    if not rows:
        return ""
    return f"{np.mean([int(row[f'{gate}_corners']) - int(row[f'{gate}_on_cars']) for row in rows]):.0f}"


def on_cars_percent(rows, gate):
    on_cars = sum(int(row[f"{gate}_on_cars"]) for row in rows)
    return share_percent(on_cars, sum(int(row[f"{gate}_corners"]) for row in rows))


def summary_rows(recording, rows):
    crowded_rows = [row for row in rows if crowded(row)]
    with_car = [row for row in rows if float(row["car_pixels_percent"]) > 0]
    summary = []
    for gate in GATES:
        still = [float(row[f"{gate}_still_hidden_percent"]) for row in rows] if gate in SCORED_GATES else []
        summary.append({
            "recording": recording.name,
            "gate": gate,
            "pictures": len(rows),
            "crowded_pictures": len(crowded_rows),
            "on_cars_percent_crowded": on_cars_percent(crowded_rows, gate),
            "corners_mean_crowded": f"{np.mean([int(row[f'{gate}_corners']) for row in crowded_rows]):.0f}" if crowded_rows else "",
            "on_cars_percent_with_car": on_cars_percent(with_car, gate),
            "still_corners_mean_crowded": still_corners_mean(crowded_rows, gate),
            "still_corners_mean_with_car": still_corners_mean(with_car, gate),
            "still_hidden_percent_mean": f"{np.mean(still):.1f}" if still else "",
            "still_hidden_percent_worst": f"{max(still):.1f}" if still else "",
            f"pictures_over_{MUCH_STILL_HIDDEN_PERCENT}_percent_still_hidden": sum(value > MUCH_STILL_HIDDEN_PERCENT for value in still) if still else "",
        })
    return summary


def worst_rows(recording, rows):
    worst = []
    for gate in WORST_GATES:
        for measure in ("on_cars", "still_hidden_percent"):
            column = f"{gate}_{measure}"
            ranked = sorted(rows, key=lambda row: float(row[column]), reverse=True)[:WORST_COUNT]
            worst += [
                {"recording": recording.name, "gate": gate, "measure": measure, "rank": rank, "time_s": row["time_s"], "value": row[column]}
                for rank, row in enumerate(ranked, start=1)
            ]
    return worst


if __name__ == "__main__":
    parser = argument_parser()
    parser.add_argument("--at", nargs="+", type=float, metavar="SECONDS")
    parser.add_argument("--motion", choices=MOTIONS, default="true")
    arguments = parser.parse_args()
    cases = selected_cases(CASES, arguments.only)
    session_folder = start_session("region_score" if arguments.motion == "true" else "region_score_own_motion")
    pictures_folder = None
    if arguments.at:
        pictures_folder = session_folder / "pictures"
        pictures_folder.mkdir()

    rows, summary, worst = [], [], []
    for case in cases:
        started = time.monotonic()
        rig = stereo_rig(case.settings_file)
        detector = corner_detector(case.settings_file)
        truth = TrueMotion(true_path(case.recording), rig.camera_in_body)
        imu = imu_rows(case.recording) if arguments.motion == "own" else None
        covers = truth.covers if imu is None else (lambda stamp_ns: truth.covers(stamp_ns) and imu.covers(stamp_ns))
        motion = truth if imu is None else None
        labels = None if case.recording.name == STILL_SCENE else moving_labels(case.recording)
        stamps = case.recording.image_timestamps_ns()
        # Our own motion moves pair by pair from the start, so it scores every picture and --at only picks the sheets.
        every_picture = imu is not None or not arguments.at
        if every_picture:
            windows = stereo_windows(rig, case.recording, stamps, WINDOW_PICTURES, covers)
        else:
            windows = (window_frames(rig, case.recording, truth, stamps, at_s) for at_s in arguments.at)
        sheet_stamps = {stamps[nearest_index(stamps, at_s)] for at_s in arguments.at or ()}

        case_rows = []
        for frames in windows:
            if motion is None:
                motion = chained_own_motion(imu, rig, detector, frames)
            sheet_folder = pictures_folder if frames[-1].stamp_ns in sheet_stamps else None
            case_rows.append(picture_row(case, rig, detector, motion, labels, stamps[0], frames, sheet_folder))
            if every_picture and len(case_rows) % PROGRESS_EVERY == 0:
                print(f"{case.recording.name}: {len(case_rows)} pictures, {time.monotonic() - started:.0f} s")
        rows += case_rows
        write_table(session_folder / "pictures.csv", rows)
        if every_picture:
            summary += summary_rows(case.recording, case_rows)
            worst += worst_rows(case.recording, case_rows)
            write_table(session_folder / "summary.csv", summary)
            write_table(session_folder / "worst.csv", worst)
        print(f"{case.recording.name}: {len(case_rows)} pictures in {time.monotonic() - started:.0f} s")

    print()
    print_table(summary if summary else rows)
