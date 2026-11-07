"""F5-T1-S6: our method as frozen on drive 0047 (KITTI tracking 0020), its own camera motion, no SLAM, scored on the boxes.

Mirrors src/region_score.py --motion own with a KITTI case and a box answer key (D-48); changes nothing in src/. A moving
vehicle is its labelled rectangle (label_02, drawn on the colour camera) moved into the grey left camera by the colour
camera's offset at the box's depth. Moving is D-47's rule from the box probe's own code, scored at each of MOVING_CUTS_M_S.
DontCare rectangles and boxes seen in one picture only are left out of the still world. Stage sheets at MOMENTS_S, 1 m/s.
Run in the container from this folder: PYTHONPATH=~/src python3 s6.py <out folder>
"""

import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "2026-10-31_kitti_s6_boxes"))

import boxes as box_probe
from corners import corner_detector
from experiment import DATASETS, Case, print_table, write_table
from kitti import calibration, stamps_ns
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.regions import region_decision
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND, Recording
from region_score import (
    PROGRESS_EVERY,
    SCORED_GATES,
    SHEET_QUALITY,
    flagged_area,
    nearest_index,
    share_percent,
    summary_rows,
    worst_rows,
)
from region_sheet import stage_sheet

CASE = Case(
    Recording("kitti_drive_0047", DATASETS / "kitti" / "drive_0047"),
    Path.home() / "src" / "settings" / "kitti_2011_10_03_stereo.yaml",
    "",
)
MOMENTS_S = (3.0, 8.0, 22.0, 48.0, 82.0)
MOVING_CUTS_M_S = (0.5, 1.0, 2.0)
SHEET_CUT_M_S = 1.0
DONT_CARE = "DontCare"


class BoxKey:
    """Moving and left-out areas of each picture of drive 0047, in the grey left camera."""

    def __init__(self, shape):
        self.shape = shape
        seconds = np.array(stamps_ns(box_probe.SYNC / "image_00" / "timestamps.txt")) / 1e9
        self.speeds = box_probe.box_speeds(box_probe.boxes(), box_probe.imu_poses(box_probe.raw_oxts()), seconds)
        projection = calibration(box_probe.DAY / "calib_cam_to_cam.txt")
        self.colour_offset_px_m = projection["P_rect_02"][3] - projection["P_rect_00"][3]
        self.rectangles = defaultdict(list)
        for line in (box_probe.TRACKING / "label_02" / f"{box_probe.SEQUENCE}.txt").read_text().splitlines():
            p = line.split()
            self.rectangles[int(p[0])].append((int(p[1]), p[2], *map(float, p[6:10]), float(p[15])))

    def filled(self, mask, left, top, right, bottom):
        height, width = self.shape
        left, right = max(int(np.floor(left)), 0), min(int(np.ceil(right)) + 1, width)
        top, bottom = max(int(np.floor(top)), 0), min(int(np.ceil(bottom)) + 1, height)
        mask[top:bottom, left:right] = True

    def masks(self, frame, cut_m_s):
        moving, left_out = np.zeros(self.shape, dtype=bool), np.zeros(self.shape, dtype=bool)
        for track, kind, left, top, right, bottom, depth_m in self.rectangles.get(frame, []):
            if kind == DONT_CARE:
                # No depth is given for these; at the far range they mark, the offset is under 2 px.
                self.filled(left_out, left, top, right, bottom)
                continue
            shift = self.colour_offset_px_m / depth_m
            speed = self.speeds.get((track, frame))
            if speed is None:
                self.filled(left_out, left - shift, top, right - shift, bottom)
            elif speed > cut_m_s:
                self.filled(moving, left - shift, top, right - shift, bottom)
        return moving, left_out & ~moving


def corner_counts(corners, moving, left_out):
    if not corners:
        return 0, 0
    columns, rows = np.rint(cv2.KeyPoint_convert(corners)).astype(int).T
    kept = ~left_out[rows, columns]
    return int(kept.sum()), int((moving[rows, columns] & kept).sum())


def hidden_shares(area, moving, left_out):
    hidden = CHOSEN_HIDING.hidden_area(area)
    still = ~CHOSEN_HIDING.hidden_area(moving) & ~left_out
    return share_percent((hidden & moving).sum(), moving.sum()), share_percent((hidden & still).sum(), still.sum())


def detected(detector, picture):
    return detector.detect(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))


def picture_rows(rig, detector, motion, key, frame_of, start_ns, frames, pictures_folder=None):
    recording = CASE.recording
    first, second = frames[-2], frames[-1]
    pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
    motions = point_motions(rig, detector, pair, first, second, motion.refit)
    motion.after_test(motions, first, second)
    window = window_motions(rig, detector, motion, frames)
    window_picture, first_picture, picture = (
        rig.straightened(cv2.imread(str(recording.image_file(LEFT_CAMERA, frame.stamp_ns))), LEFT_CAMERA)
        for frame in (frames[0], first, second)
    )
    decision = region_decision(second, motions)
    window_decision = region_decision(second, window)
    areas = {
        "no_gate": np.zeros(second.left.shape, dtype=bool),
        "their_gate": flagged_area(motions, second),
        "ours": decision.area,
        "ours_window": window_decision.area,
    }
    found = {gate: detected(detector, CHOSEN_HIDING.hide(picture, area)) for gate, area in areas.items()}
    frame = frame_of[second.stamp_ns]
    time_s = (second.stamp_ns - start_ns) / NANOSECONDS_PER_SECOND

    rows = {}
    for cut in MOVING_CUTS_M_S:
        moving, left_out = key.masks(frame, cut)
        row = {
            "recording": recording.name,
            "time_s": f"{time_s:.2f}",
            "frame": frame,
            "car_pixels_percent": share_percent(moving.sum(), moving.size),
        }
        found_here = {**found, "labels": detected(detector, CHOSEN_HIDING.hide(picture, moving))}
        for gate, corners in found_here.items():
            row[f"{gate}_corners"], row[f"{gate}_on_cars"] = corner_counts(corners, moving, left_out)
        for gate in SCORED_GATES:
            row[f"{gate}_car_hidden_percent"], row[f"{gate}_still_hidden_percent"] = hidden_shares(areas[gate], moving, left_out)
        rows[cut] = row
        if pictures_folder is None or cut != SHEET_CUT_M_S:
            continue
        sheets = {
            "pair": stage_sheet(
                first_picture, picture, first, second, motions, decision, moving, detector,
                (row["ours_car_hidden_percent"], row["ours_still_hidden_percent"]),
            ),
            "window": stage_sheet(
                window_picture, picture, frames[0], second, window, window_decision, moving, detector,
                (row["ours_window_car_hidden_percent"], row["ours_window_still_hidden_percent"]),
                first_title=f"{WINDOW_PICTURES} pictures back: corners found",
                followed_words=f"followed through all {WINDOW_PICTURES} pictures, each step there and back within 1 px",
                test_title=f"The test over {WINDOW_PICTURES} pictures",
            ),
        }
        for name, sheet in sheets.items():
            check_file = pictures_folder / f"{recording.name}_{time_s:06.2f}s_{name}.jpg"
            cv2.imwrite(str(check_file), sheet, [cv2.IMWRITE_JPEG_QUALITY, SHEET_QUALITY])
    return rows


def moving_hidden_mean(rows, gate):
    shares = [float(row[f"{gate}_car_hidden_percent"]) for row in rows if row[f"{gate}_car_hidden_percent"]]
    return f"{np.mean(shares):.1f}" if shares else ""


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
    frame_of = {stamp_ns: frame for frame, stamp_ns in enumerate(stamps)}
    sheet_stamps = {stamps[nearest_index(stamps, at_s)] for at_s in MOMENTS_S}
    key = BoxKey(cv2.imread(str(CASE.recording.image_file(LEFT_CAMERA, stamps[0])), cv2.IMREAD_GRAYSCALE).shape)

    rows, motion = defaultdict(list), None
    for frames in stereo_windows(rig, CASE.recording, stamps, WINDOW_PICTURES, covers):
        if motion is None:
            motion = chained_own_motion(imu, rig, detector, frames)
        sheet_folder = pictures_folder if frames[-1].stamp_ns in sheet_stamps else None
        for cut, row in picture_rows(rig, detector, motion, key, frame_of, stamps[0], frames, sheet_folder).items():
            rows[cut].append(row)
        if len(rows[SHEET_CUT_M_S]) % PROGRESS_EVERY == 0:
            print(f"{CASE.recording.name}: {len(rows[SHEET_CUT_M_S])} pictures, {time.monotonic() - started:.0f} s", flush=True)

    summary, worst = [], []
    for cut, cut_rows in rows.items():
        write_table(out_folder / f"pictures_{cut:g}_m_s.csv", cut_rows)
        for row in summary_rows(CASE.recording, cut_rows):
            gate = row["gate"]
            hidden = moving_hidden_mean(cut_rows, gate) if gate in SCORED_GATES else ""
            summary.append({"moving_over_m_s": f"{cut:g}", **row, "moving_hidden_percent_mean": hidden})
        worst += [{"moving_over_m_s": f"{cut:g}", **row} for row in worst_rows(CASE.recording, cut_rows)]
    write_table(out_folder / "summary.csv", summary)
    write_table(out_folder / "worst.csv", worst)
    print(f"{CASE.recording.name}: {len(rows[SHEET_CUT_M_S])} pictures in {time.monotonic() - started:.0f} s\n")
    print_table(summary)


if __name__ == "__main__":
    main()
