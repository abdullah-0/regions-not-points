"""F6-T5: the paper's three figures, drawn from real frames with the method's own code; changes nothing in src/.

1. The refill effect: one crowded parking lot mid picture as ORB-SLAM3 is given it, with no mask, with Dynam-SLAM's test,
   and with ours (5 pictures), each with the corners ORB-SLAM3 finds again. True motion, as in the paper's Table 3.
2. The pipeline: the same picture through each stage of ours.
3. KITTI drive 0047 at 48 s: our mask from our own motion beside the one from the true motion.
Run in the container from this folder: PYTHONPATH=~/src python3 figures.py <out folder>
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from corners import corner_detector
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.regions import region_decision
from ours.window_test import WINDOW_PICTURES, window_motions
from region_gate import CASES
from region_score import car_mask, flagged_area, window_frames
from motion_gate.labels import moving_labels
from region_sheet import depth_picture

PARKING_LOT_MID_S = 44.0
KITTI_S = 48.0
JPEG_QUALITY = 92
# BGR. Corners on a moving car, corners elsewhere, the mask's edge, a moving call, a still call.
ON_CAR = (40, 140, 255)
ELSEWHERE = (90, 220, 60)
MASK_EDGE = (255, 80, 200)
MOVING = (60, 60, 255)
STILL = (90, 220, 60)
GAP_PX = 8


def case_named(name):
    return next(case for case in CASES if case.recording.name == name)


def colour_picture(rig, recording, stamp_ns):
    return rig.straightened(cv2.imread(str(recording.image_file(LEFT_CAMERA, stamp_ns))), LEFT_CAMERA)


def edge(panel, area, colour=MASK_EDGE):
    contours, _ = cv2.findContours(area.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(panel, contours, -1, colour, 2, cv2.LINE_AA)


def dots(panel, points_px, colour, radius=3):
    for x, y in np.rint(points_px).astype(int):
        cv2.circle(panel, (int(x), int(y)), radius, colour, -1, cv2.LINE_AA)


def given_to_slam(detector, picture, area, car):
    """The picture ORB-SLAM3 is given, the mask's edge, and the corners it finds again, on the car or not."""
    hidden = CHOSEN_HIDING.hidden_area(area)
    panel = CHOSEN_HIDING.hide(picture, area)
    corners = detector.detect(cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY))
    points = cv2.KeyPoint_convert(corners) if corners else np.zeros((0, 2))
    columns, rows = np.rint(points).astype(int).T if len(points) else (np.array([], int), np.array([], int))
    on_car = car[rows, columns] if len(points) else np.zeros(0, bool)
    if hidden.any():
        edge(panel, hidden)
    dots(panel, points[~on_car], ELSEWHERE)
    dots(panel, points[on_car], ON_CAR)
    return panel, int(on_car.sum()), len(points)


def lettered(panel, letter):
    out = panel.copy()
    for colour, width in (((0, 0, 0), 9), ((255, 255, 255), 3)):
        cv2.putText(out, f"({letter})", (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.8, colour, width, cv2.LINE_AA)
    return out


def grid(panels, columns):
    height, width = panels[0].shape[:2]
    rows = -(-len(panels) // columns)
    sheet = np.full((rows * height + (rows - 1) * GAP_PX, columns * width + (columns - 1) * GAP_PX, 3), 255, np.uint8)
    for index, panel in enumerate(panels):
        row, column = divmod(index, columns)
        top, left = row * (height + GAP_PX), column * (width + GAP_PX)
        sheet[top:top + height, left:left + width] = lettered(panel, "abcdefgh"[index])
    return sheet


def pieces_picture(pieces):
    palette = np.random.default_rng(7).integers(60, 256, size=(pieces.max() + 1, 3), dtype=np.uint8)
    palette[0] = 0
    return palette[pieces]


def call_picture(picture, points_px, calls):
    panel = (picture * 0.55).astype(np.uint8)
    dots(panel, points_px[~calls], STILL)
    dots(panel, points_px[calls], MOVING)
    return panel


def parking_lot_figures(out):
    case = case_named("viode_parking_lot_mid")
    recording = case.recording
    rig, detector = stereo_rig(case.settings_file), corner_detector(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    stamps = recording.image_timestamps_ns()
    frames = window_frames(rig, recording, truth, stamps, PARKING_LOT_MID_S)
    first, second = frames[-2], frames[-1]
    picture = colour_picture(rig, recording, second.stamp_ns)
    car = car_mask(moving_labels(recording), second.stamp_ns, second.left.shape)

    pair = point_motions(rig, detector, truth.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
    window = window_motions(rig, detector, truth, frames)
    decision = region_decision(second, window)
    panels, counts = [], []
    for area in (np.zeros(car.shape, bool), flagged_area(pair, second), decision.area):
        panel, on_car, found = given_to_slam(detector, picture, area, car)
        panels.append(panel)
        counts.append(f"{on_car} of {found}")
    cv2.imwrite(str(out / "fig1_refill.jpg"), grid(panels, 3), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    print("figure 1, corners on moving cars (none, Dynam-SLAM's test, ours):", ", ".join(counts))

    stages = [
        picture,
        depth_picture(second.disparity_px),
        pieces_picture(decision.pieces),
        call_picture(picture, decision.points_px, decision.test_calls),
        call_picture(picture, decision.points_px, decision.voted_calls),
        given_to_slam(detector, picture, decision.area, car)[0],
    ]
    cv2.imwrite(str(out / "fig2_pipeline.jpg"), grid(stages, 3), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    print("figure 2: corners tested", len(decision.points_px), "called moving", int(decision.test_calls.sum()),
          "after the vote", int(decision.voted_calls.sum()))


def kitti_figure(out):
    case = case_named("kitti_drive_0047")
    recording = case.recording
    rig, detector = stereo_rig(case.settings_file), corner_detector(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    rows = imu_rows(recording)
    stamps = recording.image_timestamps_ns()
    seconds = (np.array(stamps) - stamps[0]) / 1e9
    target_ns = stamps[int(np.argmin(np.abs(seconds - KITTI_S)))]
    covers = lambda stamp_ns: truth.covers(stamp_ns) and rows.covers(stamp_ns)
    motion, own_area = None, None
    # Our own motion must step through every pair from the start, as region_gate.area_masks does.
    for frames in stereo_windows(rig, recording, stamps, WINDOW_PICTURES, covers):
        first, second = frames[-2], frames[-1]
        if motion is None:
            motion = chained_own_motion(rows, rig, detector, frames)
        pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
        motion.after_test(point_motions(rig, detector, pair, first, second, motion.refit), first, second)
        if second.stamp_ns == target_ns:
            own_area = region_decision(second, window_motions(rig, detector, motion, frames)).area
            true_area = region_decision(second, window_motions(rig, detector, truth, frames)).area
            break
    picture = colour_picture(rig, recording, target_ns)
    no_car = np.zeros(own_area.shape, bool)
    panels = [given_to_slam(detector, picture, area, no_car)[0] for area in (own_area, true_area)]
    cv2.imwrite(str(out / "fig3_kitti.jpg"), grid(panels, 1), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    hidden = [f"{CHOSEN_HIDING.hidden_area(area).mean() * 100:.1f}%" for area in (own_area, true_area)]
    print("figure 3, share of the picture hidden (own motion, true motion):", ", ".join(hidden))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    parking_lot_figures(out)
    kitti_figure(out)
