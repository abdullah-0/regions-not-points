"""One picture after each step of our method, KITTI drive 01 at one moment, our own camera motion, method as in src/.

Steps: 0 camera motion, 1 corners, 2 followed, 3 depth, 4 test, 5 pieces, 6 vote, 7 spread, 8 grow and blur.
Our own motion steps pair by pair from the start of the drive, as in region_score.py --motion own; changes nothing in src/.
Run in the container: PYTHONPATH=~/src:~/results/probes/2026-10-23_kitti_s3 python3 phases.py <seconds>
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from corners import corner_detector
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.point_test import GATE_CONFIDENCE, point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_rig, stereo_windows
from ours.layers import FLOOR
from ours.own_motion import chained_own_motion
from ours.regions import CLAMPED_PX, depth_jumps, region_decision
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND
from region_score import nearest_index
from region_sheet import (
    BACKGROUND, FILL, FOUND, INK, MOVING, MUTED, NEAREST_MOVING, ON_CAR, OUTLINE, STILL, UNTESTED,
    depth_picture, dimmed, dots, pixel, rings, shaded,
)
from s3 import CASE

CAPTION_PX = 74
CLAMPED = (255, 0, 255)
LAYER = (80, 200, 80)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def captioned(panel, title, detail):
    strip = np.full((CAPTION_PX, panel.shape[1], 3), BACKGROUND, dtype=np.uint8)
    cv2.putText(strip, title, (14, 30), FONT, 0.9, INK, 2, cv2.LINE_AA)
    cv2.putText(strip, detail, (14, 61), FONT, 0.6, MUTED, 1, cv2.LINE_AA)
    return np.vstack([strip, panel])


def projected(rig, positions_m):
    with np.errstate(divide="ignore", invalid="ignore"):
        columns = rig.focal_x_px * positions_m[:, 0] / positions_m[:, 2] + rig.centre_x_px
        rows = rig.focal_y_px * positions_m[:, 1] / positions_m[:, 2] + rig.centre_y_px
    return np.column_stack([columns, rows])


def lines(panel, starts, ends, colour):
    for start, end in zip(starts, ends):
        if np.isfinite(end).all() and np.abs(end).max() < 1e5:
            cv2.line(panel, pixel(start), pixel(end), colour, 1, cv2.LINE_AA)


def motion_words(first_to_second):
    turn_deg = np.degrees(Rotation.from_matrix(first_to_second[:3, :3]).magnitude())
    return f"{np.linalg.norm(first_to_second[:3, 3]):.2f} m and {turn_deg:.2f} deg"


def main():
    at_s = float(sys.argv[1])
    out_folder = Path(f"{at_s:06.2f}s")
    out_folder.mkdir(exist_ok=True)
    rig = stereo_rig(CASE.settings_file)
    detector = corner_detector(CASE.settings_file)
    truth = TrueMotion(true_path(CASE.recording), rig.camera_in_body)
    imu = imu_rows(CASE.recording)
    covers = lambda stamp_ns: truth.covers(stamp_ns) and imu.covers(stamp_ns)
    stamps = CASE.recording.image_timestamps_ns()
    target_ns = stamps[nearest_index(stamps, at_s)]

    motion = None
    for frames in stereo_windows(rig, CASE.recording, stamps, WINDOW_PICTURES, covers):
        if motion is None:
            motion = chained_own_motion(imu, rig, detector, frames)
        first, second = frames[-2], frames[-1]
        pair = point_motions(rig, detector, motion.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
        motion.after_test(pair, first, second)
        if second.stamp_ns == target_ns:
            break
    oldest = frames[0]
    time_s = (second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND
    picture, oldest_picture = (
        rig.straightened(cv2.imread(str(CASE.recording.image_file(LEFT_CAMERA, frame.stamp_ns))), LEFT_CAMERA)
        for frame in (second, oldest)
    )

    own = motion.pair_motion(oldest.stamp_ns, second.stamp_ns).first_to_second
    true = truth.pair_motion(oldest.stamp_ns, second.stamp_ns).first_to_second
    window = window_motions(rig, detector, motion, frames)
    found = cv2.KeyPoint_convert(detector.detect(oldest.left))
    predicted_px = projected(rig, window.first_position_m @ own[:3, :3].T + own[:3, 3])
    tested, flagged = window.tested, window.flagged(GATE_CONFIDENCE)
    decision = region_decision(second, window)
    hidden = CHOSEN_HIDING.hidden_area(decision.area)

    layers = motion.motion.layers
    floor = layers.masks(second.disparity_px, layers.up, layers.heights)[FLOOR] if layers.found else np.zeros(hidden.shape, bool)
    step0 = shaded(dimmed(picture), floor, LAYER, 0.6)
    lines(step0, window.first_px[tested], predicted_px[tested], FOUND)

    step1 = oldest_picture.copy()
    dots(step1, found, FOUND, 2)

    step2 = picture.copy()
    lines(step2, window.first_px, window.second_px, FOUND)
    dots(step2, window.second_px, FOUND, 2)

    clamped = second.disparity_px >= CLAMPED_PX
    step3 = depth_picture(np.where(clamped, -1, second.disparity_px))
    step3[clamped] = CLAMPED

    step4 = picture.copy()
    lines(step4, window.second_px[tested & flagged], predicted_px[tested & flagged], MOVING)
    lines(step4, window.second_px[tested & ~flagged], predicted_px[tested & ~flagged], STILL)
    dots(step4, window.second_px[tested & ~flagged], STILL, 2)
    dots(step4, window.second_px[tested & flagged], MOVING, 3)
    rings(step4, window.second_px[~tested], UNTESTED, 3)

    colours = np.random.default_rng(0).integers(40, 256, (decision.pieces.max() + 1, 3), dtype=np.uint8)
    colours[0] = 0
    step5 = colours[decision.pieces]
    step5[depth_jumps(np.where(clamped, -1, second.disparity_px))] = (255, 255, 255)

    step6 = dimmed(picture)
    dots(step6, decision.points_px[~decision.voted_calls], STILL, 2)
    dots(step6, decision.points_px[decision.voted_calls], MOVING, 2)
    rings(step6, decision.points_px[decision.voted_calls & ~decision.test_calls], FOUND, 7, 2)
    rings(step6, decision.points_px[decision.test_calls & ~decision.voted_calls], OUTLINE, 7, 2)

    step7 = shaded(shaded(dimmed(picture), decision.nearest_moving, NEAREST_MOVING, 0.7), decision.no_piece_fill, FILL, 0.7)
    dots(step7, decision.points_px[decision.voted_calls], MOVING, 2)

    step8 = CHOSEN_HIDING.hide(picture, decision.area)

    changed_to_moving = int((decision.voted_calls & ~decision.test_calls).sum())
    changed_to_still = int((decision.test_calls & ~decision.voted_calls).sum())
    steps = [
        (step0, "0  Camera motion: where each corner should land if it stood still",
         f"our own motion: {motion_words(own)} over 5 pictures (true: {motion_words(true)}). Green: road found with gravity, {floor.mean() * 100:.1f} % of picture"),
        (step1, "1  Corners found in the oldest of the 5 pictures",
         f"{len(found)} corners (yellow): small spots of strong contrast that can be found again"),
        (step2, "2  Corners followed through the 5 pictures",
         f"{len(window.second_px)} of {len(found)} followed all the way; each line runs from where a corner started to where it is now"),
        (step3, "3  Depth from the two cameras",
         "brighter is nearer, black: no match found, pink: nearer than the search reaches (6.1 m), counted as no depth"),
        (step4, "4  The test: where each corner is, against where a still point would be",
         f"{int((tested & flagged).sum())} moving (red: line to where it should be is long), {int((tested & ~flagged).sum())} still (teal), {int((~tested).sum())} no depth (white)"),
        (step5, "5  Depth pieces: the picture cut where the depth jumps (white lines)",
         f"{decision.pieces.max()} pieces, each its own colour; black: no depth"),
        (step6, "6  Vote: each corner takes the call of most of its 7 nearest corners in its piece",
         f"{int(decision.voted_calls.sum())} moving (red), {int((~decision.voted_calls).sum())} still (teal); {changed_to_moving} turned moving (yellow ring), {changed_to_still} turned still (white ring)"),
        (step7, "7  Spread: each pixel of a piece takes the call of its nearest corner",
         f"orange: pixels whose nearest corner is moving, purple: no-depth pixels within 20 px of a moving corner; {decision.area.mean() * 100:.1f} % of the picture"),
        (step8, "8  Grow by 15 px and blur: the picture ORB-SLAM3 is given",
         f"{hidden.mean() * 100:.1f} % of the picture hidden"),
    ]
    names = ["0_camera_motion", "1_corners", "2_followed", "3_depth", "4_test", "5_pieces", "6_vote", "7_spread", "8_grow_and_blur"]
    panels = []
    for (panel, title, detail), name in zip(steps, names):
        panel = captioned(panel, title, detail)
        cv2.imwrite(str(out_folder / f"{name}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])
        panels.append(panel)
    cv2.imwrite(str(out_folder / "all_steps.jpg"), np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{time_s:.2f} s: own {motion_words(own)}, true {motion_words(true)}, hidden {hidden.mean() * 100:.1f} %, "
          f"moving {int((tested & flagged).sum())}, still {int((tested & ~flagged).sum())}, road found {layers.found}, "
          f"road layer {floor.mean() * 100:.2f} % of the picture")


if __name__ == "__main__":
    main()
