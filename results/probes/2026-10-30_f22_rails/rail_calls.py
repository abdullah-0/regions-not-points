"""F-22 after D-44 and D-45: why the 5-picture test still calls still corners moving on KITTI, true motion, no SLAM.

Follows the corners through the 5 pictures as src's window test does (checked equal to it) and records, per step,
whether the seeded search kept the corner or the old search within reach did. For each corner the test calls moving,
KITTI's laser gives the depth at its start; with the true motion that says where a still point lands in the last
picture. The call is sorted into: followed wrong (more than FOLLOWED_PX off that spot), with or without the old search
at some step; followed right but stereo depth off the laser by more than DEPTH_OFF_PX of disparity, at the start or
the end; or neither. Draws them on the last picture. Changes nothing in src/.
Run in the container from this folder: PYTHONPATH=~/src:../2026-10-30_kitti_f23 python3 rail_calls.py <seconds...>
"""

import os
import sys

import cv2
import numpy as np

from corners import corner_detector
from experiment import DATASETS
from kitti import calibration, transform
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.point_test import (
    FALLBACK_REACH_PX,
    GATE_CONFIDENCE,
    SEEDED_TRACKING_LEVELS,
    TRACKING_LEVELS,
    followed,
    inside,
    landing_px,
    round_trip,
    tested_motions,
)
from motion_gate.stereo import stereo_rig
from ours.regions import without_clamp
from ours.window_test import window_motions
from own_motion_pairs import RECORDING, SETTINGS
from region_score import window_frames

DAY = DATASETS / "kitti" / "raw" / "2011_10_03"
SCANS = DAY / "2011_10_03_drive_0042_sync" / "velodyne_points" / "data"
NEAR_PX = 2.0
MIN_LASER_POINTS = 2
FOLLOWED_PX = 2.0
DEPTH_OFF_PX = 1.0
# step: each step's seed from the depth read where the corner now is (src); start: from its depth in the first picture;
# mix: seeded as start, while the old search's reach is judged from the step's seed, as in src.
SEED_FROM = os.environ.get("SEED_FROM", "step")
CLASSES = {
    "followed wrong, old search used": (0, 140, 255),
    "followed wrong, seeded only": (0, 0, 255),
    "followed right, depth off": (255, 120, 0),
    "followed right, depth right": (255, 255, 255),
    "no laser": (150, 150, 150),
}


def laser_in_camera():
    laser_to_camera = calibration(DAY / "calib_velo_to_cam.txt")
    straightening = calibration(DAY / "calib_cam_to_cam.txt")["R_rect_00"]
    return transform(straightening, np.zeros(3)) @ transform(laser_to_camera["R"], laser_to_camera["T"])


def laser_depth_m(rig, frame_index, to_camera, points_px):
    points = np.fromfile(SCANS / f"{frame_index:010d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
    in_camera = points @ to_camera[:3, :3].T + to_camera[:3, 3]
    in_camera = in_camera[in_camera[:, 2] > 1.0]
    laser_px = np.column_stack(
        [
            rig.focal_x_px * in_camera[:, 0] / in_camera[:, 2] + rig.centre_x_px,
            rig.focal_y_px * in_camera[:, 1] / in_camera[:, 2] + rig.centre_y_px,
        ]
    )
    depth = np.full(len(points_px), np.nan)
    for index, at in enumerate(points_px):
        close = np.linalg.norm(laser_px - at, axis=1) <= NEAR_PX
        if close.sum() >= MIN_LASER_POINTS:
            depth[index] = np.median(in_camera[close, 2])
    return depth


def disparity_at(frame, points_px):
    columns, rows = np.rint(points_px).astype(int).T
    return frame.disparity_px[rows, columns].astype(float)


def followed_with_record(rig, truth, frames, corners_px):
    current_px, alive = corners_px.copy(), np.ones(len(corners_px), dtype=bool)
    old_search_used = np.zeros(len(corners_px), dtype=bool)
    for earlier, later in zip(frames[:-1], frames[1:]):
        step = truth.pair_motion(earlier.stamp_ns, later.stamp_ns).first_to_second
        step_px = landing_px(rig, step, earlier.disparity_px, current_px)
        seed_px = step_px
        if SEED_FROM in ("start", "mix"):
            from_start = truth.pair_motion(frames[0].stamp_ns, later.stamp_ns).first_to_second
            seed_px = landing_px(rig, from_start, frames[0].disparity_px, corners_px)
        reach_from_px = step_px if SEED_FROM == "mix" else seed_px
        forward, kept = round_trip(earlier.left, later.left, current_px, seed_px, SEEDED_TRACKING_LEVELS)
        kept &= inside(seed_px, later.left)
        fallback = ~kept & (np.linalg.norm(reach_from_px - current_px, axis=1) <= FALLBACK_REACH_PX)
        wide_forward, wide_kept = round_trip(earlier.left, later.left, current_px, None, TRACKING_LEVELS)
        from_old = fallback & wide_kept
        forward[from_old], kept[from_old] = wide_forward[from_old], True
        src_px, src_kept = followed(earlier.left, later.left, current_px, seed_px)
        assert SEED_FROM == "mix" or (np.array_equal(src_kept, kept) and np.allclose(src_px[kept], forward[kept]))
        old_search_used |= alive & from_old
        alive &= kept
        current_px = np.where(alive[:, None], forward, corners_px)
    return current_px, alive, old_search_used


def project(rig, motion, rays, depth_m):
    moved = (rays * depth_m[:, None]) @ motion[:3, :3].T + motion[:3, 3]
    return np.column_stack(
        [
            rig.focal_x_px * moved[:, 0] / moved[:, 2] + rig.centre_x_px,
            rig.focal_y_px * moved[:, 1] / moved[:, 2] + rig.centre_y_px,
        ]
    )


def main():
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    stamps = RECORDING.image_timestamps_ns()
    to_camera = laser_in_camera()
    focal_baseline = rig.focal_x_px * rig.baseline_m
    for at_s in [float(at) for at in sys.argv[1:]]:
        frames = window_frames(rig, RECORDING, truth, stamps, at_s)
        first, last = without_clamp(frames[0]), without_clamp(frames[-1])
        corners_px = cv2.KeyPoint_convert(detector.detect(first.left)).astype(np.float32)
        current_px, alive, old_search_used = followed_with_record(rig, truth, frames, corners_px)
        pair = truth.pair_motion(first.stamp_ns, last.stamp_ns)
        motions = tested_motions(rig, pair, first, last, corners_px[alive], current_px[alive])
        src = window_motions(rig, detector, truth, frames)
        assert SEED_FROM != "step" or np.allclose(src.mahalanobis_squared, motions.mahalanobis_squared, equal_nan=True)

        called = motions.flagged(GATE_CONFIDENCE)
        start_px, end_px = motions.first_px[called], motions.second_px[called]
        used = old_search_used[alive][called]
        start_laser = laser_depth_m(rig, stamps.index(first.stamp_ns), to_camera, start_px)
        end_laser = laser_depth_m(rig, stamps.index(last.stamp_ns), to_camera, end_px)
        rays = np.column_stack(
            [
                (start_px[:, 0] - rig.centre_x_px) / rig.focal_x_px,
                (start_px[:, 1] - rig.centre_y_px) / rig.focal_y_px,
                np.ones(len(start_px)),
            ]
        )
        should_px = project(rig, pair.first_to_second, rays, start_laser)
        off_px = np.linalg.norm(end_px - should_px, axis=1)
        start_off = np.abs(disparity_at(first, start_px) - focal_baseline / start_laser)
        end_off = np.abs(disparity_at(last, end_px) - focal_baseline / end_laser)
        depth_off = (start_off > DEPTH_OFF_PX) | (end_off > DEPTH_OFF_PX)

        has_laser = np.isfinite(start_laser)
        wrong = has_laser & (off_px > FOLLOWED_PX)
        right = has_laser & ~wrong
        masks = {
            "followed wrong, old search used": wrong & used,
            "followed wrong, seeded only": wrong & ~used,
            "followed right, depth off": right & depth_off,
            "followed right, depth right": right & ~depth_off,
            "no laser": ~has_laser,
        }
        depth_m = motions.first_position_m[called, 2]
        # Control: the same measure on corners the test calls still, which a sound measure finds followed right.
        calm = motions.tested & ~called
        calm_laser = laser_depth_m(rig, stamps.index(first.stamp_ns), to_camera, motions.first_px[calm])
        calm_rays = np.column_stack(
            [
                (motions.first_px[calm, 0] - rig.centre_x_px) / rig.focal_x_px,
                (motions.first_px[calm, 1] - rig.centre_y_px) / rig.focal_y_px,
                np.ones(calm.sum()),
            ]
        )
        calm_off = np.linalg.norm(motions.second_px[calm] - project(rig, pair.first_to_second, calm_rays, calm_laser), axis=1)
        calm_off = calm_off[np.isfinite(calm_off)]
        print(f"    control, called still with laser: {len(calm_off)}, off median {np.median(calm_off):.1f} px, within {FOLLOWED_PX:.0f} px {np.mean(calm_off <= FOLLOWED_PX):.0%}")
        print(f"seed from {SEED_FROM}, {at_s:6.2f} s: {len(corners_px)} corners, {alive.sum()} followed through 5 pictures, {motions.tested.sum()} tested, {called.sum()} called moving")
        for name, mask in masks.items():
            extra = ""
            if mask.any() and name.startswith("followed wrong"):
                extra = f"; off {np.median(off_px[mask]):.1f} px median"
            if mask.any() and name == "followed right, depth off":
                extra = f"; disparity off at start {np.median(start_off[mask]):.2f}, at end {np.median(end_off[mask]):.2f} px median"
            near = f", nearer than 10 m {np.sum(depth_m[mask] < 10)}" if mask.any() else ""
            print(f"    {name:32} {mask.sum():4}{near}{extra}")

        picture = cv2.cvtColor(last.left, cv2.COLOR_GRAY2BGR)
        for name, mask in masks.items():
            for index in np.flatnonzero(mask):
                if name.startswith("followed wrong"):
                    cv2.line(picture, tuple(np.rint(should_px[index]).astype(int)), tuple(np.rint(end_px[index]).astype(int)), CLASSES[name], 1)
                cv2.circle(picture, tuple(np.rint(end_px[index]).astype(int)), 4, CLASSES[name], 2)
        legend = np.zeros((26 * (len(CLASSES) + 1) + 6, picture.shape[1], 3), dtype=np.uint8)
        title = (f"KITTI drive 01, {at_s:.2f} s, true motion: the {called.sum()} corners the 5-picture test calls moving. "
                 "Nothing here moves. Lines: from where a still point lands (laser depth) to where it was followed.")
        cv2.putText(legend, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for row, (name, colour) in enumerate(CLASSES.items(), start=1):
            cv2.circle(legend, (14, 14 + 26 * row), 6, colour, 2)
            cv2.putText(legend, f"{name}: {masks[name].sum()}", (28, 19 + 26 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        cv2.imwrite(f"rail_calls_{SEED_FROM}_{at_s:06.2f}s.jpg", np.vstack([legend, picture]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
