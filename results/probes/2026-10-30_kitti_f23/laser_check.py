"""F-22 and F-23: is our stereo depth of near corners right? Checked against KITTI's laser scanner.

Projects the Velodyne scan of each picture into the straightened left camera with KITTI's own calibration and takes,
for each tested corner, the median laser depth within 2 px. Compares it with our stereo depth: in the first picture,
and at the followed spot in the second. By distance band. Changes nothing in src/.
Run in the container: PYTHONPATH=~/src:. python3 laser_check.py <seconds...>
"""

import sys

import numpy as np

from corners import corner_detector
from fit_inside import BANDS_M
from kitti import calibration, transform
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.point_test import point_motions
from motion_gate.stereo import stereo_frame, stereo_rig
from experiment import DATASETS
from own_motion_pairs import RECORDING, SETTINGS
from recording import NANOSECONDS_PER_SECOND

DAY = DATASETS / "kitti" / "raw" / "2011_10_03"
SCANS = DAY / "2011_10_03_drive_0042_sync" / "velodyne_points" / "data"
NEAR_PX = 2.0
MIN_LASER_POINTS = 2


def laser_in_camera():
    laser_to_camera = calibration(DAY / "calib_velo_to_cam.txt")
    straightening = calibration(DAY / "calib_cam_to_cam.txt")["R_rect_00"]
    return transform(straightening, np.zeros(3)) @ transform(laser_to_camera["R"], laser_to_camera["T"])


def laser_pixels(rig, frame_index, to_camera, shape):
    points = np.fromfile(SCANS / f"{frame_index:010d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
    in_camera = points @ to_camera[:3, :3].T + to_camera[:3, 3]
    in_camera = in_camera[in_camera[:, 2] > 1.0]
    px = np.column_stack(
        [
            rig.focal_x_px * in_camera[:, 0] / in_camera[:, 2] + rig.centre_x_px,
            rig.focal_y_px * in_camera[:, 1] / in_camera[:, 2] + rig.centre_y_px,
        ]
    )
    seen = (px[:, 0] >= 0) & (px[:, 0] < shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < shape[0])
    return px[seen], in_camera[seen, 2]


def laser_depth_m(corners_px, laser_px, laser_depth):
    depth = np.full(len(corners_px), np.nan)
    for index, corner in enumerate(corners_px):
        close = np.linalg.norm(laser_px - corner, axis=1) <= NEAR_PX
        if close.sum() >= MIN_LASER_POINTS:
            depth[index] = np.median(laser_depth[close])
    return depth


def main():
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    all_stamps = RECORDING.image_timestamps_ns()
    stamps = [stamp for stamp in all_stamps if truth.covers(stamp) and imu.covers(stamp)]
    to_camera = laser_in_camera()
    for at_s in [float(at) for at in sys.argv[1:]]:
        index = int(np.argmin([abs((stamp - stamps[0]) / NANOSECONDS_PER_SECOND - at_s) for stamp in stamps]))
        first_stamp, second_stamp = stamps[index - 1], stamps[index]
        first, second = stereo_frame(rig, RECORDING, first_stamp), stereo_frame(rig, RECORDING, second_stamp)
        motions = point_motions(rig, detector, truth.pair_motion(first_stamp, second_stamp), first, second)
        first_laser = laser_depth_m(motions.first_px, *laser_pixels(rig, all_stamps.index(first_stamp), to_camera, first.left.shape))
        second_laser = laser_depth_m(
            motions.second_px, *laser_pixels(rig, all_stamps.index(second_stamp), to_camera, second.left.shape)
        )
        print(f"pair ending {at_s:.2f} s (pictures {all_stamps.index(first_stamp)} and {all_stamps.index(second_stamp)})")
        for near_m, far_m in BANDS_M:
            band = motions.tested & (motions.first_position_m[:, 2] >= near_m) & (motions.first_position_m[:, 2] < far_m)
            with_first = band & np.isfinite(first_laser)
            with_second = band & np.isfinite(second_laser)
            if not band.sum():
                continue
            print(
                f"  stereo {near_m:>3} to {far_m:>4} m: {band.sum():>4} corners. First picture, {with_first.sum():>3} with laser: "
                f"stereo minus laser {np.median(motions.first_position_m[with_first, 2] - first_laser[with_first]):+6.2f} m "
                f"(laser median {np.median(first_laser[with_first]) if with_first.any() else np.nan:5.1f} m). "
                f"Second picture at the followed spot, {with_second.sum():>3}: stereo minus laser "
                f"{np.median(motions.second_position_m[with_second, 2] - second_laser[with_second]):+6.2f} m; "
                f"laser forward move {np.median(first_laser[with_first & with_second] - second_laser[with_first & with_second]):+5.2f} m"
            )


if __name__ == "__main__":
    main()
