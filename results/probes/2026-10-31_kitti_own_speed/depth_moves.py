"""Is our stereo depth's scale right? For the same followed corners, how far each comes toward the camera between two
pictures by our stereo depth, by KITTI's laser, and by the true path. Pair by pair at chosen moments, no SLAM.

Corners are followed with the true motion as seed (src's follower), so following is as good as it gets. A corner counts
if the laser has at least 2 points within 2 px of it in both pictures (laser_check.py of 2026-10-30). The true path's
move is the forward shift of a still point at the laser depth, from the true camera motion. Also: stereo minus laser
depth, and the disparity offset that would explain it (fb/laser - our disparity). Changes nothing in src/.
Run in the container from this folder: PYTHONPATH=~/src:../2026-10-30_kitti_f23 python3 depth_moves.py <seconds...>
"""

import sys

import numpy as np

from corners import corner_detector
from laser_check import laser_depth_m, laser_in_camera, laser_pixels
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.point_test import point_motions
from motion_gate.stereo import stereo_frame, stereo_rig
from own_motion_pairs import RECORDING, SETTINGS
from recording import NANOSECONDS_PER_SECOND

BANDS_M = ((5, 10), (10, 15), (15, 25), (25, 40))


def main():
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    all_stamps = RECORDING.image_timestamps_ns()
    stamps = [stamp for stamp in all_stamps if truth.covers(stamp) and imu.covers(stamp)]
    to_camera = laser_in_camera()
    fb = rig.focal_x_px * rig.baseline_m
    print("pair at  band m   corners  move: stereo  laser  true (m)  stereo/true  laser/true  depth stereo-laser  disparity offset px")
    for at_s in [float(at) for at in sys.argv[1:]]:
        index = int(np.argmin([abs((stamp - stamps[0]) / NANOSECONDS_PER_SECOND - at_s) for stamp in stamps]))
        first_stamp, second_stamp = stamps[index - 1], stamps[index]
        first, second = stereo_frame(rig, RECORDING, first_stamp), stereo_frame(rig, RECORDING, second_stamp)
        true_step = truth.first_to_second(first_stamp, second_stamp)
        motions = point_motions(rig, detector, truth.pair_motion(first_stamp, second_stamp), first, second)
        tested = motions.tested
        first_px, second_px = motions.first_px[tested], motions.second_px[tested]
        first_laser = laser_depth_m(first_px, *laser_pixels(rig, all_stamps.index(first_stamp), to_camera, first.left.shape))
        second_laser = laser_depth_m(second_px, *laser_pixels(rig, all_stamps.index(second_stamp), to_camera, second.left.shape))
        stereo_first, stereo_second = motions.first_position_m[tested, 2], motions.second_position_m[tested, 2]
        # A still point at the laser depth in the first picture, moved by the true camera motion.
        rays = np.column_stack([(first_px[:, 0] - rig.centre_x_px) / rig.focal_x_px, (first_px[:, 1] - rig.centre_y_px) / rig.focal_y_px, np.ones(len(first_px))])
        true_second = (rays * first_laser[:, None]) @ true_step[:3, :3].T + true_step[:3, 3]
        both = np.isfinite(first_laser) & np.isfinite(second_laser) & np.isfinite(stereo_first) & np.isfinite(stereo_second)
        for near_m, far_m in BANDS_M:
            band = both & (first_laser >= near_m) & (first_laser < far_m)
            if band.sum() < 3:
                continue
            stereo_move = stereo_first[band] - stereo_second[band]
            laser_move = first_laser[band] - second_laser[band]
            true_move = first_laser[band] - true_second[band, 2]
            our_disparity = fb / stereo_first[band]
            print(
                f"{at_s:6.1f}  {near_m:>3}-{far_m:<3}  {band.sum():7d}  {np.median(stereo_move):12.2f}  {np.median(laser_move):5.2f}  "
                f"{np.median(true_move):5.2f}     {np.median(stereo_move / true_move):9.3f}  {np.median(laser_move / true_move):10.3f}  "
                f"{np.median(stereo_first[band] - first_laser[band]):+17.2f}  {np.median(fb / first_laser[band] - our_disparity):+18.2f}"
            )


if __name__ == "__main__":
    main()
