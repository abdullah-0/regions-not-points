"""F5-T1-S2: which clock matches the pictures, the IMU's or the true path's?

The camera's turn between two pictures, measured from the pictures alone (ORB corners, essential
matrix), against the turn the IMU gives and the turn the true path gives, each with its clock slid.
Also the IMU's gyro against the GPS/IMU unit's own heading output, both from the same records.
Run in the container: PYTHONPATH=~/src python3 check_clock.py
"""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from check_imu import RECORDING, SETTINGS
from kitti import stamps_ns
from motion_gate.camera_motion import imu_rows, preintegrated, true_path
from motion_gate.stereo import LEFT_CAMERA, grey_picture, stereo_rig
from recording import NANOSECONDS_PER_SECOND

OXTS = Path("/home/ubuntu/datasets/kitti/raw/2011_10_03/2011_10_03_drive_0042_extract/oxts")
SHIFTS_MS = range(-40, 121, 10)
MIN_INLIERS = 200


def angle_deg(first, second):
    return np.degrees(Rotation.from_matrix(first.T @ second).magnitude())


def picture_turns(rig, stamps):
    camera = np.array([[rig.focal_x_px, 0, rig.centre_x_px], [0, rig.focal_y_px, rig.centre_y_px], [0, 0, 1]])
    orb, matcher = cv2.ORB_create(2000), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    turns, inlier_counts = [], []
    previous = None
    for stamp in stamps:
        corners, descriptors = orb.detectAndCompute(grey_picture(RECORDING, LEFT_CAMERA, stamp), None)
        if previous is not None:
            matches = matcher.match(previous[1], descriptors)
            first = np.float32([previous[0][m.queryIdx].pt for m in matches])
            second = np.float32([corners[m.trainIdx].pt for m in matches])
            essential, inliers = cv2.findEssentialMat(first, second, camera, cv2.RANSAC, 0.999, 0.5)
            count, turn, _, _ = cv2.recoverPose(essential, first, second, camera, mask=inliers)
            turns.append(turn.T)
            inlier_counts.append(count)
        previous = (corners, descriptors)
    return turns, np.array(inlier_counts)


def imu_camera_turn(rows, camera_turn_in_body, first, second, shift_s):
    body_turn = preintegrated(
        rows, rows.seconds_since_start(first) + shift_s, rows.seconds_since_start(second) + shift_s, np.zeros(3)
    ).turn
    return camera_turn_in_body.T @ body_turn @ camera_turn_in_body


def path_camera_turn(path, camera_in_body, first, second, shift_ns):
    first_pose = path.body_pose(first + shift_ns) @ camera_in_body
    second_pose = path.body_pose(second + shift_ns) @ camera_in_body
    return first_pose[:3, :3].T @ second_pose[:3, :3]


def oxts_against_gyro(rows):
    stamps = np.array(stamps_ns(OXTS / "timestamps.txt"))
    values = np.array([np.loadtxt(OXTS / "data" / f"{n:010d}.txt") for n in range(len(stamps))])
    order = np.unique(stamps, return_index=True)[1]
    stamps, values = stamps[order], values[order]
    headings = Rotation.from_euler("ZYX", values[:, [5, 4, 3]])
    seconds = (stamps - rows.first_stamp_ns) / NANOSECONDS_PER_SECOND
    step = 10
    print("\nThe unit's own orientation output against its gyro, 100 ms spans (same records, same clock)")
    for shift_ms in SHIFTS_MS:
        errors = []
        for k in range(step, len(stamps) - 2 * step, step):
            unit_turn = (headings[k].inv() * headings[k + step]).as_matrix()
            gyro_turn = preintegrated(rows, seconds[k] + shift_ms / 1000, seconds[k + step] + shift_ms / 1000, np.zeros(3)).turn
            errors.append(angle_deg(unit_turn, gyro_turn))
        print(f"  gyro clock {shift_ms:+4d} ms: median {np.median(errors):.4f} deg")


def main():
    rig = stereo_rig(SETTINGS)
    rows, path = imu_rows(RECORDING), true_path(RECORDING)
    stamps = RECORDING.image_timestamps_ns()[2:-2]
    turns, inlier_counts = picture_turns(rig, stamps)
    kept = inlier_counts >= MIN_INLIERS
    print(f"Turn from the pictures: {len(turns)} pairs, inliers median {np.median(inlier_counts):.0f}, "
          f"{kept.sum()} pairs with at least {MIN_INLIERS}")
    pairs = [(first, second, turn) for (first, second, turn), keep in zip(zip(stamps[:-1], stamps[1:], turns), kept) if keep]
    camera_turn_in_body = rig.camera_in_body[:3, :3]

    print("\nPictures against the IMU, IMU clock slid / pictures against the true path, path clock slid")
    for shift_ms in SHIFTS_MS:
        imu_errors = [angle_deg(turn, imu_camera_turn(rows, camera_turn_in_body, a, b, shift_ms / 1000)) for a, b, turn in pairs]
        path_errors = [angle_deg(turn, path_camera_turn(path, rig.camera_in_body, a, b, shift_ms * 1_000_000)) for a, b, turn in pairs]
        print(f"  {shift_ms:+4d} ms: IMU median {np.median(imu_errors):.4f} deg, 95 % {np.percentile(imu_errors, 95):.4f}"
              f"   |   true path median {np.median(path_errors):.4f} deg, 95 % {np.percentile(path_errors, 95):.4f}")

    oxts_against_gyro(rows)


if __name__ == "__main__":
    main()
