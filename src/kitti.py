import argparse
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from recording import NANOSECONDS_PER_SECOND
from viode import GROUND_TRUTH_HEADER, IMAGE_LIST_HEADER, IMU_HEADER, write_rows

CAMERA_FOLDERS = {"image_00": "cam0", "image_01": "cam1"}
OXTS_GYRO_COLUMNS = [17, 18, 19]
OXTS_ACCEL_COLUMNS = [11, 12, 13]
STAMP_DIGITS = 9
EARTH_RADIUS_M = 6378137.0
# How late each drive's IMU stamps run behind its pictures and true path, measured in F5-T1-S2 (D-38).
IMU_LATE_MS = {"2011_10_03_drive_0042": 50, "2011_10_03_drive_0047": 50}


def stamp_ns(line):
    day, clock = line.split(" ")
    whole_seconds, fraction = clock.split(".")
    seconds = datetime.fromisoformat(f"{day} {whole_seconds}+00:00").timestamp()
    return int(seconds) * NANOSECONDS_PER_SECOND + int(fraction.ljust(STAMP_DIGITS, "0"))


def stamps_ns(timestamps_file):
    return [stamp_ns(line.strip()) for line in timestamps_file.read_text().splitlines() if line.strip()]


def calibration(calibration_file):
    values = {}
    for line in calibration_file.read_text().splitlines():
        name, _, numbers = line.partition(":")
        if name != "calib_time":
            values[name] = np.array(numbers.split(), dtype=float)
    return values


def transform(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.reshape(3, 3)
    matrix[:3, 3] = translation
    return matrix


def imu_in_camera(day_folder):
    imu_to_laser = calibration(day_folder / "calib_imu_to_velo.txt")
    laser_to_camera = calibration(day_folder / "calib_velo_to_cam.txt")
    straightening = calibration(day_folder / "calib_cam_to_cam.txt")["R_rect_00"]
    return (
        transform(straightening, np.zeros(3))
        @ transform(laser_to_camera["R"], laser_to_camera["T"])
        @ transform(imu_to_laser["R"], imu_to_laser["T"])
    )


def imu_rows(oxts_folder):
    rows = {}
    for number, stamp in enumerate(stamps_ns(oxts_folder / "timestamps.txt")):
        values = np.loadtxt(oxts_folder / "data" / f"{number:010d}.txt")
        row = [stamp, *values[OXTS_GYRO_COLUMNS].tolist(), *values[OXTS_ACCEL_COLUMNS].tolist()]
        if stamp in rows and rows[stamp] != row:
            raise SystemExit(f"{oxts_folder}: two different IMU records share the stamp {stamp}")
        rows[stamp] = row
    # Drive 2011_10_03_drive_0042 holds one record twice, out of order: record 9,991 copies record 9,997.
    return [rows[stamp] for stamp in sorted(rows)], number + 1 - len(rows)


def ground_truth_rows(camera_poses, stamps, imu_pose_in_camera):
    rows = []
    for stamp, camera_pose in zip(stamps, camera_poses):
        body_pose = camera_pose @ imu_pose_in_camera
        x, y, z, w = Rotation.from_matrix(body_pose[:3, :3]).as_quat()
        rows.append([stamp, *body_pose[:3, 3].tolist(), w, x, y, z])
    return rows


def copy_pictures(sync_folder, stamps, sensors_folder):
    for raw_folder, folder in CAMERA_FOLDERS.items():
        (sensors_folder / folder / "data").mkdir(parents=True)
        for frame, stamp in enumerate(stamps):
            shutil.copyfile(
                sync_folder / raw_folder / "data" / f"{frame:010d}.png",
                sensors_folder / folder / "data" / f"{stamp}.png",
            )
        write_rows(sensors_folder / folder / "data.csv", IMAGE_LIST_HEADER, [[stamp, f"{stamp}.png"] for stamp in stamps])


# A drive with no odometry poses takes its true path from the synced GPS/IMU record of each picture (up to 5 ms from it), made a
# pose as KITTI's raw devkit does (convertOxtsToPose.m), then the left camera's pose in the first picture's camera frame, as
# odometry poses are.
def gps_camera_poses(oxts_folder, count, imu_pose_in_camera):
    records = np.array([np.loadtxt(oxts_folder / "data" / f"{number:010d}.txt") for number in range(count)])
    scale = np.cos(np.radians(records[0, 0]))
    camera_poses = []
    for latitude, longitude, altitude, roll, pitch, heading in records[:, :6]:
        position = [
            scale * EARTH_RADIUS_M * np.radians(longitude),
            scale * EARTH_RADIUS_M * np.log(np.tan(np.radians(90 + latitude) / 2)),
            altitude,
        ]
        imu_pose = transform(Rotation.from_euler("ZYX", [heading, pitch, roll]).as_matrix(), np.array(position))
        camera_poses.append(imu_pose @ np.linalg.inv(imu_pose_in_camera))
    return np.linalg.inv(camera_poses[0]) @ np.array(camera_poses)


def convert_drive(day_folder, drive, poses_file, recording_folder):
    sync_folder = day_folder / f"{drive}_sync"
    imu_pose_in_camera = imu_in_camera(day_folder)
    stamps = stamps_ns(sync_folder / "image_00" / "timestamps.txt")
    if poses_file is None:
        camera_poses = gps_camera_poses(sync_folder / "oxts", len(stamps), imu_pose_in_camera)
    else:
        rows = np.loadtxt(poses_file).reshape(-1, 3, 4)
        camera_poses = np.concatenate([rows, np.tile([[[0.0, 0.0, 0.0, 1.0]]], (len(rows), 1, 1))], axis=1)
    if len(stamps) < len(camera_poses):
        raise SystemExit(f"{drive}: {len(camera_poses)} poses but only {len(stamps)} pictures")
    stamps = stamps[: len(camera_poses)]

    imu, duplicates = imu_rows(day_folder / f"{drive}_extract" / "oxts")
    late_ms = IMU_LATE_MS.get(drive, 0)
    imu = [[stamp - late_ms * 1_000_000, *values] for stamp, *values in imu]
    if not (imu[0][0] < stamps[0] and stamps[-1] <= imu[-1][0]):
        raise SystemExit(f"{drive}: the IMU does not cover every picture")

    sensors_folder = recording_folder / "mav0"
    copy_pictures(sync_folder, stamps, sensors_folder)
    write_rows(sensors_folder / "imu0" / "data.csv", IMU_HEADER, imu)
    write_rows(
        sensors_folder / "state_groundtruth_estimate0" / "data.csv",
        GROUND_TRUTH_HEADER,
        ground_truth_rows(camera_poses, stamps, imu_pose_in_camera),
    )
    print(
        f"{recording_folder}: {len(stamps)} stereo pairs, {len(imu)} IMU rows "
        f"({duplicates} repeated records dropped, stamps moved {late_ms} ms earlier), {len(camera_poses)} true poses"
    )
    if drive not in IMU_LATE_MS:
        print(f"{drive}: IMU offset not measured yet; measure it before using the IMU (D-38)")
    print("Left camera in the IMU (IMU.T_b_c1 of the settings file):")
    print(np.array2string(np.linalg.inv(imu_pose_in_camera), precision=7, suppress_small=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("day_folder", type=Path)
    parser.add_argument("drive")
    parser.add_argument("recording_folder", type=Path)
    parser.add_argument("--poses", type=Path, help="KITTI odometry poses; without them the true path is the synced GPS/IMU")
    arguments = parser.parse_args()
    convert_drive(arguments.day_folder, arguments.drive, arguments.poses, arguments.recording_folder)
