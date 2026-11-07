import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader

from recording import NANOSECONDS_PER_SECOND, Recording

LEFT_CAMERA_TOPIC = "/cam0/image_raw"
RIGHT_CAMERA_TOPIC = "/cam1/image_raw"
IMU_TOPIC = "/imu0"
GROUND_TRUTH_TOPIC = "/odometry"
CAMERA_FOLDERS = {LEFT_CAMERA_TOPIC: "cam0", RIGHT_CAMERA_TOPIC: "cam1"}
LABEL_CAMERAS = {"/cam0/segmentation": 0, "/cam1/segmentation": 1}

TO_BGR = {
    "bgr8": None,
    "mono8": None,
    "rgb8": cv2.COLOR_RGB2BGR,
    "rgba8": cv2.COLOR_RGBA2BGR,
    "bgra8": cv2.COLOR_BGRA2BGR,
}

IMAGE_LIST_HEADER = ["#timestamp [ns]", "filename"]
IMU_HEADER = [
    "#timestamp [ns]",
    "w_RS_S_x [rad s^-1]",
    "w_RS_S_y [rad s^-1]",
    "w_RS_S_z [rad s^-1]",
    "a_RS_S_x [m s^-2]",
    "a_RS_S_y [m s^-2]",
    "a_RS_S_z [m s^-2]",
]
GROUND_TRUTH_HEADER = [
    "#timestamp",
    "p_RS_R_x [m]",
    "p_RS_R_y [m]",
    "p_RS_R_z [m]",
    "q_RS_w []",
    "q_RS_x []",
    "q_RS_y []",
    "q_RS_z []",
]


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * NANOSECONDS_PER_SECOND + stamp.nanosec


def bgr_pixels(image):
    if image.encoding not in TO_BGR:
        raise SystemExit(f"Unsupported image encoding: {image.encoding}")
    pixels = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.width, -1)
    conversion = TO_BGR[image.encoding]
    return pixels if conversion is None else cv2.cvtColor(pixels, conversion)


def imu_row(message):
    rate, acceleration = message.angular_velocity, message.linear_acceleration
    return [stamp_ns(message), rate.x, rate.y, rate.z, acceleration.x, acceleration.y, acceleration.z]


def ground_truth_row(message):
    position, orientation = message.pose.pose.position, message.pose.pose.orientation
    return [
        stamp_ns(message),
        position.x,
        position.y,
        position.z,
        orientation.w,
        orientation.x,
        orientation.y,
        orientation.z,
    ]


def write_rows(file, header, rows):
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def keep_stereo_pairs_inside_imu_span(sensors_folder, image_stamps, imu_rows):
    first_imu_ns, last_imu_ns = imu_rows[0][0], imu_rows[-1][0]
    paired = image_stamps[LEFT_CAMERA_TOPIC] & image_stamps[RIGHT_CAMERA_TOPIC]
    kept = sorted(stamp for stamp in paired if first_imu_ns < stamp <= last_imu_ns)
    for topic, folder in CAMERA_FOLDERS.items():
        for stamp in image_stamps[topic] - set(kept):
            (sensors_folder / folder / "data" / f"{stamp}.png").unlink()
        write_rows(
            sensors_folder / folder / "data.csv",
            IMAGE_LIST_HEADER,
            [[stamp, f"{stamp}.png"] for stamp in kept],
        )
    return kept


def convert_bag(bag_file, recording_folder):
    sensors_folder = recording_folder / "mav0"
    for folder in CAMERA_FOLDERS.values():
        (sensors_folder / folder / "data").mkdir(parents=True)

    image_stamps = {topic: set() for topic in CAMERA_FOLDERS}
    imu_rows, ground_truth_rows = [], []
    with AnyReader([bag_file]) as reader:
        wanted = [*CAMERA_FOLDERS, IMU_TOPIC, GROUND_TRUTH_TOPIC]
        connections = [connection for connection in reader.connections if connection.topic in wanted]
        for connection, _, raw in reader.messages(connections=connections):
            message = reader.deserialize(raw, connection.msgtype)
            if connection.topic in CAMERA_FOLDERS:
                stamp = stamp_ns(message)
                image_file = sensors_folder / CAMERA_FOLDERS[connection.topic] / "data" / f"{stamp}.png"
                cv2.imwrite(str(image_file), bgr_pixels(message))
                image_stamps[connection.topic].add(stamp)
            elif connection.topic == IMU_TOPIC:
                imu_rows.append(imu_row(message))
            else:
                ground_truth_rows.append(ground_truth_row(message))

    imu_rows.sort()
    ground_truth_rows.sort()
    kept = keep_stereo_pairs_inside_imu_span(sensors_folder, image_stamps, imu_rows)
    write_rows(sensors_folder / "imu0" / "data.csv", IMU_HEADER, imu_rows)
    write_rows(sensors_folder / "state_groundtruth_estimate0" / "data.csv", GROUND_TRUTH_HEADER, ground_truth_rows)
    print(
        f"{recording_folder}: {len(kept)} stereo pairs, {len(imu_rows)} IMU rows, "
        f"{len(ground_truth_rows)} true poses"
    )


def convert_labels(bag_file, recording_folder):
    recording = Recording(recording_folder.name, recording_folder)
    kept = recording.image_timestamps_ns()
    for camera in LABEL_CAMERAS.values():
        recording.label_file(camera, kept[0]).parent.mkdir(parents=True)

    written = {camera: set() for camera in LABEL_CAMERAS.values()}
    with AnyReader([bag_file]) as reader:
        connections = [connection for connection in reader.connections if connection.topic in LABEL_CAMERAS]
        for connection, _, raw in reader.messages(connections=connections):
            message = reader.deserialize(raw, connection.msgtype)
            stamp = stamp_ns(message)
            camera = LABEL_CAMERAS[connection.topic]
            if recording.image_file(camera, stamp).is_file():
                cv2.imwrite(str(recording.label_file(camera, stamp)), bgr_pixels(message))
                written[camera].add(stamp)

    for camera, stamps in written.items():
        unlabelled = set(kept) - stamps
        if unlabelled:
            raise SystemExit(f"{recording_folder}: camera {camera} has {len(unlabelled)} pictures with no label picture")
    print(f"{recording_folder}: {len(kept)} label pictures for each of {len(written)} cameras")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bag_file", type=Path)
    parser.add_argument("recording_folder", type=Path)
    parser.add_argument("--labels-only", action="store_true")
    arguments = parser.parse_args()
    convert = convert_labels if arguments.labels_only else convert_bag
    convert(arguments.bag_file, arguments.recording_folder)
