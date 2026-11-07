import argparse
from dataclasses import replace
from pathlib import Path

import cv2
from rosbags.rosbag1 import Reader, Writer
from rosbags.typesys import Stores, get_typestore

from recording import Recording
from viode import LEFT_CAMERA_TOPIC, RIGHT_CAMERA_TOPIC, stamp_ns

# A copy of a VIODE bag with a masked recording's pictures in place of both cameras' (D-54), for a rival that reads
# only bags. Every other message, every bag time and every topic's message definition are copied unchanged.
CAMERAS = {LEFT_CAMERA_TOPIC: 0, RIGHT_CAMERA_TOPIC: 1}
FROM_BGR = {"bgr8": None, "rgb8": cv2.COLOR_BGR2RGB}


def masked_picture(message, masked_recording, camera):
    if message.encoding not in FROM_BGR:
        raise SystemExit(f"Unsupported image encoding: {message.encoding}")
    picture_file = masked_recording.image_file(camera, stamp_ns(message))
    picture = cv2.imread(str(picture_file))
    if picture is None:
        raise SystemExit(f"No masked picture: {picture_file}")
    conversion = FROM_BGR[message.encoding]
    pixels = picture if conversion is None else cv2.cvtColor(picture, conversion)
    if pixels.size != message.data.size:
        raise SystemExit(f"{picture_file}: {pixels.shape} does not fit a {message.width}x{message.height} picture")
    return replace(message, data=pixels.reshape(-1))


def write_masked_bag(bag_file, masked_recording, masked_bag_file):
    typestore = get_typestore(Stores.ROS1_NOETIC)
    masked_bag_file.parent.mkdir(parents=True, exist_ok=True)
    masked = 0
    with Reader(bag_file) as reader, Writer(masked_bag_file) as writer:
        for connection in reader.connections:
            if connection.topic in CAMERAS and typestore.generate_msgdef(connection.msgtype)[1] != connection.digest:
                raise SystemExit(f"{connection.topic}: {connection.msgtype} differs from the standard message")
        copies = {
            connection.id: writer.add_connection(
                connection.topic,
                connection.msgtype,
                msgdef=connection.msgdef.data,
                md5sum=connection.digest,
                callerid=connection.ext.callerid,
                latching=connection.ext.latching,
            )
            for connection in reader.connections
        }
        for connection, timestamp, raw in reader.messages():
            if connection.topic in CAMERAS:
                message = typestore.deserialize_ros1(raw, connection.msgtype)
                picture = masked_picture(message, masked_recording, CAMERAS[connection.topic])
                raw = typestore.serialize_ros1(picture, connection.msgtype)
                masked += 1
            writer.write(copies[connection.id], timestamp, raw)
        copied = reader.message_count - masked
    print(f"{masked_bag_file}: {masked} pictures masked, {copied} other messages copied")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bag_file", type=Path)
    parser.add_argument("masked_recording_folder", type=Path)
    parser.add_argument("masked_bag_file", type=Path)
    arguments = parser.parse_args()
    masked_recording = Recording(arguments.masked_recording_folder.name, arguments.masked_recording_folder)
    write_masked_bag(arguments.bag_file, masked_recording, arguments.masked_bag_file)
