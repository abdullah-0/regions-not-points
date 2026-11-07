"""M8 step 1 of F6-T1 (D-54): checks a bag written by src/masked_bag.py against the bag it copies and the masked
recording it took its pictures from. Changes nothing in src/.

1. Both bags side by side, every message: same topic, same bag time, same bytes for every message but the two cameras'
   pictures; those keep every field but the pixels.
2. A few pictures from the new bag equal the masked recording's, pixel for pixel.
3. A sheet of real frames: the original left picture beside the new bag's, at a few moments.

Run in the container from this folder:
PYTHONPATH=~/src python3 check.py BAG_FILE MASKED_RECORDING_FOLDER MASKED_BAG_FILE OUT_FOLDER
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

from masked_bag import CAMERAS
from recording import NANOSECONDS_PER_SECOND, Recording
from viode import LEFT_CAMERA_TOPIC, bgr_pixels, stamp_ns

SAMPLE_SECONDS = (2, 15, 30, 44, 57)
SHEET_SECONDS = (15, 44, 57)
KEPT_FIELDS = ("height", "width", "encoding", "is_bigendian", "step")


def nearest_stamps(stamps, seconds):
    return {
        min(stamps, key=lambda stamp: abs((stamp - stamps[0]) / NANOSECONDS_PER_SECOND - second)) for second in seconds
    }


def sheet_row(original, masked, second):
    row = np.hstack([original, masked])
    cv2.putText(
        row, f"{second:.1f} s: original | masked bag", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2
    )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bag_file", type=Path)
    parser.add_argument("masked_recording_folder", type=Path)
    parser.add_argument("masked_bag_file", type=Path)
    parser.add_argument("out_folder", type=Path)
    arguments = parser.parse_args()
    masked_recording = Recording(arguments.masked_recording_folder.name, arguments.masked_recording_folder)
    stamps = masked_recording.image_timestamps_ns()
    sample_stamps = nearest_stamps(stamps, SAMPLE_SECONDS)
    sheet_stamps = nearest_stamps(stamps, SHEET_SECONDS)
    typestore = get_typestore(Stores.ROS1_NOETIC)

    counts, problems, sheet = Counter(), [], []
    with Reader(arguments.bag_file) as original_bag, Reader(arguments.masked_bag_file) as masked_bag:
        original_topics = {(c.topic, c.msgtype, c.digest, c.msgdef.data) for c in original_bag.connections}
        masked_topics = {(c.topic, c.msgtype, c.digest, c.msgdef.data) for c in masked_bag.connections}
        if original_topics != masked_topics:
            problems.append("topics or message definitions differ")
        message_count = original_bag.message_count
        if message_count != masked_bag.message_count:
            problems.append(f"message count {message_count} vs {masked_bag.message_count}")
        for (original_connection, original_time, original_raw), (masked_connection, masked_time, masked_raw) in zip(
            original_bag.messages(), masked_bag.messages()
        ):
            topic = original_connection.topic
            counts["messages"] += 1
            if (topic, original_time) != (masked_connection.topic, masked_time):
                problems.append(
                    f"{topic} at {original_time}: masked bag has {masked_connection.topic} at {masked_time}"
                )
                break
            if topic not in CAMERAS:
                counts["identical"] += bytes(original_raw) == bytes(masked_raw)
                continue
            original = typestore.deserialize_ros1(original_raw, original_connection.msgtype)
            masked = typestore.deserialize_ros1(masked_raw, masked_connection.msgtype)
            stamp = stamp_ns(original)
            kept = original.header == masked.header and all(
                getattr(original, field) == getattr(masked, field) for field in KEPT_FIELDS
            )
            counts["pictures"] += 1
            counts["pictures_kept_fields"] += kept
            counts["pictures_changed"] += not np.array_equal(original.data, masked.data)
            if stamp in sample_stamps:
                recorded = cv2.imread(str(masked_recording.image_file(CAMERAS[topic], stamp)))
                equal = np.array_equal(bgr_pixels(masked), recorded)
                counts["samples"] += 1
                counts["samples_equal"] += equal
                print(
                    f"{topic} {(stamp - stamps[0]) / NANOSECONDS_PER_SECOND:5.1f} s: equals the masked recording: {equal}"
                )
            if topic == LEFT_CAMERA_TOPIC and stamp in sheet_stamps:
                second = (stamp - stamps[0]) / NANOSECONDS_PER_SECOND
                sheet.append(sheet_row(bgr_pixels(original), bgr_pixels(masked), second))

    others = counts["messages"] - counts["pictures"]
    print()
    print(f"messages walked: {counts['messages']} (each bag holds {message_count})")
    print(f"other messages byte for byte the same: {counts['identical']} of {others}")
    print(f"pictures with every field but the pixels kept: {counts['pictures_kept_fields']} of {counts['pictures']}")
    print(f"pictures whose pixels changed: {counts['pictures_changed']} of {counts['pictures']}")
    print(f"sample pictures equal to the masked recording: {counts['samples_equal']} of {counts['samples']}")
    print("problems: " + ("; ".join(problems) if problems else "none"))
    arguments.out_folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(arguments.out_folder / "sheet.jpg"), np.vstack(sheet))
    print(f"sheet: {arguments.out_folder / 'sheet.jpg'}")
