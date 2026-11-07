import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from recording import Recording

LABEL_LISTS = Path.home() / "datasets" / "viode" / "segmentation"
COLOUR_LIST = LABEL_LISTS / "rgb_ids.txt"
MOVING = "dynamic"


def packed(red, green, blue):
    return (red << 16) | (green << 8) | blue


def moving_vehicle_ids(place):
    vehicle_list = LABEL_LISTS / f"vehicle_ids_{place}.txt"
    if not vehicle_list.is_file():
        raise SystemExit(f"No list of vehicles for '{place}': {vehicle_list}")
    with open(vehicle_list, newline="") as rows:
        return {int(row["id"]) for row in csv.DictReader(rows, skipinitialspace=True) if MOVING in row["name"]}


def moving_colours(place):
    moving_ids = moving_vehicle_ids(place)
    with open(COLOUR_LIST, newline="") as rows:
        return np.array(
            [
                packed(int(row["r"]), int(row["g"]), int(row["b"]))
                for row in csv.DictReader(rows)
                if int(row["id"]) in moving_ids
            ],
            dtype=np.uint32,
        )


@dataclass(frozen=True)
class MovingLabels:
    recording: Recording
    colours: np.ndarray

    def mask(self, camera, stamp_ns):
        label_file = self.recording.label_file(camera, stamp_ns)
        label = cv2.imread(str(label_file))
        if label is None:
            raise SystemExit(f"No label picture: {label_file}")
        blue, green, red = (label[..., channel].astype(np.uint32) for channel in range(3))
        return np.isin(packed(red, green, blue), self.colours)


def moving_labels(recording):
    return MovingLabels(recording, moving_colours(recording.folder.parent.name))
