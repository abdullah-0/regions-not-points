# Probe 2026-11-08: share of each picture under VIODE's moving and parked vehicle labels, every 20th picture, left camera.
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path.home() / "src"))
from experiment import viode_recording
from motion_gate.labels import COLOUR_LIST, LABEL_LISTS, packed


def colours(place, word):
    with open(LABEL_LISTS / f"vehicle_ids_{place}.txt", newline="") as rows:
        ids = {int(r["id"]) for r in csv.DictReader(rows, skipinitialspace=True) if word in r["name"]}
    with open(COLOUR_LIST, newline="") as rows:
        return np.array([packed(int(r["r"]), int(r["g"]), int(r["b"])) for r in csv.DictReader(rows) if int(r["id"]) in ids], dtype=np.uint32)


for place in ("parking_lot", "city_day"):
    moving, parked = colours(place, "dynamic"), colours(place, "static")
    for level in ("none", "mid", "high"):
        recording = viode_recording(place, level)
        shares = []
        for stamp in recording.image_timestamps_ns()[::20]:
            label = cv2.imread(str(recording.label_file(0, stamp)))
            b, g, r = (label[..., c].astype(np.uint32) for c in range(3))
            code = packed(r, g, b)
            shares.append((np.isin(code, moving).mean(), np.isin(code, parked).mean()))
        shares = np.array(shares) * 100
        print(f"{place:12s} {level:5s} pictures {len(shares):3d}  moving mean {shares[:,0].mean():5.2f}%  parked mean {shares[:,1].mean():5.2f}%  parked max {shares[:,1].max():5.1f}%  pictures with parked {np.mean(shares[:,1]>0)*100:4.0f}%")
