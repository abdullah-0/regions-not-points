# Probe 2026-11-08: which label ids cover each picture, to see whether parked cars hide under ids the vehicle list omits.
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path.home() / "src"))
from experiment import viode_recording
from motion_gate.labels import COLOUR_LIST, packed

with open(COLOUR_LIST, newline="") as rows:
    id_of = {packed(int(r["r"]), int(r["g"]), int(r["b"])): int(r["id"]) for r in csv.DictReader(rows)}
place, level, picture = sys.argv[1], sys.argv[2], int(sys.argv[3])
recording = viode_recording(place, level)
stamp = recording.image_timestamps_ns()[picture]
label = cv2.imread(str(recording.label_file(0, stamp)))
b, g, r = (label[..., c].astype(np.uint32) for c in range(3))
codes, counts = np.unique(packed(r, g, b), return_counts=True)
for code, count in sorted(zip(codes, counts), key=lambda x: -x[1])[:25]:
    print(f"id {id_of.get(int(code), '?'):>4}  {count / label[..., 0].size * 100:5.1f}%")
image = cv2.imread(str(recording.image_file(0, stamp)))
cv2.imwrite(f"/home/ubuntu/results/probes/2026-11-08_label_{place}_{level}_{picture}.jpg", np.hstack([image, label]))
