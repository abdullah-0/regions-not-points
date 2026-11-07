"""F5-T1-S3: the left picture of drive 01 every 5 s, small, to choose the moments for the stage sheets.

Run in the container: PYTHONPATH=~/src python3 strip.py
"""

import cv2
import numpy as np

from experiment import DATASETS
from motion_gate.stereo import LEFT_CAMERA, grey_picture
from recording import NANOSECONDS_PER_SECOND, Recording

RECORDING = Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01")
EVERY_S = 5.0
SCALE = 0.25
COLUMNS = 4


def main():
    stamps = np.array(RECORDING.image_timestamps_ns())
    tiles = []
    for at_s in np.arange(0, (stamps[-1] - stamps[0]) / NANOSECONDS_PER_SECOND, EVERY_S):
        index = int(np.argmin(np.abs(stamps - stamps[0] - at_s * NANOSECONDS_PER_SECOND)))
        picture = cv2.resize(grey_picture(RECORDING, LEFT_CAMERA, stamps[index]), None, fx=SCALE, fy=SCALE)
        picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
        cv2.putText(picture, f"{at_s:.0f} s", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(picture)
    while len(tiles) % COLUMNS:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
    cv2.imwrite("strip.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(tiles)} tiles")


if __name__ == "__main__":
    main()
