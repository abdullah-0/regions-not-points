"""F5-T1-S2: real frames from the converted drive 01, left picture over right picture.

Run in the container: PYTHONPATH=~/src python3 frames.py <seconds> ... [--out frames.png]
"""

import argparse

import cv2
import numpy as np

from check_imu import RECORDING
from motion_gate.stereo import LEFT_CAMERA, RIGHT_CAMERA, grey_picture
from recording import NANOSECONDS_PER_SECOND

LABEL_HEIGHT_PX = 28


def labelled(picture, text):
    band = np.full((LABEL_HEIGHT_PX, picture.shape[1]), 255, np.uint8)
    cv2.putText(band, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
    return np.vstack([band, picture])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seconds", type=float, nargs="+")
    parser.add_argument("--out", default="frames.png")
    parser.add_argument("--left-only", action="store_true")
    arguments = parser.parse_args()
    stamps = np.array(RECORDING.image_timestamps_ns())
    seconds = (stamps - stamps[0]) / NANOSECONDS_PER_SECOND
    rows = []
    for wanted in arguments.seconds:
        k = int(np.argmin(np.abs(seconds - wanted)))
        left = grey_picture(RECORDING, LEFT_CAMERA, stamps[k])
        rows.append(labelled(left, f"{seconds[k]:.2f} s, picture {k}, left camera"))
        if not arguments.left_only:
            rows.append(labelled(grey_picture(RECORDING, RIGHT_CAMERA, stamps[k]), f"{seconds[k]:.2f} s, picture {k}, right camera"))
    cv2.imwrite(arguments.out, np.vstack(rows))
    print(f"{arguments.out}: {len(arguments.seconds)} moments")


if __name__ == "__main__":
    main()
