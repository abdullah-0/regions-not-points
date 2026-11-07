"""Are drive 01's left and right pictures on the same rows, and does our matcher's disparity agree with a free 2D match?
At chosen moments: corners in the left picture, followed into the right picture by the follower with no limit to rows
(3 pyramid levels, there and back within 1 px). Reports the vertical gap and the free match's horizontal gap minus our
stereo disparity, near (disparity over 20 px) and far. Run in the container: PYTHONPATH=~/src python3 left_right.py <seconds...>
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from corners import corner_detector
from experiment import DATASETS
from motion_gate.point_test import TRACKING_LEVELS, round_trip
from motion_gate.stereo import RIGHT_CAMERA, grey_picture, stereo_frame, stereo_rig
from recording import NANOSECONDS_PER_SECOND, Recording

RECORDING = Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01")
SETTINGS = Path.home() / "src" / "settings" / "kitti_2011_10_03_stereo.yaml"

rig = stereo_rig(SETTINGS)
detector = corner_detector(SETTINGS)
stamps = RECORDING.image_timestamps_ns()
print("second  corners  vertical gap px (median, middle half)  free minus ours px: near  far   share of near with |gap|>0.5")
for at_s in [float(x) for x in sys.argv[1:]]:
    stamp = min(stamps, key=lambda s: abs((s - stamps[0]) / NANOSECONDS_PER_SECOND - at_s))
    frame = stereo_frame(rig, RECORDING, stamp)
    left = frame.left
    right = rig.straightened(grey_picture(RECORDING, RIGHT_CAMERA, stamp), RIGHT_CAMERA)
    corners = cv2.KeyPoint_convert(detector.detect(left)).astype(np.float32)
    seed = corners.copy()
    rows = np.rint(corners[:, 1]).astype(int)
    columns = np.rint(corners[:, 0]).astype(int)
    ours = frame.disparity_px[rows, columns]
    seed[:, 0] -= np.where(ours > 0, ours, 0)
    matched, kept = round_trip(left, right, corners, seed, TRACKING_LEVELS)
    kept &= ours > 0
    vertical = matched[kept, 1] - corners[kept, 1]
    free = corners[kept, 0] - matched[kept, 0]
    gap = free - ours[kept]
    near = ours[kept] > 20
    q1, q3 = np.percentile(vertical, [25, 75])
    print(
        f"{at_s:6.1f}  {kept.sum():7d}  {np.median(vertical):+8.3f} ({q1:+.2f} to {q3:+.2f})"
        f"                    {np.median(gap[near]):+6.3f}  {np.median(gap[~near]):+6.3f}   {np.mean(np.abs(gap[near]) > 0.5):.2f}"
    )
