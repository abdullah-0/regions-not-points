"""Does our matcher's depth make the first seconds' fits long? Fit C of speed_fits.py (seeded from the true motion, wide
prior) twice per pair: with our stereo matcher's disparity, and with the disparity of a free 2D match from left to right
at each followed corner (3 pyramid levels, there and back within 1 px, at most 2 px off the row), in both pictures.
Changes nothing in src/. Run in the container: PYTHONPATH=~/src python3 free_depth_fits.py <end s> <out csv>
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from corners import corner_detector
from experiment import DATASETS
from motion_gate.camera_motion import PairMotion, TrueMotion, fitted_motion, imu_rows, true_path
from motion_gate.point_test import TRACKING_LEVELS, landing_px, round_trip, tested_motions, tracked
from motion_gate.stereo import RIGHT_CAMERA, grey_picture, stereo_frame, stereo_rig
from recording import NANOSECONDS_PER_SECOND, Recording

RECORDING = Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01")
SETTINGS = Path.home() / "src" / "settings" / "kitti_2011_10_03_stereo.yaml"
WIDE = (1.0**2 * np.eye(3), 0.05**2 * np.eye(3))
OFF_ROW_PX = 2.0


def free_disparity(rig, frame, points_px):
    """A disparity picture holding, at each point's pixel, the free left-to-right match's horizontal gap."""
    right = rig.straightened(grey_picture(RECORDING, RIGHT_CAMERA, frame.stamp_ns), RIGHT_CAMERA)
    columns, rows = np.rint(points_px).astype(int).T
    ours = frame.disparity_px[rows, columns]
    seed = points_px.copy()
    seed[:, 0] -= np.where(ours > 0, ours, 20.0)
    matched, kept = round_trip(frame.left, right, points_px.astype(np.float32), seed.astype(np.float32), TRACKING_LEVELS)
    kept &= np.abs(matched[:, 1] - points_px[:, 1]) <= OFF_ROW_PX
    picture = np.full(frame.disparity_px.shape, -1.0, dtype=np.float32)
    gap = points_px[:, 0] - matched[:, 0]
    good = kept & (gap > 0)
    picture[rows[good], columns[good]] = gap[good]
    return picture


def main():
    end_s, out_file = float(sys.argv[1]), Path(sys.argv[2])
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    stamps = [stamp for stamp in stamps if (stamp - stamps[0]) / NANOSECONDS_PER_SECOND <= end_s]
    rows = []
    first = stereo_frame(rig, RECORDING, stamps[0])
    for stamp in stamps[1:]:
        second = stereo_frame(rig, RECORDING, stamp)
        true_step = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        corners_px = cv2.KeyPoint_convert(detector.detect(first.left)).astype(np.float32)
        first_px, second_px = tracked(first.left, second.left, corners_px, landing_px(rig, true_step, first.disparity_px, corners_px))
        pair = PairMotion(true_step, *WIDE)
        row = {"time_s": f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:.2f}", "true_m": f"{np.linalg.norm(true_step[:3, 3]):.4f}"}
        free_first = replace(first, disparity_px=free_disparity(rig, first, first_px))
        free_second = replace(second, disparity_px=free_disparity(rig, second, second_px))
        for name, frames in (("ours", (first, second)), ("free", (free_first, free_second))):
            motions = tested_motions(rig, pair, *frames, first_px, second_px)
            fit = fitted_motion(motions, true_step)
            row[f"{name}_m"] = "" if fit is None else f"{np.linalg.norm(fit[0][:3, 3]):.4f}"
            row[f"{name}_corners"] = int(np.isfinite(motions.mahalanobis_squared).sum())
        rows.append(row)
        first = second
    with open(out_file, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for start, end in ((0.3, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 35)):
        part = [r for r in rows if start <= float(r["time_s"]) < end]
        cells = []
        for name in ("ours", "free"):
            values = [float(r[f"{name}_m"]) / float(r["true_m"]) - 1 for r in part if r[f"{name}_m"]]
            corners = np.median([r[f"{name}_corners"] for r in part])
            cells.append(f"{name} {np.median(values) * 100:+5.1f}% ({corners:.0f} corners)")
        print(f"{start:4.1f}-{end:<4}  " + "   ".join(cells))


if __name__ == "__main__":
    main()
