"""Our own motion's speed on KITTI drive 01: why are the fits it accepts too long? Pair by pair, true path beside it, no SLAM.

Steps OwnMotion through the pairs exactly as src's tested_pairs does and records, for each pair, the fit it is offered,
whether it took it, and the innovation score (how far the fit's shift is from its guess, in its own uncertainty).
Beside it, four fits from the pictures alone. Each starts with a wide prior, so nothing is flagged by our guess and only
the fit's own pruning drops corners:
  B  seeded from our own guess (src's follower: seeded search, old search within 50 px)
  C  seeded from the true motion (same follower)
  D  no seed: the old follower over 3 pyramid levels
  E  as D, with the depths the stereo search clamps (63 px, 6.1 m) counted as no depth
Changes nothing in src/.
Run in the container: PYTHONPATH=~/src python3 speed_fits.py <end s> <out csv>
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from corners import corner_detector
from experiment import DATASETS
from motion_gate.camera_motion import PairMotion, TrueMotion, fitted_motion, imu_rows, true_path
from motion_gate.point_test import TRACKING_LEVELS, landing_px, point_motions, round_trip, tested_motions, tracked
from motion_gate.stereo import stereo_frame, stereo_rig
from ours.own_motion import OwnMotion
from ours.regions import without_clamp
from recording import NANOSECONDS_PER_SECOND, Recording

RECORDING = Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01")
SETTINGS = Path.home() / "src" / "settings" / "kitti_2011_10_03_stereo.yaml"
WIDE_SHIFT_M = 1.0
WIDE_TURN_RAD = 0.05
WAYS = ("B_seed_ours", "C_seed_true", "D_no_seed", "E_no_seed_no_clamp")


class WatchedMotion(OwnMotion):
    def take(self, fit):
        self.offered = fit
        self.offered_from_layers = self.trusting_layers
        self.score = None
        super().take(fit)

    def refresh_speed(self, moved, fused, fused_covariance):
        self.score = self.innovation_score(moved, fused, fused_covariance)
        self.fused_shift = fused[:3, 3].copy()
        return super().refresh_speed(moved, fused, fused_covariance)


def wide(first_to_second):
    return PairMotion(first_to_second, WIDE_SHIFT_M**2 * np.eye(3), WIDE_TURN_RAD**2 * np.eye(3))


def pictures_fit(rig, detector, first, second, start, seed):
    corners_px = cv2.KeyPoint_convert(detector.detect(first.left)).astype(np.float32)
    if seed is None:
        forward, kept = round_trip(first.left, second.left, corners_px, None, TRACKING_LEVELS)
        first_px, second_px = corners_px[kept], forward[kept]
    else:
        first_px, second_px = tracked(first.left, second.left, corners_px, landing_px(rig, seed, first.disparity_px, corners_px))
    fit = fitted_motion(tested_motions(rig, wide(start), first, second, first_px, second_px), start)
    return None if fit is None else fit[0][:3, 3]


def length(shift):
    return "" if shift is None else f"{np.linalg.norm(shift):.4f}"


def error_cm(shift, true_shift):
    return "" if shift is None else f"{np.linalg.norm(shift - true_shift) * 100:.1f}"


def main():
    end_s, out_file = float(sys.argv[1]), Path(sys.argv[2])
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    motion = WatchedMotion(imu, rig, stamps[0])
    stamps = [stamp for stamp in stamps if (stamp - stamps[0]) / NANOSECONDS_PER_SECOND <= end_s]

    rows = []
    first = stereo_frame(rig, RECORDING, stamps[0])
    for stamp in stamps[1:]:
        second = stereo_frame(rig, RECORDING, stamp)
        sigma_before = np.sqrt(np.trace(motion.state_covariance[:3, :3]) / 3)
        pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
        guess = pair.first_to_second.copy()
        motions = point_motions(rig, detector, pair, first, second, motion.refit)
        motion.after_test(motions, first, second)
        true_step = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        true_shift = true_step[:3, 3]
        offered = None if motion.offered is None else motion.offered[0][:3, 3]
        row = {
            "time_s": f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:.2f}",
            "true_m": length(true_shift),
            "guess_m": length(guess[:3, 3]),
            "guess_error_cm": error_cm(guess[:3, 3], true_shift),
            "speed_sigma_before_m_s": f"{sigma_before:.3f}",
            "offered_m": length(offered),
            "offered_error_cm": error_cm(offered, true_shift),
            "offered_from": "" if offered is None else ("floor" if motion.offered_from_layers else "calm"),
            "score": "" if motion.score is None else f"{motion.score:.1f}",
            "taken": int(motion.refreshed),
        }
        clamp_free = (without_clamp(first), without_clamp(second))
        fits = {
            "B_seed_ours": pictures_fit(rig, detector, first, second, guess, guess),
            "C_seed_true": pictures_fit(rig, detector, first, second, true_step, true_step),
            "D_no_seed": pictures_fit(rig, detector, first, second, guess, None),
            "E_no_seed_no_clamp": pictures_fit(rig, detector, *clamp_free, guess, None),
        }
        for way, shift in fits.items():
            row[f"{way}_m"] = length(shift)
            row[f"{way}_error_cm"] = error_cm(shift, true_shift)
        rows.append(row)
        print(", ".join(f"{key} {row[key]}" for key in ("time_s", "true_m", "guess_m", "offered_m", "taken")), flush=True)
        first = second

    with open(out_file, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
