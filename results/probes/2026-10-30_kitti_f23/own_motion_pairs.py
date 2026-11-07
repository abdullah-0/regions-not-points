"""F-23, first measure: our own motion against the true motion, pair by pair, on KITTI drive 01.

Drives src/ours/own_motion.py's OwnMotion through the repo's tested_pairs, as verify_port.py did for VIODE on
2026-10-17. Changes nothing in src/.
Run in the container: PYTHONPATH=~/src python3 own_motion_pairs.py <end s> <out folder>
"""

import sys
from pathlib import Path

import numpy as np

from corners import corner_detector
from experiment import DATASETS, write_table
from motion_gate.camera_motion import FIT_CONFIDENCE, TrueMotion, imu_rows, is_calm, true_path
from motion_gate.point_test import tested_pairs
from motion_gate.stereo import stereo_rig
from ours.layers import CEILING, FLOOR
from ours.own_motion import OwnMotion
from recording import NANOSECONDS_PER_SECOND, Recording

RECORDING = Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01")
SETTINGS = Path.home() / "src" / "settings" / "kitti_2011_10_03_stereo.yaml"


def height(motion, name):
    value = motion.layers.heights[name]
    return "" if value is None else f"{value:.2f}"


def main():
    end_s, out_folder = float(sys.argv[1]), Path(sys.argv[2])
    out_folder.mkdir(parents=True, exist_ok=True)
    rig = stereo_rig(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    imu = imu_rows(RECORDING)
    stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if truth.covers(stamp) and imu.covers(stamp)]
    motion = OwnMotion(imu, rig, stamps[0])
    stamps = [stamp for stamp in stamps if (stamp - stamps[0]) / NANOSECONDS_PER_SECOND <= end_s]

    rows = []
    for first, second, pair, motions in tested_pairs(rig, corner_detector(SETTINGS), motion, RECORDING, stamps):
        duration_s = (second.stamp_ns - first.stamp_ns) / NANOSECONDS_PER_SECOND
        true_step = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        own_m, true_m = np.linalg.norm(pair.first_to_second[:3, 3]), np.linalg.norm(true_step[:3, 3])
        rows.append(
            {
                "time_s": f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:.2f}",
                "own_step_m": f"{own_m:.3f}",
                "true_step_m": f"{true_m:.3f}",
                "step_error_cm": f"{np.linalg.norm(pair.first_to_second[:3, 3] - true_step[:3, 3]) * 100:.1f}",
                "own_speed_m_s": f"{np.linalg.norm(motion.speed_and_gravity[:3]):.2f}",
                "true_speed_m_s": f"{true_m / duration_s:.2f}",
                "speed_sigma_m_s": f"{np.sqrt(np.trace(motion.state_covariance[:3, :3]) / 3):.2f}",
                "tested": int(motions.tested.sum()),
                "flagged": int(motions.flagged(FIT_CONFIDENCE).sum()),
                "calm": int(is_calm(motions)),
                "trusting_layers": int(motion.trusting_layers),
                "refreshed": int(motion.refreshed),
                "refused_in_row": motion.refused_in_row,
                "widened": int(motion.widened),
                "floor_m": height(motion, FLOOR),
                "ceiling_m": height(motion, CEILING),
            }
        )
    write_table(out_folder / f"pairs_to_{end_s:.0f}s.csv", rows)
    for row in rows[:12] + rows[12::10]:
        print(
            f"{row['time_s']:>6} s  own {row['own_step_m']} m  true {row['true_step_m']} m  error {row['step_error_cm']:>6} cm  "
            f"speed own {row['own_speed_m_s']:>5} true {row['true_speed_m_s']:>5} (sigma {row['speed_sigma_m_s']})  "
            f"tested {row['tested']:>4} flagged {row['flagged']:>4}  calm {row['calm']} layers {row['trusting_layers']} "
            f"refreshed {row['refreshed']} refused {row['refused_in_row']:>3} widened {row['widened']}  "
            f"floor {row['floor_m']:>6} ceiling {row['ceiling_m']:>6}"
        )


if __name__ == "__main__":
    main()
