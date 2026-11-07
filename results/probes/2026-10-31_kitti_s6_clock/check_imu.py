"""F5-T1-S2: does the IMU of the converted drive 01 line up with its true path?

Reads the recording through the bench's own code. Changes nothing in src/.
Run in the container: PYTHONPATH=~/src python3 check_imu.py
"""

import numpy as np
from scipy.spatial.transform import Rotation

from experiment import DATASETS
from motion_gate.camera_motion import imu_rows, preintegrated, true_path
from motion_gate.stereo import stereo_rig
from recording import NANOSECONDS_PER_SECOND, Recording

RECORDING = Recording("kitti_drive_0047", DATASETS / "kitti" / "drive_0047")
SETTINGS = "/home/ubuntu/src/settings/kitti_2011_10_03_stereo.yaml"
CLOCK_SHIFTS_MS = range(-50, 101, 5)
SHIFT_CHECK_CLOCKS_MS = (0, 50)
SPAN_PICTURES = 4


def turn_errors_deg(rows, path, stamps, shift_s):
    errors, true_turns = [], []
    for first, second in zip(stamps[:-1], stamps[1:]):
        start_s, end_s = rows.seconds_since_start(first) + shift_s, rows.seconds_since_start(second) + shift_s
        imu_turn = preintegrated(rows, start_s, end_s, np.zeros(3)).turn
        true_turn = path.body_pose(first)[:3, :3].T @ path.body_pose(second)[:3, :3]
        errors.append(np.degrees(Rotation.from_matrix(true_turn.T @ imu_turn).magnitude()))
        true_turns.append(np.degrees(Rotation.from_matrix(true_turn).magnitude()))
    return np.array(errors), np.array(true_turns)


def main():
    rig = stereo_rig(SETTINGS)
    print(f"rig: focal {rig.focal_x_px:.3f} px, centre ({rig.centre_x_px:.2f}, {rig.centre_y_px:.2f}), "
          f"baseline {rig.baseline_m:.5f} m, pictures already straight: {rig.straightening_maps is None}")

    rows, path = imu_rows(RECORDING), true_path(RECORDING)
    stamps = RECORDING.image_timestamps_ns()
    steps_ms = np.diff(rows.seconds) * 1000
    print(f"IMU: {len(rows.seconds)} rows, steps {steps_ms.min():.1f} to {steps_ms.max():.1f} ms; "
          f"pictures: {len(stamps)} over {RECORDING.duration_s:.1f} s")

    print("\n1. Turn between picture pairs, IMU against the true path (no gyro bias)")
    for shift_ms in CLOCK_SHIFTS_MS:
        errors, true_turns = turn_errors_deg(rows, path, stamps, shift_ms / 1000)
        print(f"  IMU clock {shift_ms:+4d} ms: error median {np.median(errors):.4f} deg, "
              f"95 % {np.percentile(errors, 95):.4f}, worst {errors.max():.4f}"
              + (f"   (true turn per pair: median {np.median(true_turns):.3f} deg, worst {true_turns.max():.3f})"
                 if shift_ms == 0 else ""))

    for clock_ms in SHIFT_CHECK_CLOCKS_MS:
        shift_check(rows, path, stamps, clock_ms)


def shift_check(rows, path, stamps, clock_ms):
    print(f"\n2. Shift over {SPAN_PICTURES + 1} pictures, IMU from the true speed, gravity fitted, IMU clock {clock_ms:+d} ms")
    seconds = np.array([(stamp - stamps[0]) / NANOSECONDS_PER_SECOND for stamp in stamps])
    poses = [path.body_pose(stamp) for stamp in stamps]
    positions = np.array([pose[:3, 3] for pose in poses])
    left, right, gaps, durations = [], [], [], []
    for i in range(1, len(stamps) - SPAN_PICTURES):
        j = i + SPAN_PICTURES
        speed = (positions[i + 1] - positions[i - 1]) / (seconds[i + 1] - seconds[i - 1])
        clock_s = clock_ms / 1000
        moved = preintegrated(rows, rows.seconds_since_start(stamps[i]) + clock_s, rows.seconds_since_start(stamps[j]) + clock_s, np.zeros(3))
        gap = positions[j] - positions[i] - speed * moved.duration_s - poses[i][:3, :3] @ moved.shift_m
        gaps.append(gap)
        durations.append(moved.duration_s)
    gaps, durations = np.array(gaps), np.array(durations)
    weights = durations**2 / 2
    gravity = (gaps * weights[:, None]).sum(axis=0) / (weights**2).sum()
    errors = np.linalg.norm(gaps - weights[:, None] * gravity, axis=1)
    travelled = np.linalg.norm(positions[1 + SPAN_PICTURES:len(stamps)] - positions[1:len(stamps) - SPAN_PICTURES], axis=1)
    print(f"  gravity fitted: {np.linalg.norm(gravity):.3f} m/s^2 (Karlsruhe about 9.81)")
    print(f"  span {np.median(durations):.3f} s, travel median {np.median(travelled):.2f} m")
    print(f"  shift error: median {np.median(errors) * 100:.2f} cm, 95 % {np.percentile(errors, 95) * 100:.2f}, "
          f"worst {errors.max() * 100:.2f} at {seconds[1 + errors.argmax()]:.1f} s; "
          f"as a share of travel, median {np.median(errors / travelled) * 100:.2f} %")
    for start_s in range(0, int(seconds[-1]), 30):
        inside = (seconds[1:len(stamps) - SPAN_PICTURES] >= start_s) & (seconds[1:len(stamps) - SPAN_PICTURES] < start_s + 30)
        print(f"    {start_s:3d} to {start_s + 30:3d} s: median {np.median(errors[inside]) * 100:.2f} cm, "
              f"worst {errors[inside].max() * 100:.2f}")


if __name__ == "__main__":
    main()
