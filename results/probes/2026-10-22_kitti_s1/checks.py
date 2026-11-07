"""F5-T1-S1 checks on KITTI drive 2011_10_03_drive_0042 (odometry 01).

Run in the container: python3 -I checks.py ~/datasets/kitti/raw/2011_10_03 ~/datasets/kitti/odometry/dataset/poses/01.txt
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def stamps(path):
    # KITTI stamps: "2011-10-03 14:34:33.123456789"; keep microseconds.
    out = []
    for line in Path(path).read_text().split("\n"):
        line = line.strip()
        if not line:
            continue
        day, clock = line.split(" ")
        whole, frac = clock.split(".")
        t = datetime.fromisoformat(f"{day} {whole}").timestamp()
        out.append(t + int(frac) * 1e-9)
    return np.array(out)


def describe(name, t):
    dt = np.diff(t)
    print(f"{name}: {len(t)} stamps over {t[-1] - t[0]:.2f} s, "
          f"median step {np.median(dt) * 1e3:.2f} ms ({1 / np.median(dt):.1f} Hz), "
          f"min {dt.min() * 1e3:.2f} ms, max {dt.max() * 1e3:.2f} ms, "
          f"steps over 1.5x median: {(dt > 1.5 * np.median(dt)).sum()}, "
          f"backwards: {(dt <= 0).sum()}")


day = Path(sys.argv[1])
sync = day / "2011_10_03_drive_0042_sync"
extract = day / "2011_10_03_drive_0042_extract"
poses = np.loadtxt(sys.argv[2])

print("calibration files:", sorted(p.name for p in day.glob("calib_*.txt")))
for cam in ("image_00", "image_01"):
    n = len(list((sync / cam / "data").glob("*.png")))
    print(f"sync {cam}: {n} pictures")
print(f"poses/01.txt: {len(poses)} poses (odometry frames 0 to 1100)")

t_cam0 = stamps(sync / "image_00" / "timestamps.txt")
t_cam1 = stamps(sync / "image_01" / "timestamps.txt")
describe("sync image_00", t_cam0)
print(f"left/right stamp gap: max {np.abs(t_cam0 - t_cam1).max() * 1e3:.3f} ms")

t_imu = stamps(extract / "oxts" / "timestamps.txt")
n_imu = len(list((extract / "oxts" / "data").glob("*.txt")))
print(f"unsynced oxts data files: {n_imu}")
describe("unsynced oxts", t_imu)

# The IMU must cover the 1,101 odometry frames.
t_odo = t_cam0[:len(poses)]
print(f"odometry span {t_odo[0]:.3f} to {t_odo[-1]:.3f}; "
      f"IMU span {t_imu[0]:.3f} to {t_imu[-1]:.3f}; "
      f"IMU starts {t_odo[0] - t_imu[0]:.2f} s before, ends {t_imu[-1] - t_odo[-1]:.2f} s after")

# Distance travelled: poses against the OXTS forward speed (field 9, vf).
step = np.linalg.norm(np.diff(poses[:, [3, 7, 11]], axis=0), axis=1)
vf = np.array([float((sync / "oxts" / "data" / f"{i:010d}.txt").read_text().split()[8])
               for i in range(len(poses))])
oxts_step = 0.5 * (vf[:-1] + vf[1:]) * np.diff(t_odo)
print(f"path length: poses {step.sum():.1f} m, sync OXTS speed x time {oxts_step.sum():.1f} m; "
      f"speed {vf.min() * 3.6:.0f} to {vf.max() * 3.6:.0f} km/h")
# Shifting one series against the other shows whether frame i of the sync
# folder is pose i (best lag 0).
for lag in (-2, -1, 0, 1, 2):
    a = step[max(0, lag):len(step) + min(0, lag)]
    b = oxts_step[max(0, -lag):len(oxts_step) + min(0, -lag)]
    print(f"  lag {lag:+d}: mean |pose step - OXTS step| {np.abs(a - b).mean() * 100:.2f} cm")
