"""Is KITTI's true path slow in drive 01's first seconds? Per second: the GPS/IMU unit's own forward speed and its GPS
quality, the true path's speed (odometry poses, as the bench reads them), and ORB-SLAM3 alone's speed (10 runs).
Speeds are path over the time the samples span. Run: python3 oxts_speed.py <oxts data folder> <true path csv> <alone runs folder>
"""

import sys
from pathlib import Path
from statistics import median

import numpy as np

oxts = np.array([np.loadtxt(f) for f in sorted(Path(sys.argv[1]).glob("*.txt"))])[:1101]
true = np.loadtxt(sys.argv[2], delimiter=",", comments="#")
t = (true[:, 0] - true[0, 0]) / 1e9
runs = [np.loadtxt(f) for f in sorted(Path(sys.argv[3]).glob("kitti_odometry_01_*/f_run.txt"))]


def speed(times, positions, inside):
    p, s = positions[inside], times[inside]
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / (s[-1] - s[0])


print("second  oxts vf  true path  alone (median)  alone/true  oxts/true  pos acc m  vel acc m/s  sats  posmode  velmode")
for second in range(0, 31):
    inside = (t >= second) & (t < second + 1)
    true_speed = speed(t, true[:, 1:4], inside)
    alone = median(speed((r[:, 0] - true[0, 0]) / 1e9, r[:, 1:4], ((r[:, 0] - true[0, 0]) / 1e9 >= second) & ((r[:, 0] - true[0, 0]) / 1e9 < second + 1)) for r in runs)
    rows = oxts[inside]
    vf = rows[:, 8].mean()
    print(
        f"{second:6d}  {vf:7.2f}  {true_speed:9.2f}  {alone:14.2f}  {alone / true_speed:10.3f}  {vf / true_speed:9.3f}  "
        f"{rows[:, 23].mean():9.2f}  {rows[:, 24].mean():11.3f}  {rows[:, 26].mean():4.0f}  {sorted(set(rows[:, 27].astype(int)))}  {sorted(set(rows[:, 28].astype(int)))}"
    )
