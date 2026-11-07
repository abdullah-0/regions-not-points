"""Does the pictures' distance error follow the turn rate? Per second: the GPS/IMU unit's turn rate about up (wu) and
ORB-SLAM3 alone's path over the true path (10 runs), and the correlation over the first 60 s.
Run: python3 turn_link.py <oxts data folder> <true path csv> <alone runs folder>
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


turns, ratios = [], []
print("second  turn rate deg/s  alone/true - 1 (percent)  forward accel m/s2")
for second in range(0, 60):
    inside = (t >= second) & (t < second + 1)
    true_speed = speed(t, true[:, 1:4], inside)
    alone = median(speed((r[:, 0] - true[0, 0]) / 1e9, r[:, 1:4], ((r[:, 0] - true[0, 0]) / 1e9 >= second) & ((r[:, 0] - true[0, 0]) / 1e9 < second + 1)) for r in runs)
    turn = np.degrees(oxts[inside, 22].mean())
    turns.append(turn)
    ratios.append((alone / true_speed - 1) * 100)
    if second <= 34:
        print(f"{second:6d}  {turn:15.2f}  {ratios[-1]:24.1f}  {oxts[inside, 14].mean():18.2f}")
print(f"correlation over 0 to 59 s, turn rate against distance error: {np.corrcoef(turns, ratios)[0, 1]:+.2f}")
slope, offset = np.polyfit(turns, ratios, 1)
print(f"straight line: error {slope:+.2f} percent per deg/s, {offset:+.2f} percent at no turn")
