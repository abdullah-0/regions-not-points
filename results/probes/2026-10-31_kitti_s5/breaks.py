"""For each run: path length, and the seconds where its speed is under half the true speed."""
import sys
from pathlib import Path

import numpy as np

true = np.loadtxt(sys.argv[2], delimiter=",", comments="#")
t0 = true[0, 0]


def per_second(a):
    t = (a[:, 0] - t0) / 1e9
    out = {}
    for s in range(int(t[-1])):
        i = (t >= s) & (t < s + 1)
        if i.sum() > 1:
            # Path over the time the poses inside this second span, not over a whole second.
            out[s] = np.linalg.norm(np.diff(a[i, 1:4], axis=0), axis=1).sum() / (t[i][-1] - t[i][0])
    return out


truth = per_second(true)
for run in sorted(Path(sys.argv[1]).glob("kitti_odometry_01_*"), key=lambda p: int(p.name.rsplit("_", 1)[1])):
    a = np.loadtxt(run / "f_run.txt")
    speed = per_second(a)
    slow = [s for s in truth if speed.get(s, 0) < 0.5 * truth[s]]
    length = np.linalg.norm(np.diff(a[:, 1:4], axis=0), axis=1).sum()
    span = f"{slow[0]} to {slow[-1]} s ({len(slow)} s)" if slow else "none"
    print(f"{run.name}: path {length:.0f} m of 2456, slow seconds {span}")
