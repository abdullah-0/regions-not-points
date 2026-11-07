import sys

import numpy as np

est = np.loadtxt(sys.argv[1])
alone = np.loadtxt(sys.argv[2])
true = np.loadtxt(sys.argv[3], delimiter=",", comments="#")
t0 = est[0, 0]


def speed_per_second(a, scale):
    t = (a[:, 0] - t0) / scale
    p = a[:, 1:4]
    out = {}
    for s in range(int(t[-1])):
        i = (t >= s) & (t < s + 1)
        if i.sum() > 1:
            # Path over the time the poses inside this second span, not over a whole second.
            out[s] = np.linalg.norm(np.diff(p[i], axis=0), axis=1).sum() / (t[i][-1] - t[i][0])
    return out


ours, solo = speed_per_second(est, 1e9), speed_per_second(alone, 1e9)
truth = speed_per_second(true, 1e9)
print("s    true  alone  ours   (m per second)")
for s in range(0, 114, 2):
    print(f"{s:3d}  {truth.get(s, 0):5.1f}  {solo.get(s, 0):5.1f}  {ours.get(s, 0):5.1f}")
