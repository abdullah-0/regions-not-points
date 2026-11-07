"""The left-right row gap measured by left_right.py beside the GPS/IMU unit's pitch rate (wl) and turn rate (wu).
If the two pictures were taken a few ms apart, the row gap would follow the pitch rate. Run with the bench image:
python3 row_gap_pitch.py <oxts data folder> <cam0 data.csv>
"""

import sys
from pathlib import Path

import numpy as np

oxts = np.array([np.loadtxt(f) for f in sorted(Path(sys.argv[1]).glob("*.txt"))])[:1101]
stamps = np.loadtxt(sys.argv[2], delimiter=",", comments="#", usecols=0)
t = (stamps - stamps[0]) / 1e9
# From left_right.log.
gaps = {1: 0.101, 3: 0.049, 4: 0.066, 5: -0.005, 8: -0.253, 12: -0.178, 20: -0.286, 24: 0.031, 50: -0.621}
print("second  vertical gap px  pitch rate deg/s (wl)  turn rate deg/s (wu)  pitch deg  speed m/s  timing gap it implies ms")
for s, gap in gaps.items():
    i = int(np.argmin(abs(t - s)))
    pitch_rate = oxts[i, 21]
    implied = gap / (718.856 * pitch_rate) * 1000
    print(f"{s:6d}  {gap:+15.3f}  {np.degrees(pitch_rate):+21.2f}  {np.degrees(oxts[i, 22]):+20.2f}  {np.degrees(oxts[i, 4]):+9.2f}  {oxts[i, 8]:9.1f}  {implied:+10.0f}")
