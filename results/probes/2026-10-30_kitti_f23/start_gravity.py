"""F-23: does the gravity our own motion takes at the start hold the sideways push of the curve the car is on?

Prints the gravity taken from the first second of accelerometer readings, the turn rate, the true speed, and their
product (the sideways acceleration on a curve). Changes nothing in src/.
Run in the container: PYTHONPATH=~/src:. python3 start_gravity.py
"""

import numpy as np

from motion_gate.camera_motion import STARTUP_S, imu_rows, true_path
from own_motion_pairs import RECORDING
from recording import NANOSECONDS_PER_SECOND

imu = imu_rows(RECORDING)
path = true_path(RECORDING)
stamps = [stamp for stamp in RECORDING.image_timestamps_ns() if path.covers(stamp) and imu.covers(stamp)]
start_s = imu.seconds_since_start(stamps[0])
_, gyro, accel = imu.readings(start_s, start_s + STARTUP_S)
estimate = -accel.mean(axis=0)
turn_rate = np.linalg.norm(gyro.mean(axis=0))
moved_m = np.linalg.norm(path.body_pose(stamps[10])[:3, 3] - path.body_pose(stamps[0])[:3, 3])
speed = moved_m / ((stamps[10] - stamps[0]) / NANOSECONDS_PER_SECOND)
print(f"gravity taken at the start: {np.round(estimate, 2)} m/s2, size {np.linalg.norm(estimate):.2f} (true 9.81)")
print(
    f"turn rate over the first second {np.degrees(turn_rate):.1f} deg/s, speed {speed:.2f} m/s, sideways push "
    f"{speed * turn_rate:.2f} m/s2, so the up it takes leans by about {np.degrees(np.arctan2(speed * turn_rate, 9.81)):.1f} deg"
)
