"""F-23, third fix, option 1 (Abdullah, 2026-10-30: "GO with option 1"): take the turn's push out of the start gravity.

Our own motion takes gravity from the accelerometer as if standing still. Here, after its first refresh that is taken
(the speed is then known), gravity is set again from the readings so far: gravity = turn rate x speed - what the
accelerometer felt, which holds for a vehicle moving steadily in its own frame. Its uncertainty goes back to the
start value, and the floor and ceiling are searched again with the new up. With the seeded follower and following
again (refollow.py). Changes nothing in src/.
Run in the container: SEEDED_LEVELS=0 PYTHONPATH=~/src:. python3 start_in_motion.py <end s>
"""

import sys
from collections import Counter

import numpy as np

import motion_gate.point_test as point_test
import own_motion_pairs
from motion_gate.camera_motion import GRAVITY_SIGMA_START_M_S2, STARTUP_S
from ours.layers import Layers
from ours.own_motion import OwnMotion
from refollow import ROUNDS, refollowed_point_motions


class StartInMotion(OwnMotion):
    def __init__(self, rows, rig, start_ns):
        super().__init__(rows, rig, start_ns)
        self.rig = rig
        self.start_s = self.state_s
        self.gravity_set_again = False

    def after_test(self, motions, first, second):
        super().after_test(motions, first, second)
        if self.refreshed and not self.gravity_set_again:
            self.set_gravity_again()

    def set_gravity_again(self):
        _, gyro, accel = self.rows.readings(max(self.start_s, self.state_s - STARTUP_S), self.state_s)
        speed = self.speed_and_gravity[:3]
        before = self.speed_and_gravity[3:].copy()
        self.speed_and_gravity[3:] = np.cross(gyro.mean(axis=0) - self.gyro_bias, speed) - accel.mean(axis=0)
        self.state_covariance[3:, :] = 0.0
        self.state_covariance[:, 3:] = 0.0
        self.state_covariance[3:, 3:] = GRAVITY_SIGMA_START_M_S2**2 * np.eye(3)
        self.layers = Layers(self.rig)
        self.gravity_set_again = True
        print(
            f"gravity set again at {self.state_s - self.start_s:.2f} s from {len(accel)} readings: "
            f"{np.round(before, 2)} -> {np.round(self.speed_and_gravity[3:], 2)} m/s2, size "
            f"{np.linalg.norm(self.speed_and_gravity[3:]):.2f}; speed {np.linalg.norm(speed):.2f} m/s"
        )


def main():
    point_test.point_motions = refollowed_point_motions
    own_motion_pairs.OwnMotion = StartInMotion
    end_s = sys.argv[1]
    sys.argv = ["own_motion_pairs.py", end_s, "start_in_motion_own"]
    own_motion_pairs.main()
    print(f"rounds per pair: {sorted(Counter(ROUNDS).items())}")


if __name__ == "__main__":
    main()
