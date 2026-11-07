from dataclasses import fields

import numpy as np

from motion_gate.camera_motion import (
    FIT_CONFIDENCE,
    GRAVITY_SIGMA_START_M_S2,
    SPEED_SIGMA_START_M_S,
    STARTUP_S,
    ImuMotion,
    PairMotion,
    fitted_motion,
    is_calm,
    shift_jacobian,
)
from motion_gate.point_test import CUT_OFFS, PointMotions, point_motions
from ours.layers import Layers
from ours.window_test import WINDOW_PICTURES

# Fix B widens only after this many refused fits in a row: a lock-out (F-13), not one rough layer fit after good ones (F-15).
LOCK_OUT_PAIRS = 10


def chosen_motions(motions, chosen):
    return PointMotions(*(getattr(motions, field.name)[chosen] for field in fields(PointMotions)))


class OwnMotion(ImuMotion):
    refit = staticmethod(fitted_motion)

    def __init__(self, rows, rig, start_ns):
        super().__init__(rows, rig.camera_in_body, start_ns)
        self.layers = Layers(rig)
        self.trusting_layers = False
        self.widened = False
        self.refused_in_row = 0
        self.start_s = self.state_s
        self.gravity_set_again = False

    def up_in_camera(self):
        gravity = self.speed_and_gravity[3:]
        return self.body_in_camera[:3, :3] @ (-gravity / np.linalg.norm(gravity))

    def after_test(self, motions, first, second):
        if not self.layers.found:
            self.layers.search(first.disparity_px, self.up_in_camera())
        _, _, guess = self.pending
        trusted = self.layers.trusted_corners(motions, second.disparity_px, guess)
        fit = fitted_motion(chosen_motions(motions, trusted), guess) if trusted.any() else None
        self.trusting_layers = fit is not None
        if fit is None and is_calm(motions):
            fit = fitted_motion(motions, guess)
        self.widened = False
        self.take(fit)
        if self.layers.found:
            carried_by = guess.copy()
            if self.refreshed:
                carried_by[:3, 3] = fit[0][:3, 3]
            self.layers.carry(carried_by)
            self.layers.correct(second.disparity_px)
        if self.refreshed and not self.gravity_set_again:
            self.set_gravity_again()

    # The first gravity is taken as if standing still. Once a refresh gives the speed, a vehicle moving steadily in its
    # own frame feels the turn's push as well: gravity = turn rate x speed - what the accelerometer felt (D-44).
    def set_gravity_again(self):
        _, gyro, accel = self.rows.readings(max(self.start_s, self.state_s - STARTUP_S), self.state_s)
        turn_rate = gyro.mean(axis=0) - self.gyro_bias
        self.speed_and_gravity[3:] = np.cross(turn_rate, self.speed_and_gravity[:3]) - accel.mean(axis=0)
        self.state_covariance[3:, :] = 0.0
        self.state_covariance[:, 3:] = 0.0
        self.state_covariance[3:, 3:] = GRAVITY_SIGMA_START_M_S2**2 * np.eye(3)
        self.layers = Layers(self.layers.rig)
        self.gravity_set_again = True

    def innovation_score(self, moved, fused, fused_covariance):
        second_in_first = self.second_in_first_body(fused)
        to_first_body = second_in_first[:3, :3] @ self.camera_in_body[:3, :3]
        measured_shift_covariance = to_first_body @ fused_covariance[3:, 3:] @ to_first_body.T
        jacobian = shift_jacobian(moved.duration_s)
        innovation = second_in_first[:3, 3] - (jacobian @ self.speed_and_gravity + moved.shift_m)
        innovation_covariance = jacobian @ self.state_covariance @ jacobian.T + measured_shift_covariance
        return innovation @ np.linalg.solve(innovation_covariance, innovation)

    def refresh_speed(self, moved, fused, fused_covariance):
        locked_out = self.refused_in_row >= LOCK_OUT_PAIRS
        if locked_out and self.trusting_layers and self.innovation_score(moved, fused, fused_covariance) > CUT_OFFS[FIT_CONFIDENCE]:
            self.state_covariance[:3, :] = 0.0
            self.state_covariance[:, :3] = 0.0
            self.state_covariance[:3, :3] = SPEED_SIGMA_START_M_S**2 * np.eye(3)
            self.widened = True
        refreshed = super().refresh_speed(moved, fused, fused_covariance)
        self.refused_in_row = 0 if refreshed else self.refused_in_row + 1
        return refreshed


# Our own motion between pictures up to WINDOW_PICTURES apart: its steps between neighbouring pictures, multiplied.
class ChainedMotion:
    def __init__(self, motion):
        self.motion = motion
        self.steps = {}

    @property
    def refit(self):
        return self.motion.refit

    def covers(self, stamp_ns):
        return self.motion.covers(stamp_ns)

    def after_test(self, motions, first, second):
        self.motion.after_test(motions, first, second)

    def pair_motion(self, first_ns, second_ns):
        if first_ns not in self.steps:
            self.steps[first_ns] = (second_ns, self.motion.pair_motion(first_ns, second_ns))
            if len(self.steps) > WINDOW_PICTURES:
                del self.steps[min(self.steps)]
        first_to_second, shift_covariance, turn_covariance = np.eye(4), np.zeros((3, 3)), np.zeros((3, 3))
        at_ns = first_ns
        while at_ns != second_ns:
            at_ns, step = self.steps[at_ns]
            turn = step.first_to_second[:3, :3]
            first_to_second = step.first_to_second @ first_to_second
            shift_covariance = turn @ shift_covariance @ turn.T + step.shift_covariance
            turn_covariance = turn @ turn_covariance @ turn.T + step.turn_covariance
        return PairMotion(first_to_second, shift_covariance, turn_covariance)


def chained_own_motion(rows, rig, detector, frames):
    chain = ChainedMotion(OwnMotion(rows, rig, frames[0].stamp_ns))
    for first, second in zip(frames[:-2], frames[1:-1]):
        pair = chain.pair_motion(first.stamp_ns, second.stamp_ns)
        motions = point_motions(rig, detector, pair, first, second, chain.refit)
        chain.after_test(motions, first, second)
    return chain
