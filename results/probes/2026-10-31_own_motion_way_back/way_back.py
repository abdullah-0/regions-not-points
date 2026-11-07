"""A second way back for our own motion (F-25): calm around its own fit, after a run with no correction. Probe only.

src's own motion corrects itself only from the floor or ceiling, or from a calm picture: at most 10 percent of the
corners disagree with its own guess. Once the guess is off by enough, no picture is calm and nothing brings it back.
Here, after LOCK_OUT_PAIRS pairs in a row without a correction:
  - if no fit is offered, fit the pair with a wide prior (nothing flagged by the guess, only the fit's own pruning) and
    take it if the picture is calm around that fit (at most 10 percent of corners disagree with it);
  - whether that fit or an offered one, widen the speed uncertainty first (as fix B does, there only with a trusted
    floor), so the correction gets through.
patch() puts this class where ours.own_motion.chained_own_motion builds its motion. Changes nothing in src/.
"""

import numpy as np

import ours.own_motion as own_motion
from motion_gate.camera_motion import (
    CALM_FLAGGED_SHARE,
    FIT_CONFIDENCE,
    MIN_FIT_POINTS,
    SPEED_SIGMA_START_M_S,
    PairMotion,
    fitted_motion,
    is_calm,
)
from motion_gate.point_test import tested_motions
from ours.own_motion import LOCK_OUT_PAIRS, OwnMotion, chosen_motions

WIDE_SHIFT_M = 1.0
WIDE_TURN_RAD = 0.05
# Which branches of the way back are on; patch() sets it.
WAYS = {"own fit", "offered fit"}
# The guard: a way back that would change the speed by more than this is undone and counted as refused.
GUARD = {"max_jump_m_s": float("inf"), "depth_spread": None}


class WayBackMotion(OwnMotion):
    def __init__(self, rows, rig, start_ns):
        super().__init__(rows, rig, start_ns)
        self.without_correction = 0
        self.way_back = ""
        self.way_backs = 0

    # src's OwnMotion.after_test line for line, with the way back put in just before the correction is taken.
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
        fit = self.way_back_fit(fit, motions, first, second, guess)
        self.take(fit)
        if not self.refreshed:
            self.way_back = ""
        self.way_backs += bool(self.way_back)
        self.without_correction = 0 if self.refreshed else self.without_correction + 1
        if self.layers.found:
            carried_by = guess.copy()
            if self.refreshed:
                carried_by[:3, 3] = fit[0][:3, 3]
            self.layers.carry(carried_by)
            self.layers.correct(second.disparity_px)
        if self.refreshed and not self.gravity_set_again:
            self.set_gravity_again()

    def way_back_fit(self, fit, motions, first, second, guess):
        self.way_back = ""
        if self.without_correction < LOCK_OUT_PAIRS:
            return fit
        if fit is None:
            fit = self.calm_around_own_fit(motions, first, second, guess) if "own fit" in WAYS else None
            self.way_back = "own fit" if fit is not None else ""
        else:
            self.way_back = "offered fit"
        if fit is not None and GUARD["depth_spread"] and not self.spread_in_depth(fit, motions, first, second):
            self.depth_guarded = getattr(self, "depth_guarded", 0) + 1
            fit = None if self.way_back == "own fit" else fit
            self.way_back = ""
            return fit
        if fit is not None:
            self.before_widening = (self.state_covariance.copy(), self.refused_in_row)
            self.state_covariance[:3, :] = 0.0
            self.state_covariance[:, :3] = 0.0
            self.state_covariance[:3, :3] = SPEED_SIGMA_START_M_S**2 * np.eye(3)
        return fit

    # The speed change a correction makes, for the guard's measurement.
    def refresh_speed(self, moved, fused, fused_covariance):
        before = self.speed_and_gravity.copy()
        refreshed = super().refresh_speed(moved, fused, fused_covariance)
        self.jump_m_s = float(np.linalg.norm(self.speed_and_gravity[:3] - before[:3])) if refreshed else 0.0
        if refreshed and self.way_back and self.jump_m_s > GUARD["max_jump_m_s"]:
            covariance, refused_in_row = self.before_widening
            self.speed_and_gravity, self.state_covariance = before, covariance
            self.refused_in_row = refused_in_row + 1
            self.guarded = getattr(self, "guarded", 0) + 1
            self.jump_m_s = 0.0
            return False
        return refreshed

    # The corners that agree with the fit: their 80th percentile depth at least DEPTH_SPREAD times their 20th.
    def spread_in_depth(self, fit, motions, first, second):
        exact = PairMotion(fit[0], np.zeros((3, 3)), np.zeros((3, 3)))
        around = tested_motions(self.layers.rig, exact, first, second, motions.first_px, motions.second_px)
        depth = around.first_position_m[around.tested & ~around.flagged(FIT_CONFIDENCE), 2]
        if len(depth) < MIN_FIT_POINTS:
            return False
        near, far = np.percentile(depth, [20, 80])
        return far >= GUARD["depth_spread"] * near

    def calm_around_own_fit(self, motions, first, second, guess):
        rig = self.layers.rig
        wide = PairMotion(guess, WIDE_SHIFT_M**2 * np.eye(3), WIDE_TURN_RAD**2 * np.eye(3))
        fit = fitted_motion(tested_motions(rig, wide, first, second, motions.first_px, motions.second_px), guess)
        if fit is None:
            return None
        exact = PairMotion(fit[0], np.zeros((3, 3)), np.zeros((3, 3)))
        around = tested_motions(rig, exact, first, second, motions.first_px, motions.second_px)
        tested = around.tested.sum()
        calm = tested >= MIN_FIT_POINTS and around.flagged(FIT_CONFIDENCE).sum() <= CALM_FLAGGED_SHARE * tested
        return fit if calm else None


def patch(ways=("own fit", "offered fit"), max_jump_m_s=float("inf"), depth_spread=None):
    WAYS.clear()
    WAYS.update(ways)
    GUARD["max_jump_m_s"] = max_jump_m_s
    GUARD["depth_spread"] = depth_spread
    own_motion.OwnMotion = WayBackMotion
