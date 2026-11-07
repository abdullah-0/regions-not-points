from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from motion_gate.point_test import CUT_OFFS, cross_matrices
from recording import NANOSECONDS_PER_SECOND

POSITION_COLUMNS = [1, 2, 3]
ORIENTATION_COLUMNS_XYZW = [5, 6, 7, 4]
POSE_COLUMNS = range(8)
GYRO_COLUMNS = [1, 2, 3]
ACCEL_COLUMNS = [4, 5, 6]

STARTUP_S = 1.0
SPEED_SIGMA_START_M_S = 5.0
GRAVITY_SIGMA_START_M_S2 = 0.5
GYRO_BIAS_SIGMA_START_RAD_S = 0.1
SPEED_WALK_M_S = 0.1
GRAVITY_WALK_M_S2 = 0.01
GYRO_BIAS_WALK_RAD_S = 0.0001
GYRO_TURN_SIGMA_RAD = 0.0001
CALM_FLAGGED_SHARE = 0.1
FIT_CONFIDENCE = 99
MIN_FIT_POINTS = 20
FIT_STEPS = 4
FIT_STEPS_BEFORE_PRUNING = 2
FIT_SHIFT_FLOOR_M = 0.005
FIT_TURN_FLOOR_RAD = 0.002


@dataclass(frozen=True)
class PairMotion:
    first_to_second: np.ndarray
    shift_covariance: np.ndarray
    turn_covariance: np.ndarray


class MotionSource:
    refreshed = False
    refit = None

    def after_test(self, motions, first, second):
        pass


@dataclass(frozen=True)
class TimeSeries:
    first_stamp_ns: int
    seconds: np.ndarray

    def seconds_since_start(self, stamp_ns):
        return (stamp_ns - self.first_stamp_ns) / NANOSECONDS_PER_SECOND

    def covers(self, stamp_ns):
        return self.seconds[0] <= self.seconds_since_start(stamp_ns) <= self.seconds[-1]


def stamps_and_rows(csv_file, columns):
    stamps_ns = np.loadtxt(csv_file, delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
    rows = np.loadtxt(csv_file, delimiter=",", skiprows=1, usecols=columns, ndmin=2)
    return int(stamps_ns[0]), (stamps_ns - stamps_ns[0]) / NANOSECONDS_PER_SECOND, rows


@dataclass(frozen=True)
class TruePath(TimeSeries):
    positions_m: np.ndarray
    orientations: Slerp

    def body_pose(self, stamp_ns):
        time_s = self.seconds_since_start(stamp_ns)
        pose = np.eye(4)
        pose[:3, :3] = self.orientations([time_s]).as_matrix()[0]
        pose[:3, 3] = [np.interp(time_s, self.seconds, axis) for axis in self.positions_m.T]
        return pose


def true_path(recording):
    first_stamp_ns, seconds, rows = stamps_and_rows(recording.ground_truth_file, POSE_COLUMNS)
    return TruePath(
        first_stamp_ns=first_stamp_ns,
        seconds=seconds,
        positions_m=rows[:, POSITION_COLUMNS],
        orientations=Slerp(seconds, Rotation.from_quat(rows[:, ORIENTATION_COLUMNS_XYZW])),
    )


@dataclass(frozen=True)
class TrueMotion(MotionSource):
    path: TruePath
    camera_in_body: np.ndarray

    def covers(self, stamp_ns):
        return self.path.covers(stamp_ns)

    def camera_pose(self, stamp_ns):
        return self.path.body_pose(stamp_ns) @ self.camera_in_body

    def first_to_second(self, first_ns, second_ns):
        return np.linalg.inv(self.camera_pose(second_ns)) @ self.camera_pose(first_ns)

    def pair_motion(self, first_ns, second_ns):
        return PairMotion(self.first_to_second(first_ns, second_ns), np.zeros((3, 3)), np.zeros((3, 3)))


@dataclass(frozen=True)
class ImuRows(TimeSeries):
    gyro_rad_s: np.ndarray
    accel_m_s2: np.ndarray

    def readings(self, start_s, end_s):
        inner = (self.seconds > start_s) & (self.seconds < end_s)
        times = np.concatenate([[start_s], self.seconds[inner], [end_s]])
        gyro = np.column_stack([np.interp(times, self.seconds, axis) for axis in self.gyro_rad_s.T])
        accel = np.column_stack([np.interp(times, self.seconds, axis) for axis in self.accel_m_s2.T])
        return times, gyro, accel


def imu_rows(recording):
    first_stamp_ns, seconds, rows = stamps_and_rows(recording.imu_file, range(7))
    return ImuRows(first_stamp_ns, seconds, rows[:, GYRO_COLUMNS], rows[:, ACCEL_COLUMNS])


@dataclass(frozen=True)
class Preintegrated:
    duration_s: float
    turn: np.ndarray
    shift_m: np.ndarray
    speed_change_m_s: np.ndarray


def preintegrated(rows, start_s, end_s, gyro_bias):
    times, gyro, accel = rows.readings(start_s, end_s)
    turn, shift, speed_change = np.eye(3), np.zeros(3), np.zeros(3)
    for k in range(len(times) - 1):
        step_s = times[k + 1] - times[k]
        next_turn = turn @ Rotation.from_rotvec(((gyro[k] + gyro[k + 1]) / 2 - gyro_bias) * step_s).as_matrix()
        acceleration = (turn @ accel[k] + next_turn @ accel[k + 1]) / 2
        shift = shift + speed_change * step_s + acceleration * step_s**2 / 2
        speed_change = speed_change + acceleration * step_s
        turn = next_turn
    return Preintegrated(end_s - start_s, turn, shift, speed_change)


def shift_jacobian(duration_s):
    return np.hstack([duration_s * np.eye(3), duration_s**2 / 2 * np.eye(3)])


def is_calm(motions):
    tested = motions.tested.sum()
    return tested >= MIN_FIT_POINTS and motions.flagged(FIT_CONFIDENCE).sum() <= CALM_FLAGGED_SHARE * tested


def fitted_motion(motions, guess):
    kept = motions.tested & ~motions.flagged(FIT_CONFIDENCE)
    first, second = motions.first_position_m[kept], motions.second_position_m[kept]
    first_covariance, second_covariance = motions.first_covariance[kept], motions.second_covariance[kept]
    fitted = guess.copy()
    for step in range(FIT_STEPS):
        if len(first) < MIN_FIT_POINTS:
            return None
        turn, shift = fitted[:3, :3], fitted[:3, 3]
        gap = second - (first @ turn.T + shift)
        weight = np.linalg.inv(second_covariance + turn @ first_covariance @ turn.T)
        if step == FIT_STEPS_BEFORE_PRUNING:
            agrees = np.einsum("ni,nij,nj->n", gap, weight, gap) <= CUT_OFFS[FIT_CONFIDENCE]
            first, second, gap, weight = first[agrees], second[agrees], gap[agrees], weight[agrees]
            first_covariance, second_covariance = first_covariance[agrees], second_covariance[agrees]
            if len(first) < MIN_FIT_POINTS:
                return None
        jacobian = np.zeros((len(first), 3, 6))
        jacobian[:, :, :3] = turn @ cross_matrices(first)
        jacobian[:, :, 3:] = -np.eye(3)
        normal = np.einsum("nki,nkl,nlj->ij", jacobian, weight, jacobian)
        correction = -np.linalg.solve(normal, np.einsum("nki,nkl,nl->i", jacobian, weight, gap))
        fitted[:3, :3] = turn @ Rotation.from_rotvec(correction[:3]).as_matrix()
        fitted[:3, 3] = shift + correction[3:]
    floor = np.diag([FIT_TURN_FLOOR_RAD**2] * 3 + [FIT_SHIFT_FLOOR_M**2] * 3)
    return fitted, np.linalg.inv(normal) + floor


def with_turn_prior(guess, fitted, fit_covariance, turn_prior_variance):
    deviation = np.concatenate(
        [Rotation.from_matrix(guess[:3, :3].T @ fitted[:3, :3]).as_rotvec(), fitted[:3, 3] - guess[:3, 3]]
    )
    fit_information = np.linalg.inv(fit_covariance)
    information = fit_information.copy()
    information[:3, :3] += np.eye(3) / turn_prior_variance
    fused_deviation = np.linalg.solve(information, fit_information @ deviation)
    fused = guess.copy()
    fused[:3, :3] = guess[:3, :3] @ Rotation.from_rotvec(fused_deviation[:3]).as_matrix()
    fused[:3, 3] = guess[:3, 3] + fused_deviation[3:]
    return fused, np.linalg.inv(information)


class ImuMotion(MotionSource):
    def __init__(self, rows, camera_in_body, start_ns):
        self.rows = rows
        self.camera_in_body = camera_in_body
        self.body_in_camera = np.linalg.inv(camera_in_body)
        self.state_s = rows.seconds_since_start(start_ns)
        _, _, startup_accel = rows.readings(self.state_s, self.state_s + STARTUP_S)
        self.speed_and_gravity = np.concatenate([np.zeros(3), -startup_accel.mean(axis=0)])
        self.state_covariance = np.diag([SPEED_SIGMA_START_M_S**2] * 3 + [GRAVITY_SIGMA_START_M_S2**2] * 3)
        self.gyro_bias = np.zeros(3)
        self.gyro_bias_variance = GYRO_BIAS_SIGMA_START_RAD_S**2
        self.pending = None
        self.refreshed = False

    def covers(self, stamp_ns):
        return self.rows.covers(stamp_ns)

    def pair_motion(self, first_ns, second_ns):
        start_s, end_s = self.rows.seconds_since_start(first_ns), self.rows.seconds_since_start(second_ns)
        if not np.isclose(start_s, self.state_s):
            raise SystemExit("The IMU motion must be asked for picture pairs in order")
        moved = preintegrated(self.rows, start_s, end_s, self.gyro_bias)
        jacobian = shift_jacobian(moved.duration_s)
        second_in_first = np.eye(4)
        second_in_first[:3, :3] = moved.turn
        second_in_first[:3, 3] = jacobian @ self.speed_and_gravity + moved.shift_m
        first_to_second = self.body_in_camera @ np.linalg.inv(second_in_first) @ self.camera_in_body
        to_second_camera = self.body_in_camera[:3, :3] @ moved.turn.T
        body_shift_covariance = jacobian @ self.state_covariance @ jacobian.T
        self.pending = (end_s, moved, first_to_second)
        return PairMotion(
            first_to_second,
            to_second_camera @ body_shift_covariance @ to_second_camera.T,
            self.gyro_bias_variance * moved.duration_s**2 * np.eye(3),
        )

    def after_test(self, motions, first, second):
        _, _, guess = self.pending
        self.take(fitted_motion(motions, guess) if is_calm(motions) else None)

    def take(self, fit):
        end_s, moved, guess = self.pending
        self.refreshed = fit is not None and self.refresh(moved, guess, *fit)
        if self.refreshed:
            moved = preintegrated(self.rows, self.state_s, end_s, self.gyro_bias)
        self.advance(moved)
        self.state_s = end_s

    def refresh(self, moved, guess, fitted, fit_covariance):
        turn_prior_variance = self.gyro_bias_variance * moved.duration_s**2 + GYRO_TURN_SIGMA_RAD**2
        fused, fused_covariance = with_turn_prior(guess, fitted, fit_covariance, turn_prior_variance)
        if not self.refresh_speed(moved, fused, fused_covariance):
            return False
        self.refresh_gyro_bias(moved, fitted, fit_covariance)
        return True

    def second_in_first_body(self, first_to_second):
        return np.linalg.inv(self.camera_in_body @ first_to_second @ self.body_in_camera)

    def refresh_speed(self, moved, fused, fused_covariance):
        second_in_first = self.second_in_first_body(fused)
        measured_turn, measured_shift = second_in_first[:3, :3], second_in_first[:3, 3]
        to_first_body = measured_turn @ self.camera_in_body[:3, :3]
        measured_shift_covariance = to_first_body @ fused_covariance[3:, 3:] @ to_first_body.T

        jacobian = shift_jacobian(moved.duration_s)
        innovation = measured_shift - (jacobian @ self.speed_and_gravity + moved.shift_m)
        innovation_covariance = jacobian @ self.state_covariance @ jacobian.T + measured_shift_covariance
        if innovation @ np.linalg.solve(innovation_covariance, innovation) > CUT_OFFS[FIT_CONFIDENCE]:
            return False
        gain = self.state_covariance @ jacobian.T @ np.linalg.inv(innovation_covariance)
        self.speed_and_gravity = self.speed_and_gravity + gain @ innovation
        self.state_covariance = (np.eye(6) - gain @ jacobian) @ self.state_covariance
        return True

    def refresh_gyro_bias(self, moved, fitted, fit_covariance):
        measured_turn = self.second_in_first_body(fitted)[:3, :3]
        bias_error = Rotation.from_matrix(measured_turn.T @ moved.turn).as_rotvec() / moved.duration_s
        bias_error_variance = np.trace(fit_covariance[:3, :3]) / 3 / moved.duration_s**2
        bias_gain = self.gyro_bias_variance / (self.gyro_bias_variance + bias_error_variance)
        self.gyro_bias = self.gyro_bias + bias_gain * bias_error
        self.gyro_bias_variance = (1 - bias_gain) * self.gyro_bias_variance

    def advance(self, moved):
        duration_s, turn_back = moved.duration_s, moved.turn.T
        speed, gravity = self.speed_and_gravity[:3], self.speed_and_gravity[3:]
        self.speed_and_gravity = np.concatenate(
            [turn_back @ (speed + gravity * duration_s + moved.speed_change_m_s), turn_back @ gravity]
        )
        transition = np.block([[turn_back, turn_back * duration_s], [np.zeros((3, 3)), turn_back]])
        walk = np.diag([SPEED_WALK_M_S**2 * duration_s] * 3 + [GRAVITY_WALK_M_S2**2 * duration_s] * 3)
        self.state_covariance = transition @ self.state_covariance @ transition.T + walk
        self.gyro_bias_variance = self.gyro_bias_variance + GYRO_BIAS_WALK_RAD_S**2 * duration_s
