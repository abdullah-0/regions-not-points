from dataclasses import dataclass

import numpy as np
from evo.core import metrics, sync
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface

from recording import NANOSECONDS_PER_SECOND

MIN_TRACKED_FRACTION = 0.9
MAX_TIMESTAMP_GAP_S = 0.01
KITTI_STRETCHES_M = (100, 200, 300, 400, 500, 600, 700, 800)
KITTI_FRAMES_BETWEEN_STARTS = 10


@dataclass(frozen=True)
class Score:
    tracked_fraction: float
    ate_rmse_m: float | None

    @property
    def lost(self):
        return self.tracked_fraction < MIN_TRACKED_FRACTION


NO_TRAJECTORY = Score(tracked_fraction=0.0, ate_rmse_m=None)


@dataclass(frozen=True)
class Drift:
    translation_percent: float
    rotation_deg_per_100m: float


def _read_orb_slam3_trajectory(trajectory_file):
    rows = np.loadtxt(trajectory_file, ndmin=2)
    return PoseTrajectory3D(
        positions_xyz=rows[:, 1:4],
        orientations_quat_wxyz=np.roll(rows[:, 4:8], 1, axis=1),
        timestamps=rows[:, 0] / NANOSECONDS_PER_SECOND,
    )


def _absolute_trajectory_error_m(estimate, ground_truth):
    matched_truth, matched_estimate = sync.associate_trajectories(
        ground_truth, estimate, max_diff=MAX_TIMESTAMP_GAP_S
    )
    matched_estimate.align(matched_truth, correct_scale=False)
    error = metrics.APE(metrics.PoseRelation.translation_part)
    error.process_data((matched_truth, matched_estimate))
    return float(error.get_statistic(metrics.StatisticsType.rmse))


def score_run(slam_run, recording, camera_in_body=None):
    if not slam_run.wrote_trajectory:
        return NO_TRAJECTORY
    estimate = _read_orb_slam3_trajectory(slam_run.trajectory_file)
    ground_truth = file_interface.read_euroc_csv_trajectory(str(recording.ground_truth_file))
    if camera_in_body is not None:
        # On two cameras ORB-SLAM3 writes the left camera's path; the true path is the IMU's.
        ground_truth.transform(camera_in_body, right_mul=True)
    return Score(
        tracked_fraction=estimate.num_poses / recording.frame_count,
        ate_rmse_m=_absolute_trajectory_error_m(estimate, ground_truth),
    )


def read_kitti_poses(poses_file):
    rows = np.loadtxt(poses_file).reshape(-1, 3, 4)
    return np.concatenate([rows, np.tile([[[0.0, 0.0, 0.0, 1.0]]], (len(rows), 1, 1))], axis=1)


def _distance_travelled_m(poses):
    steps_m = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps_m)])


def kitti_drift(estimated_poses, true_poses):
    # KITTI's own measure, as in its devkit's evaluate_odometry.cpp: each stretch's error over its length, averaged.
    travelled_m = _distance_travelled_m(true_poses)
    translation_errors, rotation_errors = [], []
    for first in range(0, len(true_poses), KITTI_FRAMES_BETWEEN_STARTS):
        for stretch_m in KITTI_STRETCHES_M:
            beyond = np.flatnonzero(travelled_m > travelled_m[first] + stretch_m)
            if not beyond.size:
                continue
            last = beyond[0]
            true_motion = np.linalg.inv(true_poses[first]) @ true_poses[last]
            estimated_motion = np.linalg.inv(estimated_poses[first]) @ estimated_poses[last]
            error = np.linalg.inv(estimated_motion) @ true_motion
            cosine = np.clip(0.5 * (np.trace(error[:3, :3]) - 1.0), -1.0, 1.0)
            translation_errors.append(np.linalg.norm(error[:3, 3]) / stretch_m)
            rotation_errors.append(np.arccos(cosine) / stretch_m)
    return Drift(
        translation_percent=100 * float(np.mean(translation_errors)),
        rotation_deg_per_100m=100 * float(np.degrees(np.mean(rotation_errors))),
    )


def drift_run(slam_run, recording, true_poses):
    if not slam_run.wrote_trajectory:
        return None
    estimate = _read_orb_slam3_trajectory(slam_run.trajectory_file)
    if estimate.num_poses != len(true_poses):
        return None
    frame_stamps_s = np.array(recording.image_timestamps_ns()) / NANOSECONDS_PER_SECOND
    if np.max(np.abs(estimate.timestamps - frame_stamps_s)) > MAX_TIMESTAMP_GAP_S:
        raise SystemExit(f"{slam_run.trajectory_file}: its poses do not line up with the pictures one to one")
    return kitti_drift(np.array(estimate.poses_se3), true_poses)
