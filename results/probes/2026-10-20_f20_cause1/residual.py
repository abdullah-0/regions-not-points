"""F-20 cause 1 probe: at chosen times, where the 5-picture motion puts far corners against where they were followed.

If far corners with good depth are all off by the same pixels in the same direction, the turn given to the test is
off, not the depth. Done with our own motion and with the true motion, clamped pixels as no depth (v2).
Run in the container: PYTHONPATH=~/src:. python3 residual.py <recording> <seconds> [<seconds> ...]
"""

import sys

import numpy as np

from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.point_test import GATE_CONFIDENCE, point_motions
from motion_gate.stereo import stereo_rig, stereo_windows
from ours.own_motion import chained_own_motion
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND
from variants import clamp_as_no_depth

FAR_M = 2.0
NEAR_S = 0.03


def turn_degrees(first_to_second):
    cosine = (np.trace(first_to_second[:3, :3]) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def report(label, rig, window, pair):
    far = window.tested & (window.first_position_m[:, 2] > FAR_M)
    moved = window.first_position_m[far] @ pair.first_to_second[:3, :3].T + pair.first_to_second[:3, 3]
    predicted_px = np.column_stack([
        rig.focal_x_px * moved[:, 0] / moved[:, 2] + rig.centre_x_px,
        rig.focal_y_px * moved[:, 1] / moved[:, 2] + rig.centre_y_px,
    ])
    off_px = window.second_px[far] - predicted_px
    flagged = window.flagged(GATE_CONFIDENCE)[far]
    median = np.median(off_px, axis=0)
    spread = np.median(np.linalg.norm(off_px - median, axis=1))
    turn_sigma = np.degrees(np.sqrt(np.trace(pair.turn_covariance)))
    print(f"  {label:<11} turn {turn_degrees(pair.first_to_second):5.2f} deg (sigma {turn_sigma:.2f}), "
          f"far corners {int(far.sum())}, called moving {int(flagged.sum())}, "
          f"off by median ({median[0]:+.1f}, {median[1]:+.1f}) px, spread around it {spread:.1f} px")


def main():
    name, times_s = sys.argv[1], [float(value) for value in sys.argv[2:]]
    (case,) = selected_cases(CASES, [name])
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(case.recording), rig.camera_in_body)
    imu = imu_rows(case.recording)
    stamps = case.recording.image_timestamps_ns()
    covers = lambda stamp_ns: truth.covers(stamp_ns) and imu.covers(stamp_ns)

    motion = None
    for frames in stereo_windows(rig, case.recording, stamps, WINDOW_PICTURES, covers):
        if motion is None:
            motion = chained_own_motion(imu, rig, detector, frames)
        first, second = frames[-2], frames[-1]
        pair = point_motions(rig, detector, motion.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
        motion.after_test(pair, first, second)
        time_s = (second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND
        if not any(abs(time_s - wanted) < NEAR_S for wanted in times_s):
            if time_s > max(times_s):
                break
            continue
        no_clamp = [clamp_as_no_depth(frame) for frame in frames]
        print(f"{time_s:.2f} s, corners beyond {FAR_M:g} m:")
        for label, source in (("own motion", motion), ("true motion", truth)):
            report(label, rig, window_motions(rig, detector, source, no_clamp), source.pair_motion(frames[0].stamp_ns, second.stamp_ns))


if __name__ == "__main__":
    main()
