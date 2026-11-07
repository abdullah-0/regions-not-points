# Scratch script, not part of the repo. Runs inside the uav container, fed on stdin.
# Real pictures for the page on step A: parking lot mid judged twice at a few moments, once with the true camera
# motion and once with the motion our method measures itself (IMU plus refreshes from the stereo points, F4-T2-S4).
# The own motion is driven picture pair by picture pair from the start of the flight, as in point_test_score.py.
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import ImuMotion, TrueMotion, imu_rows, is_calm, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import GATE_CONFIDENCE, point_motions, tested_pairs
from motion_gate.stereo import LEFT_CAMERA, stereo_rig
from recording import NANOSECONDS_PER_SECOND

OUT = "/tmp/own_motion/frames"
MOMENTS_S = [8.0, 43.0, 48.0, 50.0, 55.0]
W, H, S = 752, 480, 2
STILL, MOVING, DARK, WHITE = (194, 224, 47), (113, 61, 255), (0, 0, 0), (255, 255, 255)

os.makedirs(OUT, exist_ok=True)
case = selected_cases(CASES, ["viode_parking_lot_mid"])[0]
recording = case.recording
rig = stereo_rig(case.settings_file)
detector = corner_detector(case.settings_file)
truth = TrueMotion(true_path(recording), rig.camera_in_body)
labels = moving_labels(recording)
stamps = [stamp for stamp in recording.image_timestamps_ns() if truth.covers(stamp)]
own = ImuMotion(imu_rows(recording), rig.camera_in_body, stamps[0])
stamps = [stamp for stamp in stamps if own.covers(stamp)]


def seconds(stamp_ns):
    return (stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND


def circle(img, point, radius, colour, thickness):
    x, y = point
    cv2.circle(img, (int(round(x * 16)), int(round(y * 16))), int(round(radius * 16)), colour, thickness, cv2.LINE_AA, 4)


def judged(picture, motions, car):
    img = cv2.resize(picture, (W * S, H * S), interpolation=cv2.INTER_CUBIC)
    contours, _ = cv2.findContours(cv2.resize(car.astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, DARK, 2 * S + 2, cv2.LINE_AA)
    cv2.drawContours(img, contours, -1, WHITE, 2 * S, cv2.LINE_AA)
    calls = motions.flagged(GATE_CONFIDENCE)
    tested = motions.tested
    for chosen, colour in ((tested & ~calls, STILL), (calls, MOVING)):
        for p in motions.second_px[chosen] * S:
            circle(img, p, 2.4 * S + 1.2, DARK, -1)
            circle(img, p, 2.4 * S, colour, -1)
    return img


def counts(motions, car):
    calls, tested = motions.flagged(GATE_CONFIDENCE), motions.tested
    columns, rows = np.rint(motions.second_px).astype(int).T
    on_car = car[rows, columns]
    return {
        "car_tested": int((tested & on_car).sum()),
        "car_called_moving": int((calls & on_car).sum()),
        "still_tested": int((tested & ~on_car).sum()),
        "still_called_moving": int((calls & ~on_car).sum()),
    }


def motion_error(own_pair, true_pair):
    shift_cm = float(np.linalg.norm(own_pair.first_to_second[:3, 3] - true_pair[:3, 3]) * 100)
    relative = own_pair.first_to_second[:3, :3] @ true_pair[:3, :3].T
    turn_deg = float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
    return shift_cm, turn_deg


targets = sorted(MOMENTS_S)
report, refreshed_log = [], []
for first, second, pair, motions in tested_pairs(rig, detector, own, recording, stamps):
    t = seconds(second.stamp_ns)
    refreshed_log.append((round(t, 2), bool(own.refreshed), bool(is_calm(motions))))
    if not targets or t + 1e-6 < targets[0]:
        continue
    at = targets.pop(0)
    true_pair = truth.first_to_second(first.stamp_ns, second.stamp_ns)
    with_truth = point_motions(rig, detector, truth.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
    picture = rig.straightened(cv2.imread(str(recording.image_file(LEFT_CAMERA, second.stamp_ns))), LEFT_CAMERA)
    car = labels.mask(LEFT_CAMERA, second.stamp_ns)
    tag = f"t{at:05.1f}".replace(".", "_")
    cv2.imwrite(f"{OUT}/{tag}_true.jpg", judged(picture, with_truth, car), [cv2.IMWRITE_JPEG_QUALITY, 84])
    cv2.imwrite(f"{OUT}/{tag}_own.jpg", judged(picture, motions, car), [cv2.IMWRITE_JPEG_QUALITY, 84])
    shift_cm, turn_deg = motion_error(pair, true_pair)
    recent = [r for r in refreshed_log if r[0] > t - 2.0]
    report.append({
        "at_s": at,
        "time_s": round(t, 2),
        "car_share_pct": round(float(car.mean() * 100), 1),
        "own_shift_error_cm": round(shift_cm, 2),
        "own_turn_error_deg": round(turn_deg, 3),
        "true_shift_cm": round(float(np.linalg.norm(true_pair[:3, 3]) * 100), 2),
        "refreshes_last_2s": sum(r[1] for r in recent),
        "calm_pairs_last_2s": sum(r[2] for r in recent),
        "pairs_last_2s": len(recent),
        "with_true_motion": counts(with_truth, car),
        "with_own_motion": counts(motions, car),
    })
    print(json.dumps(report[-1]), flush=True)
    if not targets:
        break

with open(f"{OUT}/data.json", "w") as f:
    json.dump(report, f, indent=1)
