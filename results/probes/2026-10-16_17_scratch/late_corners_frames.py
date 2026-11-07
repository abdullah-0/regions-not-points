# Scratch script, not part of the repo. Runs inside the uav container, fed on stdin.
# Real pictures for the page on F-09: our 5-picture gate before and after the fix, parking lot mid.
import importlib.util
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.labels import moving_labels
from motion_gate.stereo import LEFT_CAMERA, stereo_rig
from ours import window_test
from ours.regions import NO_PIECE, piece_at, region_decision
from region_score import car_mask, hidden_shares, window_frames

OUT = "/tmp/late_corners/frames"
W, H, S = 752, 480, 2
CAR, STILL, FLAG, FOUND, WHITE, DARK = (42, 138, 255), (194, 224, 47), (113, 61, 255), (63, 210, 255), (255, 255, 255), (0, 0, 0)
QUALITY = 84

spec = importlib.util.spec_from_file_location(
    "window_before", "/home/ubuntu/results/probes/2026-10-15_16/code_before_each_fix/window_test_before_F-09.py"
)
before = importlib.util.module_from_spec(spec)
spec.loader.exec_module(before)

os.makedirs(OUT, exist_ok=True)
case = selected_cases(CASES, ["viode_parking_lot_mid"])[0]
rec = case.recording
rig = stereo_rig(case.settings_file)
detector = corner_detector(case.settings_file)
motion = TrueMotion(true_path(rec), rig.camera_in_body)
labels = moving_labels(rec)
stamps = rec.image_timestamps_ns()
FULL = (0, 0, W, H)


def colour_picture(frame):
    return rig.straightened(cv2.imread(str(rec.image_file(LEFT_CAMERA, frame.stamp_ns))), LEFT_CAMERA)


def view(picture, box):
    x0, y0, bw, bh = box
    return cv2.resize(picture[y0:y0 + bh, x0:x0 + bw], (W * S, H * S), interpolation=cv2.INTER_CUBIC)


def to_view(points, box):
    x0, y0, bw, _ = box
    return (np.asarray(points, dtype=float).reshape(-1, 2) - [x0, y0]) * (W * S / bw)


def circle(img, point, radius, colour, thickness):
    x, y = point
    cv2.circle(img, (int(round(x * 16)), int(round(y * 16))), int(round(radius * 16)), colour, thickness, cv2.LINE_AA, 4)


def dots(img, points, box, colour, radius=2.4 * S):
    for p in to_view(points, box):
        circle(img, p, radius + 1.2, DARK, -1)
        circle(img, p, radius, colour, -1)


def rings(img, points, box, colour, radius=3.8 * S, width=int(1.6 * S)):
    for p in to_view(points, box):
        circle(img, p, radius + 1.0, DARK, width + 2)
        circle(img, p, radius, colour, width)


def mask_view(mask, box):
    x0, y0, bw, bh = box
    return cv2.resize(mask[y0:y0 + bh, x0:x0 + bw].astype(np.uint8), (W * S, H * S), interpolation=cv2.INTER_NEAREST).astype(bool)


def shade(img, mask, box, colour=CAR, strength=0.42):
    m = mask_view(mask, box)
    img[m] = ((1 - strength) * img[m] + strength * np.array(colour)).astype(np.uint8)


def outline(img, car, box):
    contours, _ = cv2.findContours(mask_view(car, box).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, DARK, 2 * S + 2, cv2.LINE_AA)
    cv2.drawContours(img, contours, -1, WHITE, 2 * S, cv2.LINE_AA)


def on_car(points, car):
    columns, rows = np.rint(np.asarray(points).reshape(-1, 2)).astype(int).T
    return car[rows, columns]


def save(name, img):
    cv2.imwrite(f"{OUT}/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])


def gate_state(motions, second, car, picture, late_from=None):
    decision = region_decision(second, motions)
    usable = motions.tested & (piece_at(decision.pieces, motions.second_px) != NO_PIECE)
    late = np.zeros(len(motions.second_px), dtype=bool)
    if late_from is not None:
        late[late_from:] = True
    hidden_picture = CHOSEN_HIDING.hide(picture, decision.area)
    again = cv2.KeyPoint_convert(detector.detect(cv2.cvtColor(hidden_picture, cv2.COLOR_BGR2GRAY))).reshape(-1, 2)
    car_pct, still_pct = hidden_shares(decision.area, car)
    return {
        "decision": decision,
        "late": late[usable],
        "hidden_picture": hidden_picture,
        "grown": CHOSEN_HIDING.hidden_area(decision.area),
        "again": again,
        "again_car": on_car(again, car),
        "car_pct": car_pct,
        "still_pct": still_pct,
    }


def calls_view(picture, state, car, box, voted=False):
    img = view(picture, box)
    d = state["decision"]
    calls = d.voted_calls if voted else d.test_calls
    if voted:
        shade(img, state["grown"], box)
        contours, _ = cv2.findContours(mask_view(state["grown"], box).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, contours, -1, CAR, 2 * S, cv2.LINE_AA)
    else:
        outline(img, car, box)
    early, late = ~state["late"], state["late"]
    for chosen, draw in ((early, dots), (late, rings)):
        draw(img, d.points_px[chosen & calls], box, FLAG)
        draw(img, d.points_px[chosen & ~calls], box, STILL)
    if voted:
        flipped = d.test_calls & ~d.voted_calls
        for p in to_view(d.points_px[flipped], box):
            circle(img, p, 7.5 * S + 1.5, DARK, 4)
            circle(img, p, 7.5 * S, WHITE, int(1.6 * S))
    return img


def again_view(state, box=FULL):
    img = view(state["hidden_picture"], box)
    dots(img, state["again"][~state["again_car"]], box, STILL)
    dots(img, state["again"][state["again_car"]], box, CAR)
    return img


def counts(state):
    d = state["decision"]
    late = state["late"]
    return {
        "tested": int(len(d.points_px)),
        "tested_late": int(late.sum()),
        "moving_early": int((d.test_calls & ~late).sum()),
        "still_early": int((~d.test_calls & ~late).sum()),
        "moving_late": int((d.test_calls & late).sum()),
        "still_late": int((~d.test_calls & late).sum()),
        "moving_to_still": int((d.test_calls & ~d.voted_calls).sum()),
        "still_to_moving": int((~d.test_calls & d.voted_calls).sum()),
        "again": int(len(state["again"])),
        "again_on_car": int(state["again_car"].sum()),
        "car_hidden_pct": state["car_pct"],
        "still_hidden_pct": state["still_pct"],
    }


def crop_box(points, pad=70, min_width=340):
    lo, hi = points.min(axis=0) - pad, points.max(axis=0) + pad
    bw = max(hi[0] - lo[0], (hi[1] - lo[1]) * W / H, min_width)
    bw = int(min(bw, W))
    bh = int(round(bw * H / W))
    cx, cy = (lo + hi) / 2
    x0 = int(np.clip(cx - bw / 2, 0, W - bw))
    y0 = int(np.clip(cy - bh / 2, 0, H - bh))
    return (x0, y0, bw, bh)


report = {}
for tag, at_s in (("a", 42.69), ("b", 43.54)):
    frames = window_frames(rig, rec, motion, stamps, at_s)
    second = frames[-1]
    pictures = [colour_picture(f) for f in frames]
    picture = pictures[-1]
    car = car_mask(labels, second.stamp_ns, second.left.shape)
    old = before.window_motions(rig, detector, motion, frames)
    new = window_test.window_motions(rig, detector, motion, frames)
    was = gate_state(old, second, car, picture)
    now = gate_state(new, second, car, picture, late_from=len(old.first_px))
    times = [round((f.stamp_ns - stamps[0]) / 1e9, 2) for f in frames]
    found = window_test.found_px(detector, frames[0].left)
    report[tag] = {
        "times": times,
        "car_share_pct": round(float(car.mean() * 100), 1),
        "found_oldest": int(len(found)),
        "found_oldest_on_car": int(on_car(found, car).sum()),
        "before": counts(was),
        "after": counts(now),
    }

    if tag == "a":
        for k, p in enumerate(pictures):
            cv2.imwrite(f"{OUT}/a_window_{k}.jpg", p, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        img = view(pictures[0], FULL)
        dots(img, found, FULL, FOUND)
        save("a_found_oldest", img)
        save("a_tested_before", calls_view(picture, was, car, FULL))
        save("a_tested_after", calls_view(picture, now, car, FULL))
        for name, state in (("before", was), ("after", now)):
            img = view(picture, FULL)
            shade(img, state["grown"], FULL)
            outline(img, car, FULL)
            save(f"a_hidden_{name}", img)
            save(f"a_again_{name}", again_view(state))
    else:
        d = now["decision"]
        seat = d.points_px[now["late"] & ~d.test_calls & on_car(d.points_px, car)]
        centre = np.median(seat, axis=0)
        box = crop_box(seat[np.linalg.norm(seat - centre, axis=1) < 150], pad=60, min_width=300)
        report[tag]["crop"] = box
        img = view(picture, FULL)
        x0, y0, bw, bh = box
        cv2.rectangle(img, (x0 * S, y0 * S), ((x0 + bw) * S, (y0 + bh) * S), DARK, 3 * S + 2, cv2.LINE_AA)
        cv2.rectangle(img, (x0 * S, y0 * S), ((x0 + bw) * S, (y0 + bh) * S), WHITE, 3 * S, cv2.LINE_AA)
        save("b_picture", img)
        for name, state in (("before", was), ("after", now)):
            save(f"b_test_{name}", calls_view(picture, state, car, box))
            save(f"b_vote_{name}", calls_view(picture, state, car, box, voted=True))
            save(f"b_again_{name}", again_view(state))

with open(f"{OUT}/data.json", "w") as f:
    json.dump(report, f, indent=1)
print(json.dumps(report, indent=1))
