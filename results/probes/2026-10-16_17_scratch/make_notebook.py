# Writes Paper One/notebooks/step_by_step.ipynb. Scratch generator, not part of the repo.
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append(
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}
    )


md("""
# Our method, step by step

One picture of a VIODE flight goes through each step of our method, in order. Each cell runs one step with the real code in `src/` and shows the real picture.

- Run the cells from the top with Shift+Enter.
- Change `FLIGHT`, `AT_S`, or `VERSION` in the next cell, then run everything again (Run menu, Run All Cells).
- Edit a file in `src/ours/` or `src/motion_gate/`, then run the cell of that step again. The change is picked up without a restart.
- The camera's own motion is the true one from the simulator, so this is our method's best case.
- The car's true outline comes from VIODE's labels. Our method never sees them. They are only used to show and count what it got right.
""")

code('''
FLIGHT = "viode_parking_lot_mid"
AT_S = 42.69   # seconds from the start of the flight
VERSION = "A"  # "A": the code behind every ORB-SLAM3 result so far. "B": with the late corners of 16 Oct.
''')

md("""
**Setup.** Loads the code and a few drawing helpers. Colours on the pictures: pink = called moving, teal = called still or on the still world, white ring = no depth, yellow = corner found, orange = on the moving car.
""")

code('''
%load_ext autoreload
%autoreload 2
%matplotlib inline

import importlib.util
import sys

sys.path.insert(0, "/home/ubuntu/src")

import cv2
import matplotlib.pyplot as plt
import numpy as np

from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING, area_in_right
from motion_gate.labels import moving_labels
from motion_gate.point_test import CUT_OFFS, GATE_CONFIDENCE, followed
from motion_gate.stereo import LEFT_CAMERA, RIGHT_CAMERA, stereo_rig
from ours import window_test
from ours.regions import NO_PIECE, depth_pieces, region_decision
from region_score import car_mask, hidden_shares, window_frames
from region_sheet import depth_picture

VERSION_A_FILE = "/home/ubuntu/results/probes/2026-10-15_16/code_before_each_fix/window_test_before_F-09.py"
MOVING, STILL, NO_DEPTH, FOUND, ON_CAR = (113, 61, 255), (194, 224, 47), (255, 255, 255), (63, 210, 255), (42, 138, 255)


def version_code(version):
    if version == "B":
        return window_test
    spec = importlib.util.spec_from_file_location("window_test_a", VERSION_A_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def camera_picture(frame, camera=LEFT_CAMERA):
    return rig.straightened(cv2.imread(str(recording.image_file(camera, frame.stamp_ns))), camera)


def marked(picture, points, colour, radius=3, filled=True):
    panel = picture.copy()
    for x, y in np.rint(np.asarray(points).reshape(-1, 2)).astype(int):
        cv2.circle(panel, (int(x), int(y)), radius, colour, -1 if filled else 1, cv2.LINE_AA)
    return panel


def shaded(picture, area, colour=ON_CAR, strength=0.45):
    panel = picture.copy()
    panel[area] = ((1 - strength) * panel[area] + strength * np.array(colour)).astype(np.uint8)
    return panel


def with_outline(picture, mask, colour=(255, 255, 255)):
    panel = picture.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel, contours, -1, colour, 2, cv2.LINE_AA)
    return panel


def corners_in(picture):
    return cv2.KeyPoint_convert(detector.detect(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))).reshape(-1, 2)


def on(mask, points):
    columns, rows = np.rint(np.asarray(points).reshape(-1, 2)).astype(int).T
    return mask[rows, columns]


def show(*panels, titles=(), width=7.5):
    figure, axes = plt.subplots(1, len(panels), figsize=(width * len(panels), width * 0.64 + 0.4), squeeze=False)
    for axis, panel, title in zip(axes[0], panels, list(titles) + [""] * len(panels)):
        axis.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB) if panel.ndim == 3 else panel)
        axis.set_title(title, fontsize=11)
        axis.tick_params(labelsize=7)
    figure.tight_layout()
    plt.show()
''')

md("""
**The flight.** Loads the recording, the camera settings, the corner finder (OpenCV's ORB with ORB-SLAM3's settings), the true camera motion, and the labels.
""")

code('''
case = selected_cases(CASES, [FLIGHT])[0]
recording = case.recording
rig = stereo_rig(case.settings_file)
detector = corner_detector(case.settings_file)
motion = TrueMotion(true_path(recording), rig.camera_in_body)
labels = moving_labels(recording)
stamps = recording.image_timestamps_ns()
method = version_code(VERSION)
print(f"{FLIGHT}: {len(stamps)} pictures over {(stamps[-1] - stamps[0]) / 1e9:.1f} s. Version {VERSION}.")
''')

md("""
## Step 1. The 5 pictures

Our method judges the newest picture by looking back over the 4 before it, a quarter of a second.
""")

code('''
frames = window_frames(rig, recording, motion, stamps, AT_S)
pictures = [camera_picture(frame) for frame in frames]
newest, picture = frames[-1], pictures[-1]
car = car_mask(labels, newest.stamp_ns, newest.left.shape)
times = [(frame.stamp_ns - stamps[0]) / 1e9 for frame in frames]
show(*pictures, titles=[f"{t:.2f} s" for t in times], width=3.6)
print(f"The moving car covers {car.mean() * 100:.1f}% of the newest picture.")
''')

md("""
## Step 2. Depth

Each pixel of the left picture is found again in the right picture. Nearer things shift more between the two. Brighter is nearer. Black means no match was found.
""")

code('''
show(picture, depth_picture(newest.disparity_px), titles=["newest picture", "depth"])
''')

md("""
## Step 3. Corners found

A corner is a point with sharp texture that can be found again in the next picture. Version A looks for corners only in the oldest picture. Version B also looks in pictures 2 to 4 and keeps the ones more than 3 pixels from a corner it already follows.
""")

code('''
found = [corners_in(p) for p in pictures]
searched = 1 if VERSION == "A" else 4
show(*[marked(p, c, FOUND) for p, c in zip(pictures[:searched], found[:searched])],
     titles=[f"{t:.2f} s: {len(c)} corners" for t, c in zip(times, found[:searched])], width=7.5 if searched == 1 else 3.6)
''')

md("""
## Step 4. Following the corners

Each corner of the oldest picture is followed into the next picture, then the next, up to the newest. Each step must also work backwards to within 1 pixel, or the corner is dropped. This cell redraws that loop for display. The method's own loop is in `window_test.py`.
""")

code('''
points, alive = found[0], np.ones(len(found[0]), dtype=bool)
path = [points]
for earlier, later in zip(frames[:-1], frames[1:]):
    points, kept = followed(earlier.left, later.left, points)
    alive &= kept
    path.append(points)
panel = picture.copy()
for k in np.flatnonzero(alive):
    cv2.polylines(panel, [np.rint([p[k] for p in path]).astype(np.int32)], False, FOUND, 1, cv2.LINE_AA)
show(marked(panel, path[-1][alive], FOUND, radius=2), titles=[f"{alive.sum()} of {len(alive)} corners followed through all 5 pictures"])
''')

md("""
## Step 5. Did each point move?

For each followed corner, depth gives its 3D place in the oldest picture and in the newest. Move the old place by the camera's own motion: that is where the point would be if it stood still. If its real place is too far from there, it is called moving. "Too far" is a score above 11.34, which a still point passes 99 times in 100.
""")

code('''
motions = method.window_motions(rig, detector, motion, frames)
calls = motions.flagged(GATE_CONFIDENCE)
tested = motions.tested
panel = marked(picture, motions.second_px[tested & ~calls], STILL)
panel = marked(panel, motions.second_px[calls], MOVING)
panel = marked(panel, motions.second_px[~tested], NO_DEPTH, filled=False)
show(with_outline(panel, car), titles=["white line: the true car outline"])
print(f"{calls.sum()} called moving, {(tested & ~calls).sum()} called still, {(~tested).sum()} with no depth.")
''')

md("""
**Look at one point.** Give a pixel from the picture above. It prints the nearest tested point's numbers.
""")

code('''
def point_at(x, y):
    i = int(np.argmin(np.hypot(*(motions.second_px - (x, y)).T)))
    print(f"point {i}: from {motions.first_px[i].round(1)} to {motions.second_px[i].round(1)} px")
    print(f"3D place, first and newest picture (m): {motions.first_position_m[i].round(2)}, {motions.second_position_m[i].round(2)}")
    score = motions.mahalanobis_squared[i]
    if np.isfinite(score):
        print(f"score {score:.2f} against a cut-off of {CUT_OFFS[GATE_CONFIDENCE]}: {'moving' if calls[i] else 'still'}")
    else:
        print("no depth, not tested")
    print(f"on the moving car (labels): {bool(on(car, motions.second_px[i]))}")


point_at(200, 200)
''')

md("""
## Step 6. Surfaces by depth

Cut the depth picture wherever two neighbouring pixels jump in depth (more than 1 pixel of shift, or 10 percent). Each connected piece is one surface. Pixels with no depth belong to no surface (black).
""")

code('''
pieces = depth_pieces(newest.disparity_px)
palette = np.random.default_rng(0).integers(60, 255, (pieces.max() + 1, 3), dtype=np.uint8)
palette[NO_PIECE] = 0
show(picture, palette[pieces], titles=["newest picture", f"{pieces.max()} surfaces"])
''')

md("""
## Step 7. The vote

Each point takes the majority answer of its 7 nearest points on the same surface, itself included. A tie stays still. A white ring marks a point whose answer the vote turned.
""")

code('''
decision = region_decision(newest, motions)
turned = decision.test_calls != decision.voted_calls
panel = marked(picture, decision.points_px[~decision.voted_calls], STILL)
panel = marked(panel, decision.points_px[decision.voted_calls], MOVING)
panel = marked(panel, decision.points_px[turned], NO_DEPTH, radius=8, filled=False)
show(panel, titles=[f"turned to still: {(decision.test_calls & ~decision.voted_calls).sum()}, turned to moving: {(~decision.test_calls & decision.voted_calls).sum()}"])
''')

md("""
## Step 8. The area to hide

Each pixel of a surface takes the answer of the nearest point on that surface. Pixels with no depth within 20 pixels of a moving point are added. The area is then grown by 15 pixels.
""")

code('''
area = CHOSEN_HIDING.hidden_area(decision.area)
car_percent, still_percent = hidden_shares(decision.area, car)
show(with_outline(shaded(picture, area), car), titles=[f"hidden: {car_percent}% of the moving car, {still_percent}% of the still world"])
''')

md("""
## Step 9. The pictures ORB-SLAM3 is given

The area is blurred in the left picture. The right picture gets the same area, shifted by each pixel's depth.
""")

code('''
left_given = CHOSEN_HIDING.hide(picture, decision.area)
right_given = CHOSEN_HIDING.hide(camera_picture(newest, RIGHT_CAMERA), area_in_right(decision.area, newest.disparity_px))
show(left_given, right_given, titles=["left camera", "right camera"])
''')

md("""
## Step 10. The corners ORB-SLAM3 finds again

ORB-SLAM3 picks up to 1,200 corners in the picture it is given. Orange: on the moving car. Teal: on the still world. The fewer orange, the better.
""")

code('''
again = corners_in(left_given)
again_on_car = on(car, again)
no_hiding = corners_in(picture)
panel = marked(left_given, again[~again_on_car], STILL)
panel = marked(panel, again[again_on_car], ON_CAR)
show(panel, titles=["orange: on the moving car, teal: on the still world"])
print(f"{again_on_car.sum()} of {len(again)} corners on the moving car. With nothing hidden: {on(car, no_hiding).sum()} of {len(no_hiding)}.")
''')

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (uav container)", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for number, cell in enumerate(cells):
    cell["id"] = f"cell-{number:02d}"
with open(sys.argv[1], "w") as file:
    json.dump(notebook, file, indent=1)
    file.write("\n")
print(f"{len(cells)} cells written to {sys.argv[1]}")
