# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin, with the flight's name as argument.
# Test 2 in front of ORB-SLAM3: the true shape of every object (one region per colour of VIODE's label picture),
# hidden whole when most of its tested points are called moving by version A of our 5-picture test.
# The right picture gets the left area shifted by depth, as in region_gate.py. True camera motion. 5 runs.
import importlib.util
import sys
from dataclasses import replace

import cv2
import numpy as np

sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import (
    VIODE_SETTINGS,
    Case,
    gated_recordings_folder,
    print_table,
    run_cases,
    selected_cases,
    start_session,
    viode_recordings,
    write_table,
)
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING, AreaMasks, area_in_right, write_gated_recording
from motion_gate.labels import packed
from motion_gate.point_test import GATE_CONFIDENCE
from motion_gate.stereo import LEFT_CAMERA, RIGHT_CAMERA, stereo_rig, stereo_windows
from recording import Recording
from region_gate import hidden_row

RUNS = 5
spec = importlib.util.spec_from_file_location(
    "window_test_a", "/home/ubuntu/results/probes/2026-10-15_16/code_before_each_fix/window_test_before_F-09.py"
)
version_a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(version_a)


def object_regions(recording, stamp_ns):
    label = cv2.imread(str(recording.label_file(LEFT_CAMERA, stamp_ns)))
    blue, green, red = (label[..., channel].astype(np.uint32) for channel in range(3))
    colours = packed(red, green, blue)
    regions = np.zeros(colours.shape, dtype=np.int32)
    next_id = 1
    for colour in np.unique(colours):
        count, parts = cv2.connectedComponents((colours == colour).astype(np.uint8), connectivity=4)
        inside = parts > 0
        regions[inside] = parts[inside] + next_id - 1
        next_id += count - 1
    return regions


def shape_area(regions, motions):
    tested = motions.tested
    region_of_point = regions[tuple(np.rint(motions.second_px[tested][:, ::-1]).astype(int).T)]
    calls = motions.flagged(GATE_CONFIDENCE)[tested]
    area = np.zeros(regions.shape, dtype=bool)
    for region in np.unique(region_of_point):
        if calls[region_of_point == region].mean() > 0.5:
            area |= regions == region
    return area


def area_masks(case):
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    motion = TrueMotion(true_path(recording), rig.camera_in_body)
    masks, shape = {}, None
    for frames in stereo_windows(rig, recording, recording.image_timestamps_ns(), version_a.WINDOW_PICTURES, motion.covers):
        newest = frames[-1]
        motions = version_a.window_motions(rig, detector, motion, frames)
        area = shape_area(object_regions(recording, newest.stamp_ns), motions)
        shape = area.shape
        masks[(LEFT_CAMERA, newest.stamp_ns)] = np.packbits(area)
        masks[(RIGHT_CAMERA, newest.stamp_ns)] = np.packbits(area_in_right(area, newest.disparity_px))
    return AreaMasks(shape, masks)


cases = selected_cases([Case(recording, VIODE_SETTINGS, "") for recording in viode_recordings()], sys.argv[1:])
session_folder = start_session("probes/2026-10-16_region_tests/test2_slam")
with gated_recordings_folder(session_folder, False) as folder:
    gated_cases, hidden = [], []
    for case in cases:
        masks = area_masks(case)
        gated = Recording(case.recording.name, folder / case.recording.name)
        write_gated_recording(case.recording, masks, CHOSEN_HIDING, gated)
        print(f"{gated.name}: true object shapes, hidden when most of their points are called moving (version A)", flush=True)
        gated_cases.append(replace(case, recording=gated))
        hidden.append(hidden_row(case.recording, masks))
        write_table(session_folder / "hidden.csv", hidden)
    print_table(hidden)
    run_cases(gated_cases, RUNS, session_folder)
