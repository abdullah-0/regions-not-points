"""F-25: which calls make our masks cover the road on drive 01's bridge, 21 to 28 s. True motion, 5-picture test, no SLAM.

Repeats src's region decision (ours.regions.region_decision) with bookkeeping, asserted equal to it picture by picture,
and sorts each hidden pixel by the step that hid it: a piece mostly called moving (each pixel takes its nearest corner's
call, no reach limit), a mixed piece (a call reaches 20 px, D-45), the fill where stereo gives no depth (20 px), or the
15 px growth. Each hidden pixel also keeps the corner whose call hid it. Pixels and corners are sorted by height above
the road: a plane fitted to the stereo points below the horizon. Changes nothing in src/.
Run in the container from this folder: PYTHONPATH=~/src python3 bridge.py <from s> <to s> [sheet seconds...]
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from corners import corner_detector
from experiment import DATASETS
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.point_test import GATE_CONFIDENCE
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from ours.regions import (
    MIXED_PIECE_REACH_PX,
    MOVING_SHARE,
    NO_PIECE,
    NO_PIECE_PX,
    depth_pieces,
    neighbour_calls,
    piece_at,
    pixels_of,
    region_decision,
    without_clamp,
)
from ours.window_test import WINDOW_PICTURES, window_motions
from recording import NANOSECONDS_PER_SECOND, Recording

RECORDING = Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01")
SETTINGS = Path.home() / "src" / "settings" / "kitti_2011_10_03_stereo.yaml"
OUT = Path(__file__).parent
ROAD_M = 0.25
RAISED_M = 2.0
PLANE_FIT_M = 0.10
PLANE_RANGE_M = 40.0
PLANE_TRIES = 300
CLASSES = ("road", "raised", "high", "below", "no depth")
STEPS = ("most_moving_piece", "mixed_piece", "no_depth_fill", "growth")
CLASS_COLOURS = {"road": (255, 120, 0), "raised": (0, 220, 255), "high": (60, 200, 60), "below": (200, 0, 200)}
STEP_COLOURS = {
    "most_moving_piece": (40, 40, 255),
    "mixed_piece": (0, 160, 255),
    "no_depth_fill": (200, 80, 200),
    "growth": (150, 150, 150),
}


def points_3d(rig, disparity_px):
    rows, columns = np.indices(disparity_px.shape)
    depth = np.where(disparity_px > 0, rig.focal_x_px * rig.baseline_m / np.maximum(disparity_px, 1e-6), np.nan)
    x = (columns - rig.centre_x_px) * depth / rig.focal_x_px
    y = (rows - rig.centre_y_px) * depth / rig.focal_y_px
    return np.dstack([x, y, depth])


def road_plane(rig, xyz, rng):
    """Up normal and offset of the road: the plane with most stereo points within 10 cm, its normal near up (-y)."""
    rows = np.arange(xyz.shape[0])[:, None] > rig.centre_y_px + 10
    candidates = xyz[rows[:, 0]].reshape(-1, 3)
    candidates = candidates[np.isfinite(candidates[:, 2]) & (candidates[:, 2] < PLANE_RANGE_M)]
    best, best_count = None, 0
    for _ in range(PLANE_TRIES):
        a, b, c = candidates[rng.choice(len(candidates), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        if normal[1] > 0:
            normal = -normal
        if normal[1] > -np.cos(np.radians(20)):
            continue
        count = np.sum(np.abs(candidates @ normal - normal @ a) < PLANE_FIT_M)
        if count > best_count:
            best, best_count = (normal, normal @ a), count
    normal, offset = best
    inliers = candidates[np.abs(candidates @ normal - offset) < PLANE_FIT_M]
    centre = inliers.mean(axis=0)
    normal = np.linalg.svd(inliers - centre, full_matrices=False)[2][-1]
    if normal[1] > 0:
        normal = -normal
    return normal, normal @ centre


def height_classes(xyz, plane):
    normal, offset = plane
    height = xyz @ normal - offset
    classes = np.full(height.shape, "no depth", dtype=object)
    known = np.isfinite(height)
    classes[known & (np.abs(height) <= ROAD_M)] = "road"
    classes[known & (height > ROAD_M) & (height <= RAISED_M)] = "raised"
    classes[known & (height > RAISED_M)] = "high"
    classes[known & (height < -ROAD_M)] = "below"
    return classes


def sorted_decision(second, motions):
    pieces = depth_pieces(without_clamp(second).disparity_px)
    shape = pieces.shape
    usable = motions.tested & (piece_at(pieces, motions.second_px) != NO_PIECE)
    points_px = motions.second_px[usable]
    test_calls = motions.flagged(GATE_CONFIDENCE)[usable]
    steps = {step: np.zeros(shape, dtype=bool) for step in STEPS[:3]}
    source = np.full(shape, -1)
    piece_rows = []
    piece_of_point = piece_at(pieces, points_px)
    calls = neighbour_calls(points_px, piece_of_point, test_calls)
    for piece in np.unique(piece_of_point[calls]):
        in_piece = np.flatnonzero(piece_of_point == piece)
        rows, columns, pixels = pixels_of(pieces, piece)
        share = calls[in_piece].mean()
        most = share > MOVING_SHARE
        distance, nearest = cKDTree(points_px[in_piece]).query(
            pixels, distance_upper_bound=np.inf if most else MIXED_PIECE_REACH_PX
        )
        reached = np.isfinite(distance)
        hidden = np.zeros(len(pixels), dtype=bool)
        hidden[reached] = calls[in_piece][nearest[reached]]
        steps["most_moving_piece" if most else "mixed_piece"][rows[hidden], columns[hidden]] = True
        source[rows[hidden], columns[hidden]] = in_piece[nearest[hidden]]
        piece_rows.append({"piece": piece, "most": most, "share": share, "corners": in_piece, "pixels": (rows, columns)})
    if calls.any():
        moving = np.flatnonzero(calls)
        rows, columns, pixels = pixels_of(pieces, NO_PIECE)
        distance, nearest = cKDTree(points_px[moving]).query(pixels, distance_upper_bound=NO_PIECE_PX)
        reached = np.isfinite(distance)
        steps["no_depth_fill"][rows[reached], columns[reached]] = True
        source[rows[reached], columns[reached]] = moving[nearest[reached]]
    area = steps["most_moving_piece"] | steps["mixed_piece"] | steps["no_depth_fill"]
    assert np.array_equal(area, region_decision(second, motions).area), "bookkeeping differs from src"
    steps["growth"] = CHOSEN_HIDING.hidden_area(area) & ~area
    return pieces, points_px, test_calls, calls, steps, source, piece_rows


def percent(part, whole):
    return round(100.0 * part / whole, 1) if whole else ""


def picture_row(time_s, plane, classes, points_px, test_calls, calls, steps, source, piece_rows):
    size = classes.size
    road = classes == "road"
    hidden = steps["most_moving_piece"] | steps["mixed_piece"] | steps["no_depth_fill"] | steps["growth"]
    corner_class = classes[tuple(np.rint(points_px[:, ::-1]).astype(int).T)] if len(points_px) else np.array([])
    row = {
        "time_s": f"{time_s:.2f}",
        "camera_above_road_m": f"{-plane[1]:.2f}",
        "hidden_percent": percent(hidden.sum(), size),
        "road_percent_of_picture": percent(road.sum(), size),
        "road_hidden_percent": percent((hidden & road).sum(), road.sum()),
        "corners_tested": len(points_px),
        "test_moving": int(test_calls.sum()),
        "voted_moving": int(calls.sum()),
    }
    for name in CLASSES:
        row[f"test_moving_{name}"] = int((test_calls & (corner_class == name)).sum())
    for step in STEPS:
        row[f"hidden_by_{step}"] = percent(steps[step].sum(), size)
        row[f"road_hidden_by_{step}"] = percent((steps[step] & road).sum(), road.sum())
    # Whose call hid the road (growth has no corner of its own).
    road_source = source[road & (source >= 0)]
    for name in CLASSES:
        row[f"road_hidden_by_{name}_corners"] = percent((corner_class[road_source] == name).sum(), road.sum())
    row["road_hidden_by_vote_added"] = percent((~test_calls[road_source]).sum(), road.sum())
    most = [piece for piece in piece_rows if piece["most"]]
    if most:
        biggest = max(most, key=lambda piece: len(piece["pixels"][0]))
        rows, columns = biggest["pixels"]
        piece_classes = corner_class[biggest["corners"]]
        piece_calls = calls[biggest["corners"]]
        row["biggest_most_moving_piece_percent"] = percent(len(rows), size)
        row["its_road_percent"] = percent(road[rows, columns].sum(), len(rows))
        row["its_corners"] = len(biggest["corners"])
        row["its_moving_share"] = f"{biggest['share']:.2f}"
        for name in ("road", "raised", "high"):
            row[f"its_moving_{name}"] = int((piece_calls & (piece_classes == name)).sum())
            row[f"its_still_{name}"] = int((~piece_calls & (piece_classes == name)).sum())
    return row


def sheet(picture, time_s, classes, points_px, test_calls, calls, steps, pieces, piece_rows):
    colour = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
    font = cv2.FONT_HERSHEY_SIMPLEX

    calls_panel = colour.copy()
    for point, called, voted in zip(points_px, test_calls, calls):
        ink = (40, 40, 255) if called else ((0, 160, 255) if voted else (120, 220, 60))
        cv2.circle(calls_panel, tuple(np.rint(point).astype(int)), 2, ink, -1, cv2.LINE_AA)
    cv2.putText(calls_panel, f"{time_s:.1f} s calls: red moving, orange made moving by the vote, green still",
                (8, 24), font, 0.6, (255, 255, 255), 2)

    class_panel = colour.copy()
    for name, ink in CLASS_COLOURS.items():
        area = classes == name
        class_panel[area] = (0.5 * class_panel[area] + 0.5 * np.array(ink)).astype(np.uint8)
    cv2.putText(class_panel, "height: blue road, yellow 0.25-2 m (rails, cars), green higher, plain no depth",
                (8, 24), font, 0.6, (255, 255, 255), 2)

    step_panel = (colour * 0.6).astype(np.uint8)
    for step in STEPS:
        area = steps[step]
        step_panel[area] = (0.35 * step_panel[area] + 0.65 * np.array(STEP_COLOURS[step])).astype(np.uint8)
    for piece in piece_rows:
        if piece["most"]:
            outline = (pieces == piece["piece"]).astype(np.uint8)
            contours, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(step_panel, contours, -1, (255, 255, 255), 1)
    cv2.putText(step_panel, "hidden by: red most-moving piece (white outline), orange 20 px reach, purple no depth, grey growth",
                (8, 24), font, 0.55, (255, 255, 255), 2)

    hidden = steps["most_moving_piece"] | steps["mixed_piece"] | steps["no_depth_fill"]
    masked = CHOSEN_HIDING.hide(colour.copy(), hidden)
    cv2.putText(masked, "as ORB-SLAM3 sees it", (8, 24), font, 0.6, (0, 0, 255), 2)
    return np.vstack([calls_panel, class_panel, step_panel, masked])


def main():
    start_s, end_s = float(sys.argv[1]), float(sys.argv[2])
    sheet_seconds = [float(x) for x in sys.argv[3:]]
    rig = stereo_rig(SETTINGS)
    detector = corner_detector(SETTINGS)
    truth = TrueMotion(true_path(RECORDING), rig.camera_in_body)
    stamps = RECORDING.image_timestamps_ns()
    times = [(stamp - stamps[0]) / NANOSECONDS_PER_SECOND for stamp in stamps]
    chosen = [i for i, t in enumerate(times) if start_s <= t < end_s and i >= WINDOW_PICTURES - 1]
    sheet_indices = {min(range(len(times)), key=lambda i: abs(times[i] - at)) for at in sheet_seconds}
    rng = np.random.default_rng(0)
    frames, rows = {}, []
    (OUT / "sheets").mkdir(exist_ok=True)
    for index in chosen:
        for i in range(index - WINDOW_PICTURES + 1, index + 1):
            if i not in frames:
                frames[i] = stereo_frame(rig, RECORDING, stamps[i])
        for old in [i for i in frames if i < index - WINDOW_PICTURES + 1]:
            del frames[old]
        window = [frames[i] for i in range(index - WINDOW_PICTURES + 1, index + 1)]
        second = window[-1]
        motions = window_motions(rig, detector, truth, window)
        pieces, points_px, test_calls, calls, steps, source, piece_rows = sorted_decision(second, motions)
        xyz = points_3d(rig, without_clamp(second).disparity_px)
        plane = road_plane(rig, xyz, rng)
        classes = height_classes(xyz, plane)
        rows.append(picture_row(times[index], plane, classes, points_px, test_calls, calls, steps, source, piece_rows))
        print(", ".join(f"{k} {rows[-1][k]}" for k in ("time_s", "hidden_percent", "road_hidden_percent")), flush=True)
        if index in sheet_indices:
            picture = rig.straightened(
                cv2.imread(str(RECORDING.image_file(LEFT_CAMERA, second.stamp_ns)), cv2.IMREAD_GRAYSCALE), LEFT_CAMERA
            )
            out = sheet(picture, times[index], classes, points_px, test_calls, calls, steps, pieces, piece_rows)
            cv2.imwrite(str(OUT / "sheets" / f"bridge_{times[index]:05.2f}s.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 82])
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(OUT / f"bridge_{start_s:g}_{end_s:g}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
