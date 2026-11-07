# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin.
# Pictures for F-14, F-15, F-16: which corners the floor and ceiling layers hand to our own motion, on real frames.
#   Layers are found once early in the flight (as D-31 says) and carried to the picture with the true pose, so the
#   picture shows the geometry alone. Corners are those our test gets for the pair (true motion for the pair).
#   Panels: 1 picture, moving cars outlined; 2 floor band (green) and ceiling band (blue), corners in them, white still,
#   red on a car; 3 floor corners by the uncertainty of their height; 4 corners left after fix A (height within 0.10 m
#   of the floor and uncertainty at most 0.05 m; ceiling corners untouched).
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from recording import NANOSECONDS_PER_SECOND

OUT = Path("/home/ubuntu/results/probes/2026-10-17_floor_layer")
UP_WORLD = np.array([0.0, 0.0, -1.0])
MIN_DISPARITY_PX, NEAR_M, LAYER_BIN_M, LAYER_PX = 0.5, 8.0, 0.05, 1.0
BAND_M, SHARP_M = 0.10, 0.05
SHEETS = [
    ("F-14", "viode_parking_lot_high", 8.0, 17.95, "a car's low parts pass as floor"),
    ("F-15", "viode_parking_lot_mid", 8.0, 46.44, "the crowd leaves a few ceiling corners"),
    ("F-16", "viode_city_day_mid", 0.5, 30.02, "outdoors no floor corner is sharp"),
]


def strongest_layer(heights_m, below):
    chosen = heights_m[(heights_m < -0.2) if below else (heights_m > 0.2)]
    if len(chosen) < 100:
        return None
    counts, edges = np.histogram(chosen, np.arange(chosen.min(), chosen.max() + LAYER_BIN_M, LAYER_BIN_M))
    peak = int(np.argmax(counts))
    return (edges[peak] + edges[peak + 1]) / 2


def slope_of(rig, up, shape):
    rows, columns = np.indices(shape)
    return up[0] * (columns - rig.centre_x_px) / rig.focal_x_px + up[1] * (rows - rig.centre_y_px) / rig.focal_y_px + up[2]


def band(disparity, slope, height, focal_baseline):
    if height is None:
        return np.zeros(disparity.shape, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = focal_baseline * slope / height
    expected = np.where(expected > 0, expected, np.nan)
    return (disparity > MIN_DISPARITY_PX) & (np.abs(disparity - expected) <= LAYER_PX)


def found_layers(rig, frame, up, focal_baseline):
    disparity = frame.disparity_px
    slope = slope_of(rig, up, disparity.shape)
    valid = disparity > MIN_DISPARITY_PX
    heights = np.full(disparity.shape, np.nan)
    heights[valid] = focal_baseline / disparity[valid] * slope[valid]
    near = valid & (disparity > focal_baseline / NEAR_M)
    result = {}
    for name, below in (("floor", True), ("ceiling", False)):
        height = strongest_layer(heights[near], below)
        for _ in range(2):
            if height is None:
                break
            on = band(disparity, slope, height, focal_baseline) & near
            if on.sum() < 100:
                break
            height = float(np.median(heights[on]))
        result[name] = height
    return result


def panel(image, caption):
    out = image.copy()
    (w, h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(out, (0, 0), (w + 12, h + 12), (0, 0, 0), -1)
    cv2.putText(out, caption, (6, h + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def tint(base, mask, colour, strength=0.45):
    out = base.copy()
    out[mask] = (out[mask] * (1 - strength) + np.array(colour) * strength).astype(np.uint8)
    return out


def dots(image, points_px, colours):
    for (x, y), colour in zip(np.rint(points_px).astype(int), colours):
        cv2.circle(image, (int(x), int(y)), 3, tuple(int(c) for c in colour), -1, cv2.LINE_AA)
    return image


def outline(image, car):
    contours, _ = cv2.findContours(car.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, (255, 255, 255), 2)
    return image


def sharpness_colour(sigma_m):
    if sigma_m <= SHARP_M:
        return (255, 255, 0)  # cyan: sharp enough for fix A
    if sigma_m <= 0.15:
        return (0, 230, 255)  # yellow
    if sigma_m <= 0.30:
        return (0, 140, 255)  # orange
    return (0, 0, 255)  # red: rougher than 30 cm


for failure, flight, anchor_s, time_s, title in SHEETS:
    case = selected_cases(CASES, [flight])[0]
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    labels = moving_labels(recording)
    stamps = [s for s in recording.image_timestamps_ns() if truth.covers(s)]
    at = lambda t: min(range(len(stamps)), key=lambda k: abs((stamps[k] - stamps[0]) / NANOSECONDS_PER_SECOND - t))
    focal_baseline = rig.focal_x_px * rig.baseline_m

    anchor = stamps[at(anchor_s)]
    anchor_pose = truth.camera_pose(anchor)
    layers = found_layers(rig, stereo_frame(rig, recording, anchor), anchor_pose[:3, :3].T @ UP_WORLD, focal_baseline)
    world = {name: (h + float(anchor_pose[:3, 3] @ UP_WORLD) if h is not None else None) for name, h in layers.items()}

    k = at(time_s)
    first, second = stereo_frame(rig, recording, stamps[k - 1]), stereo_frame(rig, recording, stamps[k])
    pose = truth.camera_pose(second.stamp_ns)
    up = pose[:3, :3].T @ UP_WORLD
    camera_up = float(pose[:3, 3] @ UP_WORLD)
    heights = {name: (w - camera_up if w is not None else None) for name, w in world.items()}
    slope = slope_of(rig, up, second.disparity_px.shape)
    floor = band(second.disparity_px, slope, heights["floor"], focal_baseline)
    ceiling = band(second.disparity_px, slope, heights["ceiling"], focal_baseline) & ~floor

    motions = point_motions(rig, detector, truth.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
    columns, rows = np.rint(motions.second_px).astype(int).T
    car = labels.mask(LEFT_CAMERA, second.stamp_ns)
    on_car = car[rows, columns]
    on_floor = motions.tested & floor[rows, columns]
    on_ceiling = motions.tested & ceiling[rows, columns]
    points = motions.second_position_m
    above = points @ up - (heights["floor"] if heights["floor"] is not None else np.nan)
    sigma = np.sqrt(np.einsum("i,nij,j->n", up, motions.second_covariance, up))
    sharp = on_floor & (np.abs(above) <= BAND_M) & (sigma <= SHARP_M)
    left = sharp | on_ceiling

    picture = cv2.cvtColor(second.left, cv2.COLOR_GRAY2BGR)
    shown = (motions.tested & (floor | ceiling)[rows, columns])
    still_red = lambda mask: [(40, 40, 230) if c else (255, 255, 255) for c in on_car[mask]]
    floor_sigma = sigma[on_floor]
    t = (second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND
    sheet = np.vstack([
        np.hstack([
            panel(outline(picture.copy(), car), f"1 {flight.removeprefix('viode_')}, {t:.2f} s, moving cars outlined"),
            panel(dots(tint(tint(picture, floor, (60, 200, 60)), ceiling, (220, 120, 40)), motions.second_px[shown], still_red(shown)),
                  f"2 floor green, ceiling blue: {on_floor.sum()} floor corners ({(on_floor & on_car).sum()} on cars), {on_ceiling.sum()} ceiling"),
        ]),
        np.hstack([
            panel(dots((picture * 0.55).astype(np.uint8), motions.second_px[on_floor], [sharpness_colour(s) for s in floor_sigma]),
                  f"3 floor corners' height uncertainty: {(floor_sigma <= SHARP_M).sum()} under 5 cm (cyan), median {np.median(floor_sigma) * 100 if len(floor_sigma) else 0:.0f} cm"),
            panel(dots((picture * 0.55).astype(np.uint8), motions.second_px[left], still_red(left)),
                  f"4 after fix A: {sharp.sum()} floor + {on_ceiling.sum()} ceiling corners left, {(left & on_car).sum()} on cars"),
        ]),
    ])
    name = f"{failure}_{flight.removeprefix('viode_')}_{t:06.2f}s.jpg"
    cv2.imwrite(str(OUT / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # corners inside a car's filled outline that the labels do not mark as car (glass, seen-through interior)
    filled = np.zeros(car.shape, dtype=np.uint8)
    contours, _ = cv2.findContours(car.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, contours, -1, 1, -1)
    in_outline = filled[rows, columns].astype(bool) & ~on_car
    for name, mask in (("floor", on_floor), ("ceiling", on_ceiling)):
        hidden = mask & in_outline
        if hidden.any():
            height = heights[name]
            print(f"{failure}: {hidden.sum()} of {mask.sum()} {name} corners lie inside a car's outline but off its label; "
                  f"depth median {np.median(points[hidden, 2]):.1f} m, height off the {name} median {np.median(points[hidden] @ up - height):+.2f} m, "
                  f"called moving by the true-motion test {int(motions.flagged(99)[hidden].sum())}", flush=True)
    car_floor = on_floor & on_car
    print(f"{failure} {name}: camera {-heights['floor']:.2f} m above floor; floor corners {on_floor.sum()}, on cars {car_floor.sum()} "
          f"(height above floor median {np.median(above[car_floor]) if car_floor.any() else float('nan'):.2f} m, depth median "
          f"{np.median(points[car_floor, 2]) if car_floor.any() else float('nan'):.1f} m); sharp {sharp.sum()}; ceiling {on_ceiling.sum()}; "
          f"floor sigma median {np.median(floor_sigma) * 100 if len(floor_sigma) else float('nan'):.0f} cm", flush=True)
