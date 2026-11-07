# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin.
# D-31 step (a): the floor as the base layer, on a few pictures of parking lot mid, with the true camera tilt.
#   Up in the camera comes from the true orientation; which world axis is up is checked against the accelerometer at rest.
#   Every pixel with a disparity has a height along up, relative to the camera. The floor is the strongest layer of
#   heights below the camera (near pixels only), the ceiling the strongest above. A pixel is floor when its disparity is
#   within LAYER_PX of the disparity the floor plane gives at that pixel; farther than the floor means below it
#   (a reflection or a wrong match). Objects are the rest, cut into pieces at depth jumps as in our region method.
# Arguments: [flight] [mode] [times in s]. Mode "remembered": floor and ceiling are found once, in the first picture, kept as heights in the world, and
#   carried to the later pictures with the true camera pose (D-31: find the floor once and remember it).
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from experiment import selected_cases, write_table
from motion_gate.camera_motion import STARTUP_S, TrueMotion, imu_rows, true_path
from motion_gate.labels import moving_labels
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from ours.regions import depth_jumps, depth_pieces
from recording import NANOSECONDS_PER_SECOND

OUT = Path("/home/ubuntu/results/probes/2026-10-17_floor_layer")
FLIGHT = "viode_parking_lot_mid"
TIMES_S = [8.0, 44.0, 48.0]
MIN_DISPARITY_PX = 0.5
NEAR_M = 8.0
LAYER_BIN_M = 0.05
LAYER_PX = 1.0
MIN_OBJECT_PX = 200
SCALE = 0.75


def up_in_world(path, rows, start_ns):
    start_s = rows.seconds_since_start(start_ns)
    _, _, accel = rows.readings(start_s, start_s + STARTUP_S)
    felt_up = path.body_pose(start_ns)[:3, :3] @ (accel.mean(axis=0) / np.linalg.norm(accel.mean(axis=0)))
    up = np.zeros(3)
    axis = int(np.argmax(np.abs(felt_up)))
    up[axis] = np.sign(felt_up[axis])
    return up, felt_up


def strongest_layer(heights_m, below):
    chosen = heights_m[(heights_m < -0.2) if below else (heights_m > 0.2)]
    if len(chosen) < 100:
        return None
    edges = np.arange(chosen.min(), chosen.max() + LAYER_BIN_M, LAYER_BIN_M)
    if len(edges) < 2:
        return None
    counts, edges = np.histogram(chosen, edges)
    peak = int(np.argmax(counts))
    return (edges[peak] + edges[peak + 1]) / 2


def layer_disparity(slope, height_m, focal_baseline):
    # disparity a plane at this height (along up) gives at each pixel; NaN where the ray never meets it
    with np.errstate(divide="ignore", invalid="ignore"):
        disparity = focal_baseline * slope / height_m
    return np.where(disparity > 0, disparity, np.nan)


def find_layer(disparity, slope, focal_baseline, below, remembered=None):
    valid = disparity > MIN_DISPARITY_PX
    if remembered is not None:
        return remembered, valid & (np.abs(disparity - layer_disparity(slope, remembered, focal_baseline)) <= LAYER_PX)
    heights = np.full(disparity.shape, np.nan)
    heights[valid] = focal_baseline / disparity[valid] * slope[valid]
    near = valid & (disparity > focal_baseline / NEAR_M)
    height = strongest_layer(heights[near], below)
    if height is None:
        return None, np.zeros(disparity.shape, dtype=bool)
    for _ in range(2):
        expected = layer_disparity(slope, height, focal_baseline)
        on = valid & (np.abs(disparity - expected) <= LAYER_PX)
        if (on & near).sum() < 100:
            break
        height = float(np.median(heights[on & near]))
    expected = layer_disparity(slope, height, focal_baseline)
    return height, valid & (np.abs(disparity - expected) <= LAYER_PX)


def best_cover(labels_img, car):
    ids, counts = np.unique(labels_img[car & (labels_img > 0)], return_counts=True)
    if not len(ids):
        return 0, 0.0, 0.0
    best = ids[np.argmax(counts)]
    return int(best), counts.max() / max(1, car.sum()), counts.max() / (labels_img == best).sum()


def panel(image, caption):
    small = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    (w, h), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(small, (0, 0), (w + 12, h + 12), (0, 0, 0), -1)
    cv2.putText(small, caption, (6, h + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return small


def tint(base, mask, colour, strength=0.55):
    out = base.copy()
    out[mask] = (out[mask] * (1 - strength) + np.array(colour) * strength).astype(np.uint8)
    return out


def coloured(base, labels_img, keep=None):
    rng = np.random.default_rng(0)
    palette = rng.integers(60, 255, (labels_img.max() + 1, 3), dtype=np.uint8)
    out = (base * 0.35).astype(np.uint8)
    shown = labels_img > 0 if keep is None else keep
    out[shown] = palette[labels_img[shown]]
    return out


def outline(image, car):
    contours, _ = cv2.findContours(car.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, (255, 255, 255), 2)
    return image


arguments = sys.argv[1:]
if arguments and arguments[0].startswith("viode_"):
    FLIGHT = arguments.pop(0)
mode = arguments.pop(0) if arguments and not arguments[0].replace(".", "").isdigit() else "found"
TIMES_S = [float(a) for a in arguments] or TIMES_S
case = selected_cases(CASES, [FLIGHT])[0]
recording = case.recording
rig = stereo_rig(case.settings_file)
path = true_path(recording)
truth = TrueMotion(path, rig.camera_in_body)
labels = moving_labels(recording)
stamps = [s for s in recording.image_timestamps_ns() if truth.covers(s)]
up_world, felt_up = up_in_world(path, imu_rows(recording), stamps[0])
print(f"pictures already straight: {rig.straightening_maps is None}; felt up in world {np.round(felt_up, 3)} -> up {up_world}")
focal_baseline = rig.focal_x_px * rig.baseline_m
OUT.mkdir(exist_ok=True)
suffix = "" if mode == "found" else f"_{mode}"
prefix = "" if FLIGHT == "viode_parking_lot_mid" else FLIGHT.removeprefix("viode_") + "_"
world_layers = None
summary = []
for time_s in TIMES_S:
    stamp = min(stamps, key=lambda s: abs((s - stamps[0]) / NANOSECONDS_PER_SECOND - time_s))
    frame = stereo_frame(rig, recording, stamp)
    disparity = frame.disparity_px
    rows_px, columns_px = np.indices(disparity.shape)
    camera_pose = truth.camera_pose(stamp)
    up = camera_pose[:3, :3].T @ up_world
    slope = up[0] * (columns_px - rig.centre_x_px) / rig.focal_x_px + up[1] * (rows_px - rig.centre_y_px) / rig.focal_y_px + up[2]
    valid = disparity > MIN_DISPARITY_PX
    camera_up_m = float(camera_pose[:3, 3] @ up_world)

    carried = (None, None) if world_layers is None else (world_layers[0] - camera_up_m, world_layers[1] - camera_up_m)
    floor_height, floor = find_layer(disparity, slope, focal_baseline, below=True, remembered=carried[0])
    ceiling_height, ceiling = find_layer(disparity, slope, focal_baseline, below=False, remembered=carried[1])
    if mode == "remembered" and world_layers is None:
        world_layers = (camera_up_m + floor_height, camera_up_m + ceiling_height)
    ceiling &= ~floor
    below = np.zeros(disparity.shape, dtype=bool)
    if floor_height is not None:
        expected = layer_disparity(slope, floor_height, focal_baseline)
        below = valid & (disparity < expected - LAYER_PX)
    objects = valid & ~floor & ~ceiling & ~below
    count, object_ids = cv2.connectedComponents((objects & ~depth_jumps(disparity)).astype(np.uint8), connectivity=4)
    sizes = np.bincount(object_ids.ravel(), minlength=count)
    object_ids[sizes[object_ids] < MIN_OBJECT_PX] = 0
    pieces = depth_pieces(disparity)

    car = labels.mask(LEFT_CAMERA, stamp)
    car_seen = car & valid
    obj, obj_cover, obj_pure = best_cover(object_ids, car_seen)
    piece, piece_cover, piece_pure = best_cover(pieces, car_seen)
    row = {
        "mode": mode,
        "time_s": round((stamp - stamps[0]) / NANOSECONDS_PER_SECOND, 2),
        "camera_above_floor_m": round(-floor_height, 2) if floor_height is not None else "",
        "floor_height_in_world_m": round(camera_up_m + floor_height, 3) if floor_height is not None else "",
        "ceiling_above_camera_m": round(ceiling_height, 2) if ceiling_height is not None else "",
        "floor_pct": round(100 * floor.sum() / valid.sum(), 1),
        "ceiling_pct": round(100 * ceiling.sum() / valid.sum(), 1),
        "below_floor_pct": round(100 * below.sum() / valid.sum(), 1),
        "car_px_with_depth": int(car_seen.sum()),
        "car_in_floor_pct": round(100 * (car_seen & floor).sum() / max(1, car_seen.sum()), 1),
        "car_in_ceiling_pct": round(100 * (car_seen & ceiling).sum() / max(1, car_seen.sum()), 1),
        "car_in_objects_pct": round(100 * (car_seen & objects).sum() / max(1, car_seen.sum()), 1),
        "car_object_covers_car_pct": round(100 * obj_cover, 1),
        "car_object_is_car_pct": round(100 * obj_pure, 1),
        "car_piece_before_covers_car_pct": round(100 * piece_cover, 1),
        "car_piece_before_is_car_pct": round(100 * piece_pure, 1),
    }
    summary.append(row)
    print(row, flush=True)

    picture = cv2.cvtColor(frame.left, cv2.COLOR_GRAY2BGR)
    depth = np.zeros_like(picture)
    depth[valid] = cv2.applyColorMap(np.clip(disparity * 255 / 20, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)[valid]
    layers = tint(tint(tint(picture, floor, (60, 200, 60)), ceiling, (220, 120, 40)), below, (200, 60, 200))
    on_floor = outline(coloured(picture, object_ids), car)
    car_object = outline(tint((picture * 0.6).astype(np.uint8), object_ids == obj, (40, 40, 230), 0.6) if obj else picture.copy(), car)
    before = outline(coloured(picture, pieces), car)
    sheet = np.vstack([
        np.hstack([panel(picture, f"1 picture, {row['time_s']:.2f} s"), panel(depth, "2 depth (near warm, far cold)"),
                   panel(layers, "3 floor green, ceiling blue, below floor pink")]),
        np.hstack([panel(on_floor, "4 objects on the floor, car outline white"),
                   panel(car_object, f"5 the car's object: {row['car_object_covers_car_pct']:.0f}% of car, {row['car_object_is_car_pct']:.0f}% car"),
                   panel(before, f"6 before, depth pieces: {row['car_piece_before_covers_car_pct']:.0f}% of car, {row['car_piece_before_is_car_pct']:.0f}% car")]),
    ])
    cv2.imwrite(str(OUT / f"floor_layer_{prefix}{row['time_s']:06.2f}s{suffix}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
write_table(OUT / f"floor_layer_summary_{prefix}{suffix}.csv" if prefix else f"floor_layer_summary{suffix}.csv", summary)
