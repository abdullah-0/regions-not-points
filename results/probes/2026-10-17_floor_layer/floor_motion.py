# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin, with variant names as arguments.
# D-31 step (b): our own motion, refreshed from the floor and ceiling layers, on one flight (parking lot mid).
#   The layers are found once, in the first picture where they show, with up taken from the gravity our own motion
#   measures at rest. From then on they are planes carried with our own motion (the fitted motion when a refresh is
#   taken, the IMU guess otherwise), and corrected in each picture only from pixels within LAYER_PX of where they are
#   expected (gain LAYER_GAIN), so they can never jump to another layer (the false floor of step (a) at 43.99 s).
# Variants (no calm check in either; the refresh's own check is kept):
#   floor_still  fit on the layer corners that our test calls still against the IMU guess (fitted_motion as built)
#   floor_all    fit on every layer corner, then drop the ones that disagree with the motion the layers give
#                (a shadow moves against the floor and is dropped; a drifted guess does not throw the floor out)
#   trust        floor_still, plus fix B of step (c) for F-13: when the fit on layer corners disagrees with the prediction
#                beyond the refresh's check, the prediction's speed uncertainty is widened back to its starting value and
#                the fit is taken, instead of refused (trust the floor over the prediction)
#   trust_near   trust, plus fix A for F-14: a floor corner counts only when its own height above the floor is within
#                BAND_M and the uncertainty of that height is at most SHARP_M (depth sharp enough to tell a bumper from
#                the floor); ceiling corners as before
#   current      the old refresh as built on 2026-10-14, for comparison: every tested corner called still, calm check,
#                the refresh's own check, no layers (the layers are still carried for the diagnostics)
#   layered      trust_near where the layers give a fit; where they do not (open sky, a road too far for sharp depth),
#                the old refresh for that pair, without fix B (F-16)
# The same pair table and summary as surface_memory.py, so the numbers compare with History and history_split.
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases, write_table
from motion_gate.camera_motion import (
    FIT_CONFIDENCE, SPEED_SIGMA_START_M_S, ImuMotion, TrueMotion, fitted_motion, imu_rows, is_calm, preintegrated, shift_jacobian,
    true_path,
)
from motion_gate.labels import moving_labels
from motion_gate.point_test import CUT_OFFS, GATE_CONFIDENCE, point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from recording import NANOSECONDS_PER_SECOND

OUT = Path("/home/ubuntu/results/probes/2026-10-17_floor_layer")
FLIGHT = "viode_parking_lot_mid"
MIN_DISPARITY_PX = 0.5
NEAR_M = 8.0
LAYER_BIN_M = 0.05
LAYER_PX = 1.0
LAYER_GAIN = 0.3
MIN_LAYER_PX = 500
BAND_M = 0.10
SHARP_M = 0.05
UP_WORLD = np.array([0.0, 0.0, -1.0])
FLOOR_WORLD_M = 0.06  # parking lot, measured in step (a) with the true pose; diagnostic only
CAP = CUT_OFFS[FIT_CONFIDENCE]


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


class Layers:
    """Floor and ceiling as planes up . P = height in the current camera; up is shared."""

    def __init__(self, rig):
        self.focal_baseline = rig.focal_x_px * rig.baseline_m
        self.up = None
        self.heights = {"floor": None, "ceiling": None}
        self.ray_x, self.ray_y = None, None
        self.rig = rig

    def rays(self, shape):
        if self.ray_x is None:
            rows, columns = np.indices(shape)
            self.ray_x = (columns - self.rig.centre_x_px) / self.rig.focal_x_px
            self.ray_y = (rows - self.rig.centre_y_px) / self.rig.focal_y_px
        return self.ray_x, self.ray_y

    def slope(self, up, shape):
        ray_x, ray_y = self.rays(shape)
        return up[0] * ray_x + up[1] * ray_y + up[2]

    def expected_disparity(self, slope, height):
        with np.errstate(divide="ignore", invalid="ignore"):
            disparity = self.focal_baseline * slope / height
        return np.where(disparity > 0, disparity, np.nan)

    def search(self, disparity, up):
        valid = disparity > MIN_DISPARITY_PX
        slope = self.slope(up, disparity.shape)
        heights = np.full(disparity.shape, np.nan)
        heights[valid] = self.focal_baseline / disparity[valid] * slope[valid]
        near = valid & (disparity > self.focal_baseline / NEAR_M)
        for name, below in (("floor", True), ("ceiling", False)):
            if self.heights[name] is None:
                self.heights[name] = strongest_layer(heights[near], below)
        if self.heights["floor"] is not None or self.heights["ceiling"] is not None:
            self.up = up
        self.correct(disparity)

    def carried(self, first_to_second):
        turn, shift = first_to_second[:3, :3], first_to_second[:3, 3]
        up = turn @ self.up
        return up, {name: (h + up @ shift if h is not None else None) for name, h in self.heights.items()}

    def carry(self, first_to_second):
        self.up, self.heights = self.carried(first_to_second)

    def masks(self, disparity, up=None, heights=None):
        up = self.up if up is None else up
        heights = self.heights if heights is None else heights
        valid = disparity > MIN_DISPARITY_PX
        slope = self.slope(up, disparity.shape)
        masks = {}
        for name, height in heights.items():
            if height is None:
                masks[name] = np.zeros(disparity.shape, dtype=bool)
            else:
                masks[name] = valid & (np.abs(disparity - self.expected_disparity(slope, height)) <= LAYER_PX)
        masks["ceiling"] &= ~masks["floor"]
        return masks

    def correct(self, disparity):
        if self.up is None:
            return
        valid = disparity > MIN_DISPARITY_PX
        slope = self.slope(self.up, disparity.shape)
        near = valid & (disparity > self.focal_baseline / NEAR_M)
        for name, mask in self.masks(disparity).items():
            seen = mask & near
            if seen.sum() >= MIN_LAYER_PX:
                measured = float(np.median(self.focal_baseline / disparity[seen] * slope[seen]))
                self.heights[name] += LAYER_GAIN * (measured - self.heights[name])


class FloorMotion(ImuMotion):
    trust_layers = False
    widened = False

    def up_in_camera(self):
        # gravity is kept in the body frame of the state's time: the first picture of the pair before after_fit, the second after
        gravity = self.speed_and_gravity[3:]
        return self.body_in_camera[:3, :3] @ (-gravity / np.linalg.norm(gravity))

    def innovation_score(self, moved, fused, fused_covariance):
        second_in_first = self.second_in_first_body(fused)
        to_first_body = second_in_first[:3, :3] @ self.camera_in_body[:3, :3]
        measured_shift_covariance = to_first_body @ fused_covariance[3:, 3:] @ to_first_body.T
        jacobian = shift_jacobian(moved.duration_s)
        innovation = second_in_first[:3, 3] - (jacobian @ self.speed_and_gravity + moved.shift_m)
        innovation_covariance = jacobian @ self.state_covariance @ jacobian.T + measured_shift_covariance
        return innovation @ np.linalg.solve(innovation_covariance, innovation)

    def refresh_speed(self, moved, fused, fused_covariance):
        if self.trust_layers and self.innovation_score(moved, fused, fused_covariance) > CAP:
            self.state_covariance[:3, :] = 0.0
            self.state_covariance[:, :3] = 0.0
            self.state_covariance[:3, :3] = SPEED_SIGMA_START_M_S**2 * np.eye(3)
            self.widened = True
        return super().refresh_speed(moved, fused, fused_covariance)

    def after_fit(self, fit):
        self.widened = False
        end_s, moved, guess = self.pending
        self.refreshed = fit is not None and self.refresh(moved, guess, *fit)
        if self.refreshed:
            moved = preintegrated(self.rows, self.state_s, end_s, self.gyro_bias)
        self.advance(moved)
        self.state_s = end_s


def subset(motions, chosen):
    return replace(
        motions,
        first_px=motions.first_px[chosen], second_px=motions.second_px[chosen],
        first_position_m=motions.first_position_m[chosen], second_position_m=motions.second_position_m[chosen],
        first_covariance=motions.first_covariance[chosen], second_covariance=motions.second_covariance[chosen],
        mahalanobis_squared=motions.mahalanobis_squared[chosen],
    )


def agrees(motions, candidate):
    turn, shift = candidate[:3, :3], candidate[:3, 3]
    gap = motions.second_position_m - (motions.first_position_m @ turn.T + shift)
    covariance = motions.second_covariance + turn @ motions.first_covariance @ turn.T
    return np.einsum("ni,ni->n", gap, np.linalg.solve(covariance, gap[..., None])[..., 0]) <= CAP


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def run(variant):
    case = selected_cases(CASES, [FLIGHT])[0]
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    labels = moving_labels(recording)
    stamps = [s for s in recording.image_timestamps_ns() if truth.covers(s)]
    motion = FloorMotion(imu_rows(recording), rig.camera_in_body, stamps[0])
    stamps = [s for s in stamps if motion.covers(s) and (s - stamps[0]) / NANOSECONDS_PER_SECOND <= END_S]
    layers = Layers(rig)
    rows, car_on_layer = [], []
    first = stereo_frame(rig, recording, stamps[0])
    layers.search(first.disparity_px, motion.up_in_camera())
    print(f"{FLIGHT} {variant}: layers found at the start: floor {layers.heights['floor']}, ceiling {layers.heights['ceiling']}", flush=True)
    # the floor's true height for the diagnostic: measured in step (a) for the parking lot, else taken from the start
    floor_world = FLOOR_WORLD_M if "parking_lot" in FLIGHT else None
    if floor_world is None and layers.heights["floor"] is not None:
        floor_world = layers.heights["floor"] + float(truth.camera_pose(stamps[0])[:3, 3] @ UP_WORLD)
    for stamp in stamps[1:]:
        second = stereo_frame(rig, recording, stamp)
        pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
        guess = pair.first_to_second
        motions = point_motions(rig, detector, pair, first, second)
        time_s = (second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND

        if layers.up is None:
            masks = {"floor": np.zeros(second.disparity_px.shape, dtype=bool)}
            masks["ceiling"] = masks["floor"]
        else:
            masks = layers.masks(second.disparity_px, *layers.carried(guess))
        on_layer = np.zeros(len(motions.first_px), dtype=bool)
        columns, rows_px = np.rint(motions.second_px).astype(int).T
        if motions.tested.any():
            on_layer = motions.tested & (masks["floor"] | masks["ceiling"])[rows_px, columns]
        predicted_up, predicted_heights = layers.carried(guess) if layers.up is not None else (None, None)
        on_floor = on_layer & masks["floor"][rows_px, columns]
        floor_corners = int(on_floor.sum())
        if variant in ("trust_near", "layered") and floor_corners:
            above = motions.second_position_m[on_floor] @ predicted_up - predicted_heights["floor"]
            spread = np.sqrt(np.einsum("i,nij,j->n", predicted_up, motions.second_covariance[on_floor], predicted_up))
            on_layer[np.flatnonzero(on_floor)[(np.abs(above) > BAND_M) | (spread > SHARP_M)]] = False
        sharp_floor_corners = int((on_layer & on_floor).sum())
        chosen = subset(motions, on_layer)
        source = "layers"
        if variant == "current":
            source = "all"
            used = motions.tested & ~motions.flagged(FIT_CONFIDENCE)
            fit = fitted_motion(motions, guess) if is_calm(motions) else None
        elif variant in ("floor_still", "trust", "trust_near", "layered"):
            used = on_layer & ~motions.flagged(FIT_CONFIDENCE)
            fit = fitted_motion(chosen, guess) if on_layer.sum() else None
            if fit is None and variant == "layered":
                source = "all"
                used = motions.tested & ~motions.flagged(FIT_CONFIDENCE)
                fit = fitted_motion(motions, guess) if is_calm(motions) else None
        else:
            used = on_layer
            fit = fitted_motion(replace(chosen, mahalanobis_squared=np.zeros(int(on_layer.sum()))), guess) if on_layer.sum() else None
        motion.trust_layers = variant in ("trust", "trust_near") or (variant == "layered" and source == "layers")
        motion.after_fit(fit)

        if layers.up is None:
            layers.search(second.disparity_px, motion.up_in_camera())
        else:
            # up turns with the IMU (gyro) turn, which is steadier pair to pair than a fitted turn; heights move with the fitted shift
            carry_with = guess.copy()
            if motion.refreshed:
                carry_with[:3, 3] = fit[0][:3, 3]
            layers.carry(carry_with)
            layers.correct(second.disparity_px)

        car = labels.mask(LEFT_CAMERA, second.stamp_ns)
        columns, rows_px = np.rint(motions.second_px).astype(int).T
        on_car = car[rows_px, columns]
        calls = motions.flagged(GATE_CONFIDENCE)
        true_pair = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        kept = np.zeros(len(on_car), dtype=bool)
        if fit is not None and source == "layers":
            kept[on_layer] = agrees(chosen, fit[0]) & (used[on_layer])
        for k in np.flatnonzero(used & on_car & on_layer if source == "layers" else np.zeros(len(on_car), dtype=bool)):
            point = motions.second_position_m[k]
            row_px, column_px = rows_px[k], columns[k]
            layer = "floor" if masks["floor"][row_px, column_px] else "ceiling"
            car_on_layer.append({"variant": variant, "time_s": round(time_s, 2), "layer": layer,
                                 "depth_m": round(float(point[2]), 2), "row_px": int(row_px),
                                 "above_layer_m": round(float(predicted_up @ point - predicted_heights[layer]), 3),
                                 "kept": int(kept[k])})
        true_pose = truth.camera_pose(second.stamp_ns)
        true_up = true_pose[:3, :3].T @ UP_WORLD
        true_floor = floor_world - float(true_pose[:3, 3] @ UP_WORLD) if floor_world is not None else np.nan
        rows.append({
            "variant": variant,
            "time_s": round(time_s, 2),
            "own_shift_error_cm": round(float(np.linalg.norm(guess[:3, 3] - true_pair[:3, 3]) * 100), 2),
            "fit_shift_error_cm": round(float(np.linalg.norm(fit[0][:3, 3] - true_pair[:3, 3]) * 100), 2) if fit is not None else "",
            "car_tested": int((motions.tested & on_car).sum()),
            "car_caught": int((calls & on_car).sum()),
            "still_tested": int((motions.tested & ~on_car).sum()),
            "still_flagged": int((calls & ~on_car).sum()),
            "refreshed": int(motion.refreshed),
            "widened": int(motion.widened),
            "floor_corners": floor_corners,
            "floor_corners_kept": sharp_floor_corners,
            "fit_tried": int(fit is not None),
            "fit_source": source if fit is not None else "",
            "used_points": int(used.sum()),
            "used_on_car": int((used & on_car).sum()),
            "kept_points": int(kept.sum()),
            "kept_on_car": int((kept & on_car).sum()),
            "floor_px_pct": round(float(masks["floor"].mean() * 100), 1),
            "ceiling_px_pct": round(float(masks["ceiling"].mean() * 100), 1),
            "floor_height_m": round(layers.heights["floor"], 3) if layers.heights["floor"] is not None else "",
            "floor_height_error_cm": round((layers.heights["floor"] - true_floor) * 100, 1) if layers.heights["floor"] is not None else "",
            "up_error_deg": round(angle_deg(layers.up, true_up), 2) if layers.up is not None else "",
            "gravity_up_error_deg": round(angle_deg(motion.up_in_camera(), true_up), 2),
        })
        first = second
    return rows, car_on_layer


arguments = sys.argv[1:]
if arguments and arguments[0].startswith("viode_"):
    FLIGHT = arguments.pop(0)
END_S =float(arguments.pop(0)) if arguments and arguments[0].replace(".", "").isdigit() else float("inf")
variants = arguments or ["floor_still", "floor_all"]
if END_S != float("inf"):
    OUT = OUT / "short_checks"
    OUT.mkdir(exist_ok=True)
windows = [("whole flight", 0.0, float("inf"))] + [(f"{a} to {a + 10}", float(a), a + 10.0) for a in range(0, 60, 10)]
all_rows, summary, all_car_on_layer = [], [], []
for variant in variants:
    rows, car_on_layer = run(variant)
    all_rows += rows
    all_car_on_layer += car_on_layer
    crowded = [r for r in rows if r["car_tested"] > r["still_tested"]]
    for name, start, end in windows + [("crowded pairs", None, None)]:
        window = crowded if start is None else [r for r in rows if start < r["time_s"] <= end]
        if not window:
            continue
        errors = np.array([r["own_shift_error_cm"] for r in window])
        car_tested = sum(r["car_tested"] for r in window)
        floor_errors = [abs(r["floor_height_error_cm"]) for r in window if r["floor_height_error_cm"] != ""]
        summary.append({
            "variant": variant,
            "flight": FLIGHT,
            "window_s": name,
            "pairs": len(window),
            "own_error_median_cm": f"{np.median(errors):.2f}",
            "own_error_worst5_cm": f"{np.percentile(errors, 95):.2f}",
            "car_points_caught_pct": f"{sum(r['car_caught'] for r in window) / car_tested * 100:.1f}" if car_tested else "",
            "still_points_flagged_pct": f"{sum(r['still_flagged'] for r in window) / max(1, sum(r['still_tested'] for r in window)) * 100:.1f}",
            "refreshed_pct": f"{np.mean([r['refreshed'] for r in window]) * 100:.0f}",
            "fit_tried_pct": f"{np.mean([r['fit_tried'] for r in window]) * 100:.0f}",
            "widened_pct": f"{np.mean([r['widened'] for r in window]) * 100:.1f}",
            "fit_from_layers_pct": f"{np.mean([r['fit_source'] == 'layers' for r in window]) * 100:.0f}",
            "refresh_points_on_car_pct": f"{sum(r['used_on_car'] for r in window) / max(1, sum(r['used_points'] for r in window)) * 100:.1f}",
            "kept_points_on_car_pct": f"{sum(r['kept_on_car'] for r in window) / max(1, sum(r['kept_points'] for r in window)) * 100:.1f}",
            "floor_height_error_median_cm": f"{np.median(floor_errors):.1f}" if floor_errors else "",
            "up_error_median_deg": f"{np.median([r['up_error_deg'] for r in window if r['up_error_deg'] != '']):.2f}",
        })
    print(f"{variant} done", flush=True)
    tag = "_".join([FLIGHT] + variants)
    write_table(OUT / f"floor_motion_pairs_{tag}.csv", all_rows)
    write_table(OUT / f"floor_motion_summary_{tag}.csv", summary)
    if all_car_on_layer:
        write_table(OUT / f"floor_motion_car_on_layer_{tag}.csv", all_car_on_layer)
for line in summary:
    print(line)
