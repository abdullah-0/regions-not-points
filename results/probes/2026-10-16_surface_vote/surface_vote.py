# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin.
# Idea 2 of step A (D-29): when a car fills the view, does "the motion most separate surfaces agree on" find the
# drone's own motion, where "the motion most points agree on" finds the car's?
# For each picture pair: cut the newer picture into depth pieces (our surfaces), fit one candidate motion per surface
# from that surface's points alone, then score every candidate by the surfaces that agree with it and by the points
# that agree with it. Both winners are compared with the true motion. No motion estimate is carried between pairs.
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases, write_table
from motion_gate.camera_motion import TrueMotion, fitted_motion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import CUT_OFFS, GATE_CONFIDENCE, point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from ours.regions import NO_PIECE, depth_pieces, piece_at
from recording import NANOSECONDS_PER_SECOND

OUT = Path("/home/ubuntu/results/probes/2026-10-16_surface_vote")
STRETCHES_S = {"crowded": (40.0, 56.0), "car_crossing": (6.0, 10.0), "calm": (20.0, 24.0)}
if len(sys.argv) > 1:
    STRETCHES_S = {name: STRETCHES_S[name] for name in sys.argv[1:]}
VOTING_POINTS = 8      # a surface needs this many tested points to vote
CANDIDATE_POINTS = 20  # and this many to propose a motion of its own (the refresh's own minimum)
AGREE_SHARE = 0.5      # a surface agrees with a motion when more than half its points fit it

case = selected_cases(CASES, ["viode_parking_lot_mid"])[0]
recording = case.recording
rig = stereo_rig(case.settings_file)
detector = corner_detector(case.settings_file)
truth = TrueMotion(true_path(recording), rig.camera_in_body)
labels = moving_labels(recording)
stamps = [stamp for stamp in recording.image_timestamps_ns() if truth.covers(stamp)]


def seconds(stamp_ns):
    return (stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND


def subset(motions, chosen):
    picked = replace(
        motions,
        first_px=motions.first_px[chosen],
        second_px=motions.second_px[chosen],
        first_position_m=motions.first_position_m[chosen],
        second_position_m=motions.second_position_m[chosen],
        first_covariance=motions.first_covariance[chosen],
        second_covariance=motions.second_covariance[chosen],
        mahalanobis_squared=np.zeros(chosen.sum()),
    )
    return picked


def fits(motions, candidate):
    turn, shift = candidate[:3, :3], candidate[:3, 3]
    gap = motions.second_position_m - (motions.first_position_m @ turn.T + shift)
    covariance = motions.second_covariance + turn @ motions.first_covariance @ turn.T
    return np.einsum("ni,ni->n", gap, np.linalg.solve(covariance, gap[..., None])[..., 0]) <= CUT_OFFS[GATE_CONFIDENCE]


def error(candidate, true_pair):
    shift_cm = np.linalg.norm(candidate[:3, 3] - true_pair[:3, 3]) * 100
    turn_deg = np.degrees(np.linalg.norm(Rotation.from_matrix(candidate[:3, :3] @ true_pair[:3, :3].T).as_rotvec()))
    return shift_cm, turn_deg


rows = []
for stretch, (start_s, end_s) in STRETCHES_S.items():
    chosen_stamps = [stamp for stamp in stamps if start_s <= seconds(stamp) <= end_s]
    first = stereo_frame(rig, recording, chosen_stamps[0])
    for stamp in chosen_stamps[1:]:
        second = stereo_frame(rig, recording, stamp)
        true_pair = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        motions = point_motions(rig, detector, truth.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
        tested = subset(motions, motions.tested)
        pieces = depth_pieces(second.disparity_px)
        piece_of = piece_at(pieces, tested.second_px)
        car = labels.mask(LEFT_CAMERA, second.stamp_ns)
        on_car = car[tuple(np.rint(tested.second_px[:, ::-1]).astype(int).T)]
        sizes = {piece: int((piece_of == piece).sum()) for piece in np.unique(piece_of) if piece != NO_PIECE}
        voters = [piece for piece, size in sizes.items() if size >= VOTING_POINTS]

        candidates = []
        for piece in voters:
            if sizes[piece] < CANDIDATE_POINTS:
                continue
            fit = fitted_motion(subset(tested, piece_of == piece), np.eye(4))
            if fit is None:
                continue
            agree = fits(tested, fit[0])
            surfaces = sum(agree[piece_of == voter].mean() > AGREE_SHARE for voter in voters)
            source_on_car = on_car[piece_of == piece].mean() > 0.5
            candidates.append((surfaces, int(agree.sum()), fit[0], source_on_car))

        row = {
            "stretch": stretch,
            "time_s": f"{seconds(second.stamp_ns):.2f}",
            "car_share_pct": f"{car.mean() * 100:.1f}",
            "tested_points": len(on_car),
            "tested_on_car_pct": f"{on_car.mean() * 100:.1f}" if len(on_car) else "",
            "voting_surfaces": len(voters),
            "candidates": len(candidates),
        }
        if candidates:
            by_surfaces = max(candidates, key=lambda c: (c[0], c[1]))
            by_points = max(candidates, key=lambda c: (c[1], c[0]))
            still_candidates = [c for c in candidates if not c[3]]
            row["car_candidates"] = len(candidates) - len(still_candidates)
            row["still_candidates"] = len(still_candidates)
            if still_candidates:
                best_still = min(still_candidates, key=lambda c: error(c[2], true_pair)[0])
                row["best_still_shift_error_cm"] = f"{error(best_still[2], true_pair)[0]:.2f}"
                row["best_still_surfaces"] = best_still[0]
                row["best_still_points"] = best_still[1]
            for name, winner in (("surfaces", by_surfaces), ("points", by_points)):
                shift_cm, turn_deg = error(winner[2], true_pair)
                row[f"{name}_shift_error_cm"] = f"{shift_cm:.2f}"
                row[f"{name}_turn_error_deg"] = f"{turn_deg:.3f}"
                row[f"{name}_winner_from_car"] = int(winner[3])
                row[f"{name}_winner_surfaces"] = winner[0]
                row[f"{name}_winner_points"] = winner[1]
        rows.append(row)
        first = second
    print(f"{stretch}: {sum(r['stretch'] == stretch for r in rows)} pairs", flush=True)

write_table(OUT / "pairs.csv", rows)
summary = []
for stretch in STRETCHES_S:
    group = [r for r in rows if r["stretch"] == stretch and "surfaces_shift_error_cm" in r]
    crowded = [r for r in group if float(r["tested_on_car_pct"] or 0) > 50]
    for label, pairs in (("all pairs", group), ("pairs with most tested points on cars", crowded)):
        if not pairs:
            continue
        line = {"stretch": stretch, "pairs": label, "count": len(pairs)}
        for name in ("surfaces", "points"):
            errors = np.array([float(r[f"{name}_shift_error_cm"]) for r in pairs])
            line[f"{name}: median shift error, cm"] = f"{np.median(errors):.2f}"
            line[f"{name}: worst 5%, cm"] = f"{np.percentile(errors, 95):.2f}"
            line[f"{name}: pairs within 2 cm"] = f"{(errors <= 2).mean() * 100:.0f}%"
            line[f"{name}: winner from a car surface"] = f"{np.mean([int(r[f'{name}_winner_from_car']) for r in pairs]) * 100:.0f}%"
        summary.append(line)
write_table(OUT / "summary.csv", summary)
for line in summary:
    print(line)
