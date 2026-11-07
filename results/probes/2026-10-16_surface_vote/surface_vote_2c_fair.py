# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin.
# Idea 2c of step A (D-29), second run: the oracle diagnostic taken before refinement, so the car candidate is fitted on car surfaces only.
# Idea 2c of step A (D-29): 2b, plus two diagnostics.
#   refine: each candidate is refitted on every surface that fits it, twice, and near-duplicates are merged before voting.
#   oracle: the true motion is set against the best car candidate, and each surface says which it clearly prefers.
#           A diagnostic only: it shows whether the pictures hold the information, not a method.
# Two questions, kept apart in a two-by-two table:
#   vote rule  - "agree": a surface votes for every motion most of its points fit (the first try);
#                "decisive": a surface votes only for the motion it fits clearly better than every other motion.
#   surfaces   - "pieces": our depth pieces; "objects": the true object shapes from VIODE's label picture.
# Per picture pair, offline, no motion carried between pairs, no IMU yet.
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases, write_table
from motion_gate.camera_motion import TrueMotion, fitted_motion, true_path
from motion_gate.labels import moving_labels, packed
from motion_gate.point_test import CUT_OFFS, GATE_CONFIDENCE, point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from ours.regions import NO_PIECE, depth_pieces
from recording import NANOSECONDS_PER_SECOND

OUT = Path("/home/ubuntu/results/probes/2026-10-16_surface_vote")
STRETCHES_S = {"crowded": (40.0, 56.0), "car_crossing": (6.0, 10.0), "calm": (20.0, 24.0)}
if len(sys.argv) > 1:
    STRETCHES_S = {name: STRETCHES_S[name] for name in sys.argv[1:]}
VOTING_POINTS = 8
CANDIDATE_POINTS = 20
AGREE_SHARE = 0.5
CAP = CUT_OFFS[GATE_CONFIDENCE]       # a point's cost is capped here, so a few strays cannot decide a surface
DECISIVE_MARGIN = CAP                 # a surface must prefer its motion by at least one capped point's worth
SAME_SHIFT_M, SAME_TURN_DEG = 0.02, 0.3   # candidates closer than this are the same motion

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
    return replace(
        motions,
        first_px=motions.first_px[chosen], second_px=motions.second_px[chosen],
        first_position_m=motions.first_position_m[chosen], second_position_m=motions.second_position_m[chosen],
        first_covariance=motions.first_covariance[chosen], second_covariance=motions.second_covariance[chosen],
        mahalanobis_squared=np.zeros(int(np.sum(chosen))),
    )


def point_costs(motions, candidate):
    turn, shift = candidate[:3, :3], candidate[:3, 3]
    gap = motions.second_position_m - (motions.first_position_m @ turn.T + shift)
    covariance = motions.second_covariance + turn @ motions.first_covariance @ turn.T
    return np.einsum("ni,ni->n", gap, np.linalg.solve(covariance, gap[..., None])[..., 0])


def difference(a, b):
    shift = np.linalg.norm(a[:3, 3] - b[:3, 3])
    turn = np.degrees(np.linalg.norm(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).as_rotvec()))
    return shift, turn


def same_motion(a, b):
    shift, turn = difference(a, b)
    return shift < SAME_SHIFT_M and turn < SAME_TURN_DEG


def object_regions(stamp_ns):
    label = cv2.imread(str(recording.label_file(LEFT_CAMERA, stamp_ns)))
    blue, green, red = (label[..., channel].astype(np.uint32) for channel in range(3))
    colours = packed(red, green, blue)
    regions = np.zeros(colours.shape, dtype=np.int32)
    next_id = 1
    for colour in np.unique(colours):
        count, parts = cv2.connectedComponents((colours == colour).astype(np.uint8), connectivity=4)
        regions[parts > 0] = parts[parts > 0] + next_id - 1
        next_id += count - 1
    return regions


REFINE_ROUNDS = 2


def oracle(tested, surface_of, on_car, voters, candidates, true_pair):
    car_candidates = [c for c in candidates if c["from_car"]]
    out = {k: 0 for k in ("still_for_truth", "still_for_car", "still_unsure", "car_for_truth", "car_for_car", "car_unsure")}
    if not car_candidates:
        return out
    car_motion = min(car_candidates, key=lambda c: point_costs(tested, c["motion"]).clip(max=CAP).sum())["motion"]
    truth_cost = np.minimum(point_costs(tested, true_pair), CAP)
    car_cost = np.minimum(point_costs(tested, car_motion), CAP)
    for s in voters:
        mine = surface_of == s
        kind = "car" if on_car[mine].mean() > 0.5 else "still"
        margin = car_cost[mine].sum() - truth_cost[mine].sum()
        side = "for_truth" if margin >= DECISIVE_MARGIN else "for_car" if margin <= -DECISIVE_MARGIN else "unsure"
        out[f"{kind}_{side}"] += 1
    return out


def vote(tested, surface_of, on_car, true_pair):
    sizes = {s: int((surface_of == s).sum()) for s in np.unique(surface_of) if s != NO_PIECE}
    voters = [s for s, size in sizes.items() if size >= VOTING_POINTS]
    candidates = []
    for s in sorted(voters, key=lambda s: -sizes[s]):
        if sizes[s] < CANDIDATE_POINTS:
            continue
        fit = fitted_motion(subset(tested, surface_of == s), np.eye(4))
        if fit is None or any(same_motion(fit[0], c["motion"]) for c in candidates):
            continue
        candidates.append({"motion": fit[0], "from_car": bool(on_car[surface_of == s].mean() > 0.5)})
    if not candidates:
        return None
    out_oracle = oracle(tested, surface_of, on_car, voters, candidates, true_pair)
    for _ in range(REFINE_ROUNDS):
        costs = np.array([np.minimum(point_costs(tested, c["motion"]), CAP) for c in candidates])
        refined = []
        for k, c in enumerate(candidates):
            backers = [s for s in voters if (costs[k, surface_of == s] < CAP).mean() > AGREE_SHARE]
            chosen = np.isin(surface_of, backers) & (costs[k] < CAP)
            fit = fitted_motion(subset(tested, chosen), c["motion"]) if chosen.sum() >= CANDIDATE_POINTS else None
            motion = fit[0] if fit is not None else c["motion"]
            if not any(same_motion(motion, r["motion"]) for r in refined):
                refined.append({"motion": motion, "from_car": c["from_car"]})
        candidates = refined
    costs = np.array([np.minimum(point_costs(tested, c["motion"]), CAP) for c in candidates])
    fits = costs < CAP
    out = {"voters": len(voters), "candidates": len(candidates), **out_oracle}
    for rule in ("agree", "decisive"):
        votes = np.zeros(len(candidates), dtype=int)
        backers = [[] for _ in candidates]
        for s in voters:
            mine = surface_of == s
            if rule == "agree":
                for k in range(len(candidates)):
                    if fits[k, mine].mean() > AGREE_SHARE:
                        votes[k] += 1
                        backers[k].append(s)
            else:
                totals = costs[:, mine].sum(axis=1)
                order = np.argsort(totals)
                best = order[0]
                margin = totals[order[1]] - totals[best] if len(order) > 1 else np.inf
                if margin >= DECISIVE_MARGIN and fits[best, mine].mean() > AGREE_SHARE:
                    votes[best] += 1
                    backers[best].append(s)
        points = fits.sum(axis=1)
        winner = max(range(len(candidates)), key=lambda k: (votes[k], points[k]))
        chosen = np.isin(surface_of, backers[winner]) & fits[winner]
        final = candidates[winner]["motion"]
        if chosen.sum() >= CANDIDATE_POINTS:
            refit = fitted_motion(subset(tested, chosen), final)
            if refit is not None:
                final = refit[0]
        shift, turn = difference(final, true_pair)
        out[f"{rule}_shift_error_cm"] = shift * 100
        out[f"{rule}_turn_error_deg"] = turn
        out[f"{rule}_from_car"] = int(candidates[winner]["from_car"])
        out[f"{rule}_votes"] = int(votes[winner])
        out[f"{rule}_runner_up_votes"] = int(np.sort(votes)[-2]) if len(votes) > 1 else 0
    return out


rows = []
for stretch, (start_s, end_s) in STRETCHES_S.items():
    chosen_stamps = [stamp for stamp in stamps if start_s <= seconds(stamp) <= end_s]
    first = stereo_frame(rig, recording, chosen_stamps[0])
    for stamp in chosen_stamps[1:]:
        second = stereo_frame(rig, recording, stamp)
        true_pair = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        motions = point_motions(rig, detector, truth.pair_motion(first.stamp_ns, second.stamp_ns), first, second)
        tested = subset(motions, motions.tested)
        pixel = tuple(np.rint(tested.second_px[:, ::-1]).astype(int).T)
        on_car = labels.mask(LEFT_CAMERA, second.stamp_ns)[pixel]
        base = {"stretch": stretch, "time_s": round(seconds(second.stamp_ns), 2), "tested": len(on_car),
                "on_car_pct": round(float(on_car.mean() * 100), 1) if len(on_car) else 0.0}
        for surfaces, surface_image in (("pieces", depth_pieces(second.disparity_px)), ("objects", object_regions(second.stamp_ns))):
            result = vote(tested, surface_image[pixel], on_car, true_pair)
            if result is not None:
                rows.append({**base, "surfaces": surfaces, **result})
        first = second
    print(f"{stretch} done", flush=True)

write_table(OUT / "pairs_2c_fair.csv", rows)
summary = []
for stretch in STRETCHES_S:
    for surfaces in ("pieces", "objects"):
        for label, keep in (("all pairs", lambda r: True), ("most points on cars", lambda r: r["on_car_pct"] > 50)):
            group = [r for r in rows if r["stretch"] == stretch and r["surfaces"] == surfaces and keep(r)]
            if not group:
                continue
            line = {"stretch": stretch, "surfaces": surfaces, "pairs": label, "count": len(group)}
            for rule in ("agree", "decisive"):
                errors = np.array([r[f"{rule}_shift_error_cm"] for r in group])
                line[f"{rule}: median cm"] = f"{np.median(errors):.2f}"
                line[f"{rule}: within 2 cm"] = f"{(errors <= 2).mean() * 100:.0f}%"
                line[f"{rule}: from a car"] = f"{np.mean([r[f'{rule}_from_car'] for r in group]) * 100:.0f}%"
            summary.append(line)
write_table(OUT / "summary_2c_fair.csv", summary)
for line in summary:
    print(line)
