# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin, with variant names as arguments.
# Idea 2 with memory, step A of D-29: our method's own motion, refreshed only from surfaces that have a still history.
#   Surfaces are depth pieces, tracked from picture to picture: a piece takes the identity of the surface most of its
#   corners came from (at least MIN_LINK corners), or a new one.
#   Each surface keeps a history: a pair where most of its tested points are called moving is a moving pair.
#   MOVING_PAIRS such pairs mark it moving for good. It is known still after STILL_AGE pairs with no moving mark.
# Variants:
#   current        the own motion as built on 2026-10-14 (refresh from every point when the picture looks calm)
#   history        refresh from the points of known-still surfaces only
#   not_moving     refresh from every surface not marked moving (added 2026-10-16, second run)
#   history_marked history, plus marked corners (third run): every corner on a surface marked moving is marked; a corner
#                  found within MARK_PX of where a marked corner landed in the picture before keeps the mark, so the
#                  mark follows the car's corners after its piece merges into a still one. Marked corners never refresh.
#   history_vote   the same as history, but each known-still surface proposes a motion, the IMU prediction is one more candidate,
#                  surfaces vote decisively (never for their own candidate), the winner is refitted on its backers
#   history_split  history, with mixed pieces split as our region method does (added 2026-10-17, for F-11): each tested point
#                  takes the call of its NEIGHBOURS nearest tested points in the piece; a piece whose moving and still points
#                  both number at least MIN_JUDGE becomes two parts, every pixel and corner going to the part of its nearest
#                  tested point. If both parts claim the same surface, the part whose kind matches its history keeps it.
# Run picture pair by picture pair from the start of parking lot mid to END_S, as a drone in flight would.
# Census (added 2026-10-17, for F-11): every surface in view in every pair, with its history, written to memory_census_*.csv.
#   Output only; no variant changes.
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases, write_table
from motion_gate.camera_motion import CALM_FLAGGED_SHARE, FIT_CONFIDENCE, MIN_FIT_POINTS, ImuMotion, TrueMotion, fitted_motion, imu_rows, preintegrated, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import CUT_OFFS, GATE_CONFIDENCE, point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from ours.regions import NO_PIECE, depth_pieces, nearest_call, neighbour_calls, piece_at
from recording import NANOSECONDS_PER_SECOND

OUT = Path("/home/ubuntu/results/probes/2026-10-16_surface_vote")
END_S = 56.0
FLIGHT = "viode_parking_lot_mid"
WINDOWS_S = [(0.0, 40.0), (40.0, 46.0), (46.0, 52.0), (52.0, 56.0)]
MIN_LINK = 3
MIN_JUDGE = 8
MOVING_PAIRS = 2
STILL_AGE = 5
VOTING_POINTS = 8
CANDIDATE_POINTS = 20
CAP = CUT_OFFS[GATE_CONFIDENCE]
SAME_SHIFT_M, SAME_TURN_DEG = 0.02, 0.3
MARK_PX = 3.0


@dataclass
class History:
    age: int = 0
    moving_pairs: int = 0
    born_s: float = 0.0

    @property
    def moving(self):
        return self.moving_pairs >= MOVING_PAIRS

    @property
    def known_still(self):
        return self.age >= STILL_AGE and self.moving_pairs == 0


class SurfaceTracker:
    def __init__(self, split=False):
        self.split = split
        self.previous_ids = None
        self.next_id = 1
        self.histories = {}
        self.pieces_split = 0

    def update(self, motions, pieces, time_s):
        calls = motions.flagged(GATE_CONFIDENCE)
        piece_of_point = piece_at(pieces, motions.second_px)
        if self.previous_ids is None:
            came_from = np.zeros(len(piece_of_point), dtype=int)
        else:
            columns, rows = np.rint(motions.first_px).astype(int).T
            came_from = self.previous_ids[rows, columns]
        ids = np.zeros(pieces.shape, dtype=int)
        id_of_point = np.zeros(len(piece_of_point), dtype=int)
        voted = self.neighbour_votes(motions, piece_of_point, calls) if self.split else None
        self.pieces_split = 0
        for piece in np.unique(piece_of_point):
            if piece == NO_PIECE:
                continue
            mine = piece_of_point == piece
            rows, columns = np.nonzero(pieces == piece)
            parts = (self.split and self.split_piece(motions, mine, rows, columns, voted)) or [(mine, rows, columns)]
            claims = [self.claim(came_from[points]) for points, _, _ in parts]
            if len(parts) == 2:
                self.pieces_split += 1
                if claims[0] is not None and claims[0] == claims[1]:
                    # parts[0] is the moving part: it keeps the surface only if the surface is marked moving
                    history = self.histories.get(claims[0])
                    claims[1 if history is not None and history.moving else 0] = None
            for (points, part_rows, part_columns), surface in zip(parts, claims):
                if surface is None:
                    surface = self.next_id
                    self.next_id += 1
                ids[part_rows, part_columns] = surface
                id_of_point[points] = surface
        for surface in np.unique(id_of_point[id_of_point > 0]):
            judged = motions.tested & (id_of_point == surface)
            history = self.histories.setdefault(surface, History(born_s=time_s))
            if judged.sum() >= MIN_JUDGE:
                history.age += 1
                if calls[judged].mean() > 0.5:
                    history.moving_pairs += 1
        self.previous_ids = ids
        return id_of_point

    @staticmethod
    def claim(came_from):
        linked = came_from[came_from > 0]
        return Counter(linked.tolist()).most_common(1)[0][0] if len(linked) >= MIN_LINK else None

    @staticmethod
    def neighbour_votes(motions, piece_of_point, calls):
        voted = np.zeros(len(calls), dtype=bool)
        usable = motions.tested & (piece_of_point != NO_PIECE)
        if usable.any():
            voted[usable] = neighbour_calls(motions.second_px[usable], piece_of_point[usable], calls[usable])
        return voted

    @staticmethod
    def split_piece(motions, mine, rows, columns, voted):
        anchors = mine & motions.tested
        if min((anchors & voted).sum(), (anchors & ~voted).sum()) < MIN_JUDGE:
            return None
        anchor_px, anchor_calls = motions.second_px[anchors], voted[anchors]
        pixel_moving = nearest_call(np.column_stack([columns, rows]), anchor_px, anchor_calls)
        point_moving = np.zeros(len(mine), dtype=bool)
        point_moving[mine] = nearest_call(motions.second_px[mine], anchor_px, anchor_calls)
        return [(mine & point_moving, rows[pixel_moving], columns[pixel_moving]),
                (mine & ~point_moving, rows[~pixel_moving], columns[~pixel_moving])]

    def known_still(self, surface):
        return surface in self.histories and self.histories[surface].known_still

    def marked_moving(self, surface):
        return surface in self.histories and self.histories[surface].moving


def subset(motions, chosen):
    return replace(
        motions,
        first_px=motions.first_px[chosen], second_px=motions.second_px[chosen],
        first_position_m=motions.first_position_m[chosen], second_position_m=motions.second_position_m[chosen],
        first_covariance=motions.first_covariance[chosen], second_covariance=motions.second_covariance[chosen],
        mahalanobis_squared=motions.mahalanobis_squared[chosen],
    )


def point_costs(motions, candidate):
    turn, shift = candidate[:3, :3], candidate[:3, 3]
    gap = motions.second_position_m - (motions.first_position_m @ turn.T + shift)
    covariance = motions.second_covariance + turn @ motions.first_covariance @ turn.T
    return np.minimum(np.einsum("ni,ni->n", gap, np.linalg.solve(covariance, gap[..., None])[..., 0]), CAP)


def same_motion(a, b):
    shift = np.linalg.norm(a[:3, 3] - b[:3, 3])
    turn = np.degrees(np.linalg.norm(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).as_rotvec()))
    return shift < SAME_SHIFT_M and turn < SAME_TURN_DEG


def calm_fit(motions, guess):
    tested = motions.tested.sum()
    if tested < MIN_FIT_POINTS or motions.flagged(FIT_CONFIDENCE).sum() > CALM_FLAGGED_SHARE * tested:
        return None
    return fitted_motion(motions, guess)


def voted_fit(motions, surface_of, still_surfaces, guess):
    tested = subset(motions, motions.tested)
    surface_of = surface_of[motions.tested]
    voters = [s for s in still_surfaces if (surface_of == s).sum() >= VOTING_POINTS]
    candidates = [{"motion": guess, "source": None}]
    for s in voters:
        if (surface_of == s).sum() < CANDIDATE_POINTS:
            continue
        own = replace(subset(tested, surface_of == s), mahalanobis_squared=np.zeros(int((surface_of == s).sum())))
        fit = fitted_motion(own, guess)
        if fit is not None and not any(same_motion(fit[0], c["motion"]) for c in candidates):
            candidates.append({"motion": fit[0], "source": s})
    if not voters:
        return None
    costs = np.array([point_costs(tested, c["motion"]) for c in candidates])
    votes, backers = np.zeros(len(candidates), dtype=int), [[] for _ in candidates]
    for s in voters:
        mine = surface_of == s
        allowed = [k for k, c in enumerate(candidates) if c["source"] != s]
        totals = sorted((costs[k, mine].sum(), k) for k in allowed)
        if len(totals) == 1 or totals[1][0] - totals[0][0] >= CAP:
            best = totals[0][1]
            if (costs[best, mine] < CAP).mean() > 0.5:
                votes[best] += 1
                backers[best].append(s)
    winner = int(np.argmax(votes))
    if votes[winner] == 0:
        return None
    chosen = np.isin(surface_of, backers[winner]) & (costs[winner] < CAP)
    if chosen.sum() < MIN_FIT_POINTS:
        return None
    return fitted_motion(replace(subset(tested, chosen), mahalanobis_squared=np.zeros(int(chosen.sum()))), candidates[winner]["motion"])


class SurfaceMotion(ImuMotion):
    def after_fit(self, fit):
        end_s, moved, guess = self.pending
        self.refreshed = fit is not None and self.refresh(moved, guess, *fit)
        if self.refreshed:
            moved = preintegrated(self.rows, self.state_s, end_s, self.gyro_bias)
        self.advance(moved)
        self.state_s = end_s


def run(variant):
    case = selected_cases(CASES, [FLIGHT])[0]
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    detector = corner_detector(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    labels = moving_labels(recording)
    stamps = [s for s in recording.image_timestamps_ns() if truth.covers(s)]
    motion = SurfaceMotion(imu_rows(recording), rig.camera_in_body, stamps[0])
    stamps = [s for s in stamps if motion.covers(s) and (s - stamps[0]) / NANOSECONDS_PER_SECOND <= END_S]
    tracker = SurfaceTracker(split=variant == "history_split")
    rows, leaks, census = [], [], []
    marked_landings = np.empty((0, 2))
    first = stereo_frame(rig, recording, stamps[0])
    for stamp in stamps[1:]:
        second = stereo_frame(rig, recording, stamp)
        pair = motion.pair_motion(first.stamp_ns, second.stamp_ns)
        motions = point_motions(rig, detector, pair, first, second)
        time_s = (second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND
        surface_of = tracker.update(motions, depth_pieces(second.disparity_px), time_s)
        still_surfaces = [s for s in np.unique(surface_of[surface_of > 0]) if tracker.known_still(s)]
        from_still = motions.tested & np.isin(surface_of, still_surfaces)
        if variant == "current":
            used = motions.tested & ~motions.flagged(FIT_CONFIDENCE)
            fit = calm_fit(motions, pair.first_to_second)
        elif variant == "not_moving":
            moving_surfaces = [s for s in np.unique(surface_of[surface_of > 0]) if tracker.marked_moving(s)]
            from_ok = motions.tested & (surface_of > 0) & ~np.isin(surface_of, moving_surfaces)
            used = from_ok & ~motions.flagged(FIT_CONFIDENCE)
            fit = calm_fit(subset(motions, from_ok), pair.first_to_second)
        elif variant == "history_marked":
            if len(marked_landings):
                distance, _ = cKDTree(marked_landings).query(motions.first_px)
                marked = distance <= MARK_PX
            else:
                marked = np.zeros(len(motions.first_px), dtype=bool)
            moving_surfaces = [s for s in np.unique(surface_of[surface_of > 0]) if tracker.marked_moving(s)]
            marked |= np.isin(surface_of, moving_surfaces)
            marked_landings = motions.second_px[marked]
            usable = from_still & ~marked
            used = usable & ~motions.flagged(FIT_CONFIDENCE)
            fit = calm_fit(subset(motions, usable), pair.first_to_second)
        elif variant in ("history", "history_split"):
            used = from_still & ~motions.flagged(FIT_CONFIDENCE)
            fit = calm_fit(subset(motions, from_still), pair.first_to_second)
        else:
            used = from_still
            fit = voted_fit(motions, surface_of, still_surfaces, pair.first_to_second)
        motion.after_fit(fit)

        car = labels.mask(LEFT_CAMERA, second.stamp_ns)
        columns, rows_px = np.rint(motions.second_px).astype(int).T
        on_car = car[rows_px, columns]
        calls = motions.flagged(GATE_CONFIDENCE)
        true_pair = truth.first_to_second(first.stamp_ns, second.stamp_ns)
        car_surfaces = [s for s in np.unique(surface_of[on_car & (surface_of > 0)])]
        for s in np.unique(surface_of[surface_of > 0]):
            mine = motions.tested & (surface_of == s)
            h = tracker.histories[s]
            census.append({"variant": variant, "time_s": round(time_s, 2), "surface": int(s), "born_s": round(h.born_s, 2),
                           "age_pairs": h.age, "moving_pairs": h.moving_pairs, "tested": int(mine.sum()),
                           "tested_on_car": int((mine & on_car).sum()), "called_moving": int((calls & mine).sum()),
                           "own_shift_error_cm": round(float(np.linalg.norm(pair.first_to_second[:3, 3] - true_pair[:3, 3]) * 100), 2)})
        if fit is not None and 40.0 < time_s <= END_S:
            for s in np.unique(surface_of[used & on_car]):
                mine = motions.tested & (surface_of == s)
                h = tracker.histories.get(s, History())
                leaks.append({"variant": variant, "time_s": round(time_s, 2), "surface": int(s), "born_s": round(h.born_s, 2),
                              "age_pairs": h.age, "moving_pairs": h.moving_pairs, "tested": int(mine.sum()),
                              "car_share_pct": round(float(on_car[mine].mean() * 100), 1),
                              "used_on_car": int((used & on_car & (surface_of == s)).sum()), "refreshed": int(motion.refreshed)})
        rows.append({
            "variant": variant,
            "time_s": round((second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND, 2),
            "own_shift_error_cm": round(float(np.linalg.norm(pair.first_to_second[:3, 3] - true_pair[:3, 3]) * 100), 2),
            "car_tested": int((motions.tested & on_car).sum()),
            "car_caught": int((calls & on_car).sum()),
            "still_tested": int((motions.tested & ~on_car).sum()),
            "still_flagged": int((calls & ~on_car).sum()),
            "refreshed": int(motion.refreshed),
            "fit_tried": int(fit is not None),
            "used_points": int(used.sum()),
            "used_on_car": int((used & on_car).sum()),
            "known_still_surfaces": len(still_surfaces),
            "car_surfaces_marked_moving": sum(tracker.histories[s].moving for s in car_surfaces if s in tracker.histories),
            "car_surfaces": len(car_surfaces),
            "marked_points": int(len(marked_landings)) if variant == "history_marked" else 0,
            "marked_on_car": int((np.isin(np.arange(len(on_car)), np.flatnonzero(marked)) & on_car).sum()) if variant == "history_marked" else 0,
            "pieces_split": tracker.pieces_split,
        })
        first = second
    return rows, leaks, census


arguments = sys.argv[1:]
if arguments and arguments[0].startswith("viode_"):
    FLIGHT, END_S = arguments[0], float("inf")
    arguments = arguments[1:]
    WINDOWS_S = [("whole flight", 0.0, END_S)] + [(f"{a:.0f} to {a + 10:.0f}", a, a + 10.0) for a in range(0, 60, 10)]
else:
    WINDOWS_S = [(f"{a:.0f} to {b:.0f}", a, b) for a, b in WINDOWS_S]
variants = arguments or ["current", "history", "history_vote"]
all_rows, summary, all_leaks, all_census = [], [], [], []
for variant in variants:
    rows, leaks, census = run(variant)
    all_rows += rows
    all_leaks += leaks
    all_census += census
    crowded = [r for r in rows if r["car_tested"] > r["still_tested"]]
    for name, start, end in WINDOWS_S + [("crowded pairs", None, None)]:
        window = crowded if start is None else [r for r in rows if start < r["time_s"] <= end]
        if not window:
            continue
        errors = np.array([r["own_shift_error_cm"] for r in window])
        car_tested = sum(r["car_tested"] for r in window)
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
            "refresh_points_on_car_pct": f"{sum(r['used_on_car'] for r in window) / max(1, sum(r['used_points'] for r in window)) * 100:.1f}",
        })
    print(f"{variant} done", flush=True)
    tag = "_".join(([FLIGHT] if END_S == float("inf") else []) + variants)
    write_table(OUT / f"memory_pairs_{tag}.csv", all_rows)
    write_table(OUT / f"memory_summary_{tag}.csv", summary)
    if all_leaks:
        write_table(OUT / f"memory_leaks_{tag}.csv", all_leaks)
    write_table(OUT / f"memory_census_{tag}.csv", all_census)
for line in summary:
    print(line)
