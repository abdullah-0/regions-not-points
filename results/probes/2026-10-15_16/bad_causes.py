# Scratch analysis, not part of the repo. For each bad picture: what the wrongly hidden still area is made of.
import csv, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.gating import CHOSEN_HIDING
from motion_gate.labels import moving_labels
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from ours.regions import region_decision
from ours.window_test import WINDOW_PICTURES, window_motions

rows = list(csv.DictReader(open("/home/ubuntu/results/region_score/2026-10-16_064743/pictures.csv")))
rec = viode_recording("parking_lot", "mid"); st = rec.image_timestamps_ns()
rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)
by_time = {round((s - st[0]) / 1e9, 2): i for i, s in enumerate(st)}
tally = {"ours": Counter(), "ours_window": Counter()}
examples = {"ours": {}, "ours_window": {}}
for row in rows:
    t = float(row["time_s"])
    bad = [g for g in ("ours", "ours_window") if float(row[f"{g}_still_hidden_percent"]) > 20]
    if not bad: continue
    k = by_time[round(t, 2)]
    frames = [stereo_frame(rig, rec, s) for s in st[k - WINDOW_PICTURES + 1:k + 1]]
    car = labels.mask(LEFT_CAMERA, st[k]); still = ~CHOSEN_HIDING.hidden_area(car)
    for g in bad:
        m = point_motions(rig, det, motion.pair_motion(frames[-2].stamp_ns, frames[-1].stamp_ns), frames[-2], frames[-1]) if g == "ours" else window_motions(rig, det, motion, frames)
        d = region_decision(frames[-1], m)
        parts = {"whole pieces": d.whole_pieces, "cells": d.cells & ~d.whole_pieces, "no-depth fill": d.no_piece_fill & ~d.whole_pieces & ~d.cells}
        wrong = {name: (area & still).sum() for name, area in parts.items()}
        grown = (CHOSEN_HIDING.hidden_area(d.area) & still).sum() - sum(wrong.values())
        wrong["growing by 15 px"] = grown
        main = max(wrong, key=wrong.get)
        tally[g][main] += 1
        big = [p for p in np.unique(d.pieces[d.whole_pieces]) if (d.pieces == p).mean() > 0.05 and ((d.pieces == p) & car).sum() < 0.1 * (d.pieces == p).sum()]
        tally[g]["has a big still piece hidden whole"] += bool(big)
        examples[g].setdefault(main, t)
for g in tally:
    print(g, dict(tally[g]), "examples:", examples[g])
