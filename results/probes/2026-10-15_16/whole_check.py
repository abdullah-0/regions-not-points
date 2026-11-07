import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from ours.regions import piece_at, region_decision
from ours.window_test import WINDOW_PICTURES, window_motions

rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
for level, t in (("mid", 44.4), ("mid", 44.6), ("none", 44.6), ("none", 43.4)):
    rec = viode_recording("parking_lot", level); st = rec.image_timestamps_ns()
    motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)
    k = min(range(WINDOW_PICTURES - 1, len(st)), key=lambda i: abs(st[i] - st[0] - t * 1e9))
    frames = [stereo_frame(rig, rec, s) for s in st[k - WINDOW_PICTURES + 1:k + 1]]
    w = window_motions(rig, det, motion, frames)
    d = region_decision(frames[-1], w)
    car = labels.mask(LEFT_CAMERA, st[k])
    pof = piece_at(d.pieces, d.points_px)
    print(f"{level} {t}s: whole pieces")
    for p in np.unique(d.pieces[d.whole_pieces]):
        sel = pof == p
        area = d.pieces == p
        print(f"   piece {p}: {area.mean()*100:5.1f}% of picture, {(area & car).sum()/max(1, area.sum())*100:5.1f}% of it car | "
              f"tested corners {int(sel.sum())}, called moving by the test {int(d.test_calls[sel].sum())}, after the vote {int(d.voted_calls[sel].sum())}")

import cv2
print("ceiling corners called moving: distance to the nearest car pixel")
for t in (44.4, 44.6):
    rec = viode_recording("parking_lot", "mid"); st = rec.image_timestamps_ns()
    motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)
    k = min(range(WINDOW_PICTURES - 1, len(st)), key=lambda i: abs(st[i] - st[0] - t * 1e9))
    frames = [stereo_frame(rig, rec, s) for s in st[k - WINDOW_PICTURES + 1:k + 1]]
    w = window_motions(rig, det, motion, frames)
    d = region_decision(frames[-1], w)
    pof = piece_at(d.pieces, d.points_px)
    ceiling = pof == 1
    for name, stamp, pts in (("in the first picture", st[k - WINDOW_PICTURES + 1], w.first_px), ("in the last picture", st[k], w.second_px)):
        car = labels.mask(LEFT_CAMERA, stamp)
        dist = cv2.distanceTransform((~car).astype(np.uint8), cv2.DIST_L2, 5)
        usable = w.tested & (piece_at(d.pieces, w.second_px) != 0)
        sel_moving = ceiling & d.test_calls
        sel_still = ceiling & ~d.test_calls
        dm = dist[np.rint(pts[usable][:, 1]).astype(int), np.rint(pts[usable][:, 0]).astype(int)]
        print(f"  {t}s {name}: called moving {np.round(np.sort(dm[sel_moving]), 0).astype(int).tolist()}")
        print(f"  {t}s {name}: called still  {np.round(np.sort(dm[sel_still]), 0).astype(int).tolist()}")
