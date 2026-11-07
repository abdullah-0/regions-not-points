import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from ours.regions import piece_at, region_decision
from ours.window_test import WINDOW_PICTURES, window_motions
rec = viode_recording("parking_lot", "mid"); st = rec.image_timestamps_ns()
rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)
for t in (6.95, 25.05, 46.69, 49.24):
    k = min(range(4, len(st)), key=lambda i: abs(st[i] - st[0] - t * 1e9))
    frames = [stereo_frame(rig, rec, s) for s in st[k - 4:k + 1]]
    car = labels.mask(LEFT_CAMERA, st[k])
    m = point_motions(rig, det, motion.pair_motion(frames[-2].stamp_ns, frames[-1].stamp_ns), frames[-2], frames[-1])
    d = region_decision(frames[-1], m)
    pof = piece_at(d.pieces, d.points_px)
    print(f"{t}s (1 pair), car {car.mean()*100:.1f}% of picture:")
    for p in np.unique(d.pieces[d.whole_pieces]):
        a = d.pieces == p
        if a.mean() < 0.02: continue
        sel = pof == p
        on_car = np.array([car[int(round(y)), int(round(x))] for x, y in d.points_px[sel]])
        print(f"   piece {p}: {a.mean()*100:4.1f}% of picture, {(a & car).sum()/a.sum()*100:4.1f}% of it car | tested {int(sel.sum())}: on car {int(on_car.sum())}, "
              f"moving after vote {int(d.voted_calls[sel].sum())} (on car {int((d.voted_calls[sel] & on_car).sum())}, off car {int((d.voted_calls[sel] & ~on_car).sum())})")
