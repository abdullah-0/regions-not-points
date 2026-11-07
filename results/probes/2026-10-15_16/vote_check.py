import sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig
from ours.regions import NEIGHBOUR_PX, piece_at, region_decision

rec = viode_recording("parking_lot", "mid"); st = rec.image_timestamps_ns()
rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)
k = 880; a, b = st[k - 1], st[k]
second = stereo_frame(rig, rec, b)
m = point_motions(rig, det, motion.pair_motion(a, b), stereo_frame(rig, rec, a), second)
d = region_decision(second, m)
car = labels.mask(LEFT_CAMERA, b)
changed = np.flatnonzero(d.voted_calls & ~d.test_calls)
pieces_of = piece_at(d.pieces, d.points_px)
for i in changed:
    x, y = d.points_px[i]
    near = [j for j in cKDTree(d.points_px).query_ball_point(d.points_px[i], NEIGHBOUR_PX) if pieces_of[j] == pieces_of[i]]
    print(f"still->moving at ({x:.0f},{y:.0f}) on car={car[int(round(y)), int(round(x))]}  piece {pieces_of[i]}  "
          f"neighbours in same piece {len(near)}: calls {d.test_calls[near].astype(int).tolist()}  "
          f"on car {[bool(car[int(round(d.points_px[j][1])), int(round(d.points_px[j][0]))]) for j in near]}")
