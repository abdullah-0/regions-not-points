import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import GATE_CONFIDENCE, point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig

rec = viode_recording("parking_lot", "mid"); st = rec.image_timestamps_ns()
rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)
for k in (872, 880, 888):
    a, b = st[k - 1], st[k]
    pair = motion.pair_motion(a, b)
    m = point_motions(rig, det, pair, stereo_frame(rig, rec, a), stereo_frame(rig, rec, b))
    c, r = np.rint(m.second_px).astype(int).T
    car = labels.mask(LEFT_CAMERA, b)[r, c]
    flagged = m.flagged(GATE_CONFIDENCE)
    shift = np.linalg.norm(pair.first_to_second[:3, 3])
    depth = m.second_position_m[:, 2]
    sigma_depth = np.sqrt(m.second_covariance[:, 2, 2])
    print(f"t={(b-st[0])/1e9:.2f}s  camera moves {shift*100:.1f} cm per pair")
    for name, sel in (("car, called moving", m.tested & car & flagged), ("car, called still", m.tested & car & ~flagged)):
        print(f"  {name:20s} n={int(sel.sum()):4d}  depth median {np.median(depth[sel]):.2f} m  "
              f"depth uncertainty median {np.median(sigma_depth[sel])*100:.1f} cm  score median {np.median(m.mahalanobis_squared[sel]):.1f}")
