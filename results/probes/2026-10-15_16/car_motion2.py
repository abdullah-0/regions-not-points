import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig

rec = viode_recording("parking_lot", "mid"); st = rec.image_timestamps_ns(); t0 = st[0]
rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)
def at(mask, px):
    c, r = np.rint(px).astype(int).T
    return mask[np.clip(r, 0, 479), np.clip(c, 0, 751)]
print("  t s | car depth m | car speed in world m/s | ceiling speed in world m/s (n) | ceiling depth m")
car_speeds, ceil_speeds = [], []
for k in range(860, 897, 4):
    a, b = st[k - 1], st[k]; dt = (b - a) / 1e9
    m = point_motions(rig, det, motion.pair_motion(a, b), stereo_frame(rig, rec, a), stereo_frame(rig, rec, b))
    pa, pb = motion.camera_pose(a), motion.camera_pose(b)
    wa = m.first_position_m @ pa[:3, :3].T + pa[:3, 3]; wb = m.second_position_m @ pb[:3, :3].T + pb[:3, 3]
    speed = np.linalg.norm(wb - wa, axis=1) / dt
    ok = np.isfinite(speed)
    ma, mb = labels.mask(LEFT_CAMERA, a), labels.mask(LEFT_CAMERA, b)
    car = ok & at(ma, m.first_px) & at(mb, m.second_px)
    # Ceiling: above every car pixel in both pictures, and not on a car.
    top = min(np.argmax(ma.any(axis=1)), np.argmax(mb.any(axis=1)))
    ceil = ok & ~at(ma, m.first_px) & ~at(mb, m.second_px) & (m.first_px[:, 1] < top - 10) & (m.second_px[:, 1] < top - 10)
    car_speeds.append(np.median(speed[car])); ceil_speeds.append(np.median(speed[ceil]))
    print(f"{(b-t0)/1e9:5.2f} | {np.median(m.second_position_m[car, 2]):4.2f}        | {car_speeds[-1]:4.2f}                   | {ceil_speeds[-1]:4.2f} ({int(ceil.sum()):3d})                      | {np.median(m.second_position_m[ceil, 2]):4.1f}")
print("median over the sample: car", round(float(np.median(car_speeds)), 2), "m/s, ceiling", round(float(np.median(ceil_speeds)), 2), "m/s")
