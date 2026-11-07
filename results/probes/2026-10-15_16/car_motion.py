# Runs inside the uav container, fed on stdin. Is the car moving in the world, and in the picture?
import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/src")
from corners import corner_detector
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.labels import moving_labels
from motion_gate.point_test import point_motions
from motion_gate.stereo import LEFT_CAMERA, stereo_frame, stereo_rig

rec = viode_recording("parking_lot", "mid")
stamps = rec.image_timestamps_ns(); t0 = stamps[0]
rig = stereo_rig(VIODE_SETTINGS); det = corner_detector(VIODE_SETTINGS)
motion = TrueMotion(true_path(rec), rig.camera_in_body); labels = moving_labels(rec)

def world(pose, p):
    return p @ pose[:3, :3].T + pose[:3, 3]

def px_mask(mask, px):
    c, r = np.rint(px).astype(int).T
    c = np.clip(c, 0, mask.shape[1] - 1); r = np.clip(r, 0, mask.shape[0] - 1)
    return mask[r, c]

rows = []
car_world_start = car_world_end = None
for k in range(860, 897):
    a, b = stamps[k - 1], stamps[k]
    dt = (b - a) / 1e9
    fa, fb = stereo_frame(rig, rec, a), stereo_frame(rig, rec, b)
    m = point_motions(rig, det, motion.pair_motion(a, b), fa, fb)
    pa, pb = motion.camera_pose(a), motion.camera_pose(b)
    ok = np.isfinite(m.first_position_m[:, 2]) & np.isfinite(m.second_position_m[:, 2])
    car = px_mask(labels.mask(LEFT_CAMERA, a), m.first_px) & px_mask(labels.mask(LEFT_CAMERA, b), m.second_px)
    still = ~px_mask(labels.mask(LEFT_CAMERA, a), m.first_px) & ~px_mask(labels.mask(LEFT_CAMERA, b), m.second_px)
    wa, wb = world(pa, m.first_position_m), world(pb, m.second_position_m)
    vel = (wb - wa) / dt
    shift_px = np.linalg.norm(m.second_px - m.first_px, axis=1)
    cam_vel = (pb[:3, 3] - pa[:3, 3]) / dt
    sel_car, sel_still = ok & car, ok & still
    rows.append(dict(
        t=(b - t0) / 1e9, cam_speed=np.linalg.norm(cam_vel), cam_vel=cam_vel,
        car_vel=np.median(vel[sel_car], axis=0), car_n=int(sel_car.sum()),
        still_speed=np.median(np.linalg.norm(vel[sel_still], axis=1)), still_n=int(sel_still.sum()),
        car_px=np.median(shift_px[car]), still_px=np.median(shift_px[still]),
        car_world=np.median(wb[sel_car], axis=0)))

print("  t s | drone speed m/s | car speed in world m/s | still points' speed m/s | car shift in picture px | still shift px")
for r in rows[::4]:
    print(f"{r['t']:5.2f} | {r['cam_speed']:5.2f}           | {np.linalg.norm(r['car_vel']):5.2f} (n={r['car_n']:3d})        | {r['still_speed']:5.2f} (n={r['still_n']:3d})          | {r['car_px']:5.1f}                   | {r['still_px']:5.1f}")
cv = np.array([r["cam_vel"] for r in rows]); kv = np.array([r["car_vel"] for r in rows])
print("\nmean drone velocity (world x, y, z) m/s:", np.round(cv.mean(0), 2), " speed", round(float(np.linalg.norm(cv.mean(0))), 2))
print("mean car velocity   (world x, y, z) m/s:", np.round(kv.mean(0), 2), " speed", round(float(np.linalg.norm(kv.mean(0))), 2))
cosang = float(cv.mean(0) @ kv.mean(0) / np.linalg.norm(cv.mean(0)) / np.linalg.norm(kv.mean(0)))
print("angle between the two directions, degrees:", round(float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))), 1))
print("car's median world position, first and last pair:", np.round(rows[0]["car_world"], 2), np.round(rows[-1]["car_world"], 2),
      "moved", round(float(np.linalg.norm(rows[-1]["car_world"] - rows[0]["car_world"])), 2), "m in", round(rows[-1]["t"] - rows[0]["t"], 2), "s")
pos = [motion.camera_pose(stamps[k])[:3, 3] for k in (859, 896)]
print("drone moved", round(float(np.linalg.norm(pos[1] - pos[0])), 2), "m over the same time")
