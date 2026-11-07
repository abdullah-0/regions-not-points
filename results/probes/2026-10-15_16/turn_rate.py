import sys
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, "/home/ubuntu/src")
from experiment import VIODE_SETTINGS, viode_recording
from motion_gate.camera_motion import TrueMotion, true_path
from motion_gate.stereo import stereo_rig
rig = stereo_rig(VIODE_SETTINGS)
for level in ("mid", "none"):
    rec = viode_recording("parking_lot", level); st = rec.image_timestamps_ns(); motion = TrueMotion(true_path(rec), rig.camera_in_body)
    out = []
    for t in (24.0, 24.8, 25.0, 25.05, 25.1, 25.2, 25.3, 25.5, 26.5):
        k = min(range(1, len(st)), key=lambda i: abs(st[i] - st[0] - t * 1e9))
        T = motion.first_to_second(st[k - 1], st[k]); dt = (st[k] - st[k - 1]) / 1e9
        out.append(f"{t}s turn {np.degrees(Rotation.from_matrix(T[:3, :3]).magnitude()) / dt:5.1f} deg/s, move {np.linalg.norm(T[:3, 3]) / dt:4.2f} m/s, gap {dt*1000:.0f} ms")
    print(level, *out, sep="\n  ")
