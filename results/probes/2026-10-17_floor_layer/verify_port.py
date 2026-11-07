# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin, with flight names as arguments.
# Checks the port of the frozen own motion: src/ours/own_motion.py driven by the repo's tested_pairs must give, pair by
# pair, the same motion error as the probe's "layered" variant (floor_motion_pairs_<flight>_current_layered.csv).
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from corners import corner_detector
from experiment import selected_cases
from motion_gate.camera_motion import TrueMotion, imu_rows, true_path
from motion_gate.point_test import tested_pairs
from motion_gate.stereo import stereo_rig
from ours.own_motion import OwnMotion
from recording import NANOSECONDS_PER_SECOND

PROBE = Path("/home/ubuntu/results/probes/2026-10-17_floor_layer")

for flight in sys.argv[1:]:
    case = selected_cases(CASES, [flight])[0]
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    stamps = [s for s in recording.image_timestamps_ns() if truth.covers(s)]
    motion = OwnMotion(imu_rows(recording), rig, stamps[0])
    stamps = [s for s in stamps if motion.covers(s)]
    ported = []
    for first, second, pair, _ in tested_pairs(rig, corner_detector(case.settings_file), motion, recording, stamps):
        error = np.linalg.norm(pair.first_to_second[:3, 3] - truth.first_to_second(first.stamp_ns, second.stamp_ns)[:3, 3]) * 100
        ported.append((round((second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND, 2), round(float(error), 2), int(motion.refreshed)))
    probe = [(float(r["time_s"]), float(r["own_shift_error_cm"]), int(r["refreshed"]))
             for r in csv.DictReader(open(PROBE / f"floor_motion_pairs_{flight}_current_layered.csv")) if r["variant"] == "layered"]
    same_length = len(probe) == len(ported)
    differences = [abs(a[1] - b[1]) for a, b in zip(ported, probe)]
    refresh_differences = sum(a[2] != b[2] for a, b in zip(ported, probe))
    errors = np.array([p[1] for p in ported])
    line = (f"{flight}: pairs ported {len(ported)}, probe {len(probe)}; pairs differing by more than 0.01 cm: "
            f"{sum(d > 0.011 for d in differences)}, largest difference {max(differences):.3f} cm; refresh differs in {refresh_differences} pairs; "
            f"ported median {np.median(errors):.2f} cm, worst 5% {np.percentile(errors, 95):.2f} cm, max {errors.max():.2f} cm")
    print(line, flush=True)
    (PROBE / f"verify_port_{flight}.txt").write_text(line + "\n")
