# Scratch probe, not part of the repo. Runs inside the uav container, fed on stdin, with flight names as arguments.
# Checks the F-15 fix (fix B widens only after LOCK_OUT_PAIRS refused fits in a row): src/ours/own_motion.py driven by the
# repo's tested_pairs, pair by pair, against the frozen version (the probe's "layered" variant, equal to the port).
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
from ours.own_motion import LOCK_OUT_PAIRS, OwnMotion
from recording import NANOSECONDS_PER_SECOND

HERE = Path("/home/ubuntu/results/probes/2026-10-17_lock_out")
FROZEN = Path("/home/ubuntu/results/probes/2026-10-17_floor_layer")
STRETCHES = {"viode_parking_lot_mid": [(46.3, 48.0), (54.5, 55.0)], "viode_parking_lot_high": [(17.0, 30.0), (44.0, 45.0), (49.2, 50.0)]}


def summary(errors):
    return f"median {np.median(errors):.2f}, worst 5% {np.percentile(errors, 95):.2f}, max {errors.max():.2f} cm"


for flight in sys.argv[1:]:
    case = selected_cases(CASES, [flight])[0]
    recording = case.recording
    rig = stereo_rig(case.settings_file)
    truth = TrueMotion(true_path(recording), rig.camera_in_body)
    stamps = [s for s in recording.image_timestamps_ns() if truth.covers(s)]
    motion = OwnMotion(imu_rows(recording), rig, stamps[0])
    stamps = [s for s in stamps if motion.covers(s)]
    rows = []
    for first, second, pair, _ in tested_pairs(rig, corner_detector(case.settings_file), motion, recording, stamps):
        error = np.linalg.norm(pair.first_to_second[:3, 3] - truth.first_to_second(first.stamp_ns, second.stamp_ns)[:3, 3]) * 100
        rows.append({
            "time_s": f"{(second.stamp_ns - stamps[0]) / NANOSECONDS_PER_SECOND:.2f}",
            "own_shift_error_cm": f"{error:.2f}",
            "refreshed": int(motion.refreshed),
            "widened": int(motion.widened),
            "refused_in_row": motion.refused_in_row,
        })
    with open(HERE / f"pairs_{flight}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    frozen = [r for r in csv.DictReader(open(FROZEN / f"floor_motion_pairs_{flight}_current_layered.csv")) if r["variant"] == "layered"]
    new_errors = np.array([float(r["own_shift_error_cm"]) for r in rows])
    old_errors = np.array([float(r["own_shift_error_cm"]) for r in frozen])
    times = np.array([float(r["time_s"]) for r in rows])
    lines = [
        f"{flight} (LOCK_OUT_PAIRS {LOCK_OUT_PAIRS}): pairs {len(rows)}, frozen {len(frozen)}",
        f"  whole flight, fixed:  {summary(new_errors)}; pairs over 2 cm {int((new_errors > 2).sum())}",
        f"  whole flight, frozen: {summary(old_errors)}; pairs over 2 cm {int((old_errors > 2).sum())}",
        f"  widened: fixed {sum(r['widened'] for r in rows)}, frozen {sum(r['widened'] == '1' for r in frozen)};"
        f" refreshed: fixed {sum(r['refreshed'] for r in rows)}, frozen {sum(r['refreshed'] == '1' for r in frozen)};"
        f" longest run of refused fits {max(r['refused_in_row'] for r in rows)}",
    ]
    for start, end in STRETCHES.get(flight, []):
        inside = (times >= start) & (times <= end)
        lines.append(f"  {start}-{end} s: fixed {summary(new_errors[inside])}; frozen {summary(old_errors[inside])}")
    text = "\n".join(lines)
    print(text, flush=True)
    (HERE / f"check_{flight}.txt").write_text(text + "\n")
