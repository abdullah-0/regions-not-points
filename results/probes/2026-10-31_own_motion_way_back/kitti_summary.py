"""KITTI drive 01 without and with the second way back: hidden share per tenth of the drive, our own motion's error per
pair, and when the way back was taken. Run: python3 kitti_summary.py <without csv> <with csv>
"""

import csv
import sys
from statistics import mean, median

import numpy as np

without, with_ = (list(csv.DictReader(open(name))) for name in sys.argv[1:3])
n = len(without)
print("tenth  seconds        hidden without -> with   over a fifth   step error cm median without -> with")
for i in range(10):
    a, b = without[i * n // 10:(i + 1) * n // 10], with_[i * n // 10:(i + 1) * n // 10]
    ha, hb = [float(r["hidden_percent"]) for r in a], [float(r["hidden_percent"]) for r in b]
    ea, eb = [float(r["step_error_cm"]) for r in a], [float(r["step_error_cm"]) for r in b]
    print(f"{i + 1:5d}  {float(a[0]['time_s']):5.1f}-{float(a[-1]['time_s']):5.1f}   {mean(ha):6.1f} -> {mean(hb):5.1f}      "
          f"{sum(h > 20 for h in ha):4d} -> {sum(h > 20 for h in hb):3d}    {median(ea):6.1f} -> {median(eb):5.1f}")
for name, rows in (("without", without), ("with", with_)):
    hidden = [float(r["hidden_percent"]) for r in rows]
    errors = np.array([float(r["step_error_cm"]) for r in rows])
    print(f"{name}: hidden {mean(hidden):.2f} percent, {sum(h > 20 for h in hidden)} pictures over a fifth; step error median "
          f"{np.median(errors):.1f} cm, worst 5 percent {np.percentile(errors, 95):.1f} cm; refreshes {sum(int(r['refreshed']) for r in rows)}")
events = [(r["time_s"], r["way_back"]) for r in with_ if r.get("way_back")]
print(f"way back taken {len(events)} times: " + ", ".join(f"{t} s ({kind})" for t, kind in events[:40]))
