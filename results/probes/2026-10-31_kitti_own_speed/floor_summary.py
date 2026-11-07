"""Sets the floor variants side by side: our own motion's speed error, claimed uncertainty and refreshes per stretch, and
the bridge's hidden share. Run: python3 floor_summary.py <floor csv ...>
"""

import csv
import sys
from statistics import mean

STRETCHES = ((0.3, 4), (4, 8), (8, 12), (12, 16), (16, 21), (21, 29))

for name in sys.argv[1:]:
    rows = list(csv.DictReader(open(name)))
    print(name)
    print("  stretch   speed error m/s  claimed sigma m/s  refreshed  most refused in a row")
    for start, end in STRETCHES:
        part = [r for r in rows if start <= float(r["time_s"]) < end]
        error = mean(float(r["own_speed_m_s"]) - float(r["true_speed_m_s"]) for r in part)
        sigma = mean(float(r["speed_sigma_m_s"]) for r in part)
        refreshed = sum(int(r["refreshed"]) for r in part)
        refused = max(int(r["refused_in_row"]) for r in part)
        print(f"  {start:4.1f}-{end:<4}  {error:+15.2f}  {sigma:17.3f}  {refreshed:4d} of {len(part):<3}  {refused:6d}")
    bridge = [float(r["hidden_percent"]) for r in rows if r["hidden_percent"] and float(r["time_s"]) < 29]
    print(f"  bridge 21 to 29 s: {len(bridge)} pictures, hidden {mean(bridge):.1f} percent, {sum(h > 20 for h in bridge)} over a fifth")
