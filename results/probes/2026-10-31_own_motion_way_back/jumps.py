"""Each use of the way back: the speed change it made (jump), our own motion's speed error just before and after, and
its error per pair over the 5 pairs before against the 5 after (helped if it fell). Beside it, the jumps of ordinary
corrections. Run: python3 jumps.py <pairs csv ...> (from way_back_pairs.py both)
"""

import csv
import sys
from statistics import median

for name in sys.argv[1:]:
    rows = list(csv.DictReader(open(name)))
    ordinary = sorted(float(r["jump_m_s"]) for r in rows if int(r["refreshed"]) and not r["way_back"])
    print(f"{name}: ordinary corrections {len(ordinary)}, jump median {median(ordinary):.3f} m/s, "
          f"95th percentile {ordinary[int(0.95 * len(ordinary))]:.3f}, largest {ordinary[-1]:.3f}")
    print("   time s  kind          jump m/s  speed error before -> after m/s  error per pair 5 before -> 5 after cm  verdict")
    for i, r in enumerate(rows):
        if not r["way_back"]:
            continue
        before = float(rows[i - 1]["own_speed_m_s"]) - float(rows[i - 1]["true_speed_m_s"])
        after = float(r["own_speed_m_s"]) - float(r["true_speed_m_s"])
        e_before = median(float(x["step_error_cm"]) for x in rows[max(0, i - 5):i])
        e_after = median(float(x["step_error_cm"]) for x in rows[i + 1:i + 6]) if i + 1 < len(rows) else float("nan")
        verdict = "helped" if e_after < e_before else "hurt"
        print(f"  {r['time_s']:>7}  {r['way_back']:12}  {float(r['jump_m_s']):8.3f}  {before:+14.2f} -> {after:+6.2f}"
              f"                {e_before:9.2f} -> {e_after:6.2f}                   {verdict}")
