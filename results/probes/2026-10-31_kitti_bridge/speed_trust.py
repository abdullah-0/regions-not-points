"""Our own motion's speed error against the uncertainty it claims, calm pictures, and refused refreshes, per second,
from the D-44 port check's pair table. Run: python3 speed_trust.py <pairs_to_120s.csv> > speed_trust.log
"""

import csv
import sys
from collections import defaultdict
from statistics import mean

by = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    by[int(float(r["time_s"]))].append(r)
print("second  own-true m/s  speed sigma m/s  calm  refused in a row (max)")
for s in range(5, 35):
    g = by[s]
    off = mean(float(r["own_speed_m_s"]) - float(r["true_speed_m_s"]) for r in g)
    sig = mean(float(r["speed_sigma_m_s"]) for r in g)
    print(f"{s:6d}  {off:12.2f}  {sig:15.2f}  {sum(int(r['calm']) for r in g):4d}  {max(int(r['refused_in_row']) for r in g):5d}")
