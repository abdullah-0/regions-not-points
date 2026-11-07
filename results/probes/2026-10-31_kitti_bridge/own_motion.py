"""Our own motion per second over a stretch of drive 01, from the D-44 port check's pair table (50 px, the motion S5 used;
D-45 changed only the region rule). Run: python3 own_motion.py <pairs_to_120s.csv> <from s> <to s>
"""

import csv
import sys
from collections import defaultdict
from statistics import mean, median

rows = list(csv.DictReader(open(sys.argv[1])))
by_second = defaultdict(list)
for row in rows:
    by_second[int(float(row["time_s"]))].append(row)
print("second  own m/s  true m/s  step error cm (median, worst)  called moving / tested  calm  refreshed  floor trusted")
for second in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    group = by_second[second]

    def values(key):
        return [float(row[key]) for row in group]

    print(
        f"{second:6d}  {mean(values('own_speed_m_s')):7.1f}  {mean(values('true_speed_m_s')):8.1f}  "
        f"{median(values('step_error_cm')):12.1f} {max(values('step_error_cm')):7.1f}  "
        f"{sum(values('flagged')):10.0f} / {sum(values('tested')):6.0f}  {sum(values('calm')):4.0f}  "
        f"{sum(values('refreshed')):9.0f}  {sum(values('trusting_layers')):13.0f}"
    )
