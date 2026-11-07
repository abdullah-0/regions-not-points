"""Per stretch of the drive: how much longer than the true step each way comes out, median in percent and cm.
Run: python3 summary.py <fits csv> <stretch seconds as start-end ...>
"""

import csv
import sys
from statistics import median

rows = list(csv.DictReader(open(sys.argv[1])))
ways = ("guess", "offered", "B_seed_ours", "C_seed_true", "D_no_seed", "E_no_seed_no_clamp")
print("stretch     pairs  taken  " + "  ".join(f"{way:>18}" for way in ways))
for stretch in sys.argv[2:]:
    start, end = map(float, stretch.split("-"))
    part = [r for r in rows if start <= float(r["time_s"]) < end]
    cells = []
    for way in ways:
        values = [(float(r[f"{way}_m"]) / float(r["true_m"]) - 1) * 100 for r in part if r[f"{way}_m"]]
        errors = [float(r[f"{way}_error_cm"]) for r in part if r[f"{way}_error_cm"]]
        cells.append(f"{median(values):+6.1f}% {median(errors):5.1f}cm" if values else f"{'-':>18}")
    taken = sum(int(r["taken"]) for r in part)
    print(f"{stretch:10}  {len(part):5d}  {taken:5d}  " + "  ".join(f"{cell:>18}" for cell in cells))
