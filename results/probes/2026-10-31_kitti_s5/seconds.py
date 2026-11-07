import csv
import sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1])))
by_second = defaultdict(list)
for r in rows:
    by_second[int(float(r["time_s"]))].append(float(r["ours_window_still_hidden_percent"]))
print("second: mean hidden percent (pictures over a fifth)")
line = []
for s in sorted(by_second):
    h = by_second[s]
    line.append(f"{s}:{sum(h) / len(h):.0f}({sum(x > 20 for x in h)})")
    if len(line) == 10:
        print("  ".join(line))
        line = []
print("  ".join(line))
