"""Our own motion's error per pair without and with the way back, per stretch, and when each branch was used.
Run: python3 pairs_summary.py <without csv> <both csv> <offered csv>
"""

import csv
import sys
from statistics import median

runs = {name: list(csv.DictReader(open(path))) for name, path in zip(("without", "both", "offered"), sys.argv[1:4])}
end = float(runs["without"][-1]["time_s"])
edges = [round(end * i / 8, 1) for i in range(9)]
print("seconds        error per pair cm, median: without / both / offered only")
for start, stop in zip(edges[:-1], edges[1:]):
    cells = []
    for rows in runs.values():
        part = [float(r["step_error_cm"]) for r in rows if start <= float(r["time_s"]) < stop]
        cells.append(f"{median(part):6.2f}")
    print(f"{start:5.1f}-{stop:<5.1f}  " + " / ".join(cells))
for name in ("both", "offered"):
    events = [(r["time_s"], r["way_back"]) for r in runs[name] if r["way_back"]]
    print(f"{name}: way back {len(events)} times: " + ", ".join(f"{t} ({kind})" for t, kind in events[:30]))
