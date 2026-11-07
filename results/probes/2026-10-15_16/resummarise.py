import csv, sys
sys.path.insert(0, "/home/ubuntu/src")
from experiment import write_table
from recording import Recording
from region_score import summary_rows
for session in sys.argv[1:]:
    folder = f"/home/ubuntu/results/region_score/{session}"
    rows = list(csv.DictReader(open(f"{folder}/pictures.csv")))
    old = list(csv.DictReader(open(f"{folder}/summary.csv")))
    new = summary_rows(Recording(rows[0]["recording"], None), rows)
    same = all(o[k] == str(n[k]) for o, n in zip(old, new) for k in o)
    write_table(f"{folder}/summary.csv", new)
    print(session, rows[0]["recording"], "old columns unchanged:", same, "| still corners crowded:", {n["gate"]: n["still_corners_mean_crowded"] for n in new})
