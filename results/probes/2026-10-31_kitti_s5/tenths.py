import csv
import statistics as st
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
n = len(rows)
print("tenth  time_s       hidden% mean   max   corners (no mask -> ours_window)")
for i in range(10):
    part = rows[i * n // 10:(i + 1) * n // 10]
    h = [float(r["ours_window_still_hidden_percent"]) for r in part]
    c0 = [int(r["no_gate_corners"]) for r in part]
    c1 = [int(r["ours_window_corners"]) for r in part]
    t0, t1 = float(part[0]["time_s"]), float(part[-1]["time_s"])
    print(f"{i + 1:>5}  {t0:5.1f}-{t1:5.1f}  {st.mean(h):9.1f}  {max(h):6.1f}   {st.mean(c0):6.0f} -> {st.mean(c1):6.0f}")
