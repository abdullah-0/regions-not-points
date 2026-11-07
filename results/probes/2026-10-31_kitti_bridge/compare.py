"""Per second of the bridge: hidden share with the true motion (bridge.csv) against our own motion (S3 after D-45,
the masks S5 used), and where the true motion's road cover comes from.
Run: python3 compare.py <bridge csv> <s3 pictures.csv>
"""

import csv
import sys
from collections import defaultdict
from statistics import mean

true_rows = list(csv.DictReader(open(sys.argv[1])))
own = {round(float(r["time_s"]), 2): float(r["ours_window_still_hidden_percent"]) for r in csv.DictReader(open(sys.argv[2]))}
by_second = defaultdict(list)
for r in true_rows:
    by_second[int(float(r["time_s"]))].append(r)


def m(rows, key):
    values = [float(r[key]) for r in rows if r.get(key, "") != ""]
    return f"{mean(values):5.1f}" if values else "    -"


print("second  hidden: true  own | road hidden (true): all  most-moving  20px  no-depth  growth | by road / raised corners")
for s, rows in sorted(by_second.items()):
    own_mean = mean(own[round(float(r["time_s"]), 2)] for r in rows)
    print(
        f"{s:6d}  {m(rows, 'hidden_percent')}  {own_mean:5.1f} |  {m(rows, 'road_hidden_percent')}  "
        f"{m(rows, 'road_hidden_by_most_moving_piece')}  {m(rows, 'road_hidden_by_mixed_piece')}  "
        f"{m(rows, 'road_hidden_by_no_depth_fill')}  {m(rows, 'road_hidden_by_growth')} | "
        f"{m(rows, 'road_hidden_by_road_corners')}  {m(rows, 'road_hidden_by_raised_corners')}"
    )
own_all = [own[round(float(r["time_s"]), 2)] for r in true_rows]
print(f"all {len(true_rows)} pictures: hidden true {m(true_rows, 'hidden_percent')}, own {mean(own_all):.1f}; "
      f"over a fifth: true {sum(float(r['hidden_percent']) > 20 for r in true_rows)}, own {sum(x > 20 for x in own_all)}")
heights = [abs(float(r["camera_above_road_m"])) for r in true_rows]
print(f"camera above the fitted road: {min(heights):.2f} to {max(heights):.2f} m (KITTI: 1.65)")
for key in ("test_moving", "test_moving_road", "test_moving_raised", "test_moving_high", "voted_moving", "corners_tested"):
    print(f"{key}: mean {m(true_rows, key).strip()}")
