# Compares history_split with History (F-11 fix, option 1). Standard library only.
# Run on the host: python3 -I split_read.py <this folder>
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

STILL_AGE, MOVING_PAIRS = 5, 2
folder = Path(sys.argv[1])


def rows_of(file, variant):
    return [r for r in csv.DictReader(open(file)) if r["variant"] == variant]


def group(r):
    if int(r["moving_pairs"]) >= MOVING_PAIRS:
        return "moving for good"
    if int(r["moving_pairs"]) == 1:
        return "stuck"
    return "known still" if int(r["age_pairs"]) >= STILL_AGE else "young"


for flight in ("mid", "high"):
    tag = f"viode_parking_lot_{flight}_history_split_history"
    old = rows_of(folder / f"memory_pairs_viode_parking_lot_{flight}_current_history.csv", "history")
    new = rows_of(folder / f"memory_pairs_{tag}.csv", "history")
    shared = [k for k in old[0] if k != "variant"]
    same = len(old) == len(new) and all(all(a[k] == b[k] for k in shared) for a, b in zip(old, new))
    print(f"\n=== parking lot {flight}: History rerun equals last night's: {same}")

    summary = defaultdict(dict)
    for r in csv.DictReader(open(folder / f"memory_summary_{tag}.csv")):
        summary[r["window_s"]][r["variant"]] = r
    print(f"{'window':14} {'measure':28} {'History':>10} {'Split':>10}")
    for window in ("whole flight", "0 to 10", "10 to 20", "20 to 30", "30 to 40", "40 to 50", "50 to 60", "crowded pairs"):
        for key, name in (("car_points_caught_pct", "car points caught %"), ("own_error_median_cm", "own error median cm"),
                          ("own_error_worst5_cm", "own error worst 5% cm"), ("refreshed_pct", "pairs refreshed %"),
                          ("refresh_points_on_car_pct", "refresh points on car %"), ("still_points_flagged_pct", "still points flagged %")):
            h, s = summary[window]["history"][key], summary[window]["history_split"][key]
            print(f"{window:14} {name:28} {h:>10} {s:>10}")
        print()

    pairs = rows_of(folder / f"memory_pairs_{tag}.csv", "history_split")
    split_counts = [int(r["pieces_split"]) for r in pairs]
    print(f"pieces split per pair: mean {st.mean(split_counts):.2f}, pairs with a split {100 * sum(c > 0 for c in split_counts) / len(split_counts):.0f}%")

    census = defaultdict(list)
    for r in csv.DictReader(open(folder / f"memory_census_{tag}.csv")):
        census[r["variant"]].append(r)
    for variant in ("history", "history_split"):
        for a, b in ((0, 10), (10, 20), (20, 30), (40, 50)):
            w = [r for r in census[variant] if a < float(r["time_s"]) <= b]
            still = defaultdict(int)
            for r in w:
                still[group(r)] += int(r["tested"]) - int(r["tested_on_car"])
            total = max(1, sum(still.values()))
            print(f"{variant:14} {a:2} to {b:2} s, share of still points: " + ", ".join(f"{g} {100 * still[g] / total:.1f}%" for g in ("known still", "young", "stuck", "moving for good")))
    print("8.0 to 8.4 s, history_split, the three surfaces with most tested points:")
    for t in ("8.0", "8.05", "8.25", "8.3", "8.35", "8.4", "10.0", "15.0"):
        here = sorted((r for r in census["history_split"] if r["time_s"] == t), key=lambda r: -int(r["tested"]))[:3]
        print(f"  {t:>5} s: " + "; ".join(f"surface {r['surface']} born {r['born_s']} tested {r['tested']} car {r['tested_on_car']} moving pairs {r['moving_pairs']}" for r in here))
