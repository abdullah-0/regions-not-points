# Reads memory_census_*.csv: why the set of known-still surfaces is empty (F-11). Standard library only.
# Run on the host: python3 -I census_read.py <this folder>
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

STILL_AGE, MOVING_PAIRS, MIN_JUDGE = 5, 2, 8
NEWBORN_S = 0.25
GROUPS = ["known still", "young, newborn", "young, rarely judged", "stuck, 1 moving pair", "moving for good"]
folder = Path(sys.argv[1])
windows = [(0, 10), (10, 20), (20, 30), (40, 50)]


def group(r):
    if r["moving_pairs"] >= MOVING_PAIRS:
        return "moving for good"
    if r["moving_pairs"] == 1:
        return "stuck, 1 moving pair"
    if r["age_pairs"] >= STILL_AGE:
        return "known still"
    return "young, newborn" if r["time_s"] - r["born_s"] <= NEWBORN_S else "young, rarely judged"


def load(file):
    rows = []
    for r in csv.DictReader(open(file)):
        for k in r:
            if k != "variant":
                r[k] = float(r[k])
        r["group"] = group(r)
        r["still_tested"] = r["tested"] - r["tested_on_car"]
        rows.append(r)
    return rows


for flight in ("mid", "high"):
    census = load(folder / f"memory_census_viode_parking_lot_{flight}_current_history.csv")
    for variant in ("current", "history"):
        v = [r for r in census if r["variant"] == variant]
        print(f"\n=== parking lot {flight}, {variant} ===")
        for a, b in windows:
            w = [r for r in v if a < r["time_s"] <= b]
            pairs = len({r["time_s"] for r in w})
            errors = st.median({r["time_s"]: r["own_shift_error_cm"] for r in w}.values())
            born = len({r["surface"] for r in w if a < r["born_s"] <= b})
            still_all = sum(r["still_tested"] for r in w)
            print(f"-- {a} to {b} s: {pairs} pairs, {len(w) / pairs:.1f} surfaces in view a pair, {born / pairs:.2f} born a pair, own error median {errors:.2f} cm")
            print(f"   {'group':24} {'per pair':>8} {'still pts %':>11} {'car % of group pts':>18}")
            for g in GROUPS:
                gw = [r for r in w if r["group"] == g]
                still, car = sum(r["still_tested"] for r in gw), sum(r["tested_on_car"] for r in gw)
                print(f"   {g:24} {len(gw) / pairs:8.2f} {100 * still / max(1, still_all):11.1f} {100 * car / max(1, still + car):18.1f}")

        w = [r for r in v if 10 < r["time_s"] <= 20 and r["group"] in ("stuck, 1 moving pair", "moving for good")]
        weight = defaultdict(float)
        for r in w:
            weight[r["surface"]] += r["still_tested"]
        top = sorted(weight, key=weight.get, reverse=True)
        print(f"-- 10 to 20 s: {len(top)} stuck or moving surfaces; the six with the most still points:")
        for s in top[:6]:
            life = [r for r in v if r["surface"] == s]
            tested, car = sum(r["tested"] for r in life), sum(r["tested_on_car"] for r in life)
            marks = [r for r in life if r["tested"] >= MIN_JUDGE and r["called_moving"] / r["tested"] > 0.5][:3]
            print(f"   surface {int(s)}: born {life[0]['born_s']:.2f} s, seen to {life[-1]['time_s']:.2f} s, {len(life)} pairs in view, "
                  f"judged {int(life[-1]['age_pairs'])}, still pts in window {int(weight[s])}, car share {100 * car / max(1, tested):.0f}%")
            for m in marks:
                print(f"      moving pair at {m['time_s']:.2f} s: {int(m['called_moving'])} of {int(m['tested'])} called moving "
                      f"({int(m['tested_on_car'])} on car), own error then {m['own_shift_error_cm']:.2f} cm")

        life = defaultdict(list)
        for r in v:
            life[r["surface"]].append(r)
        born = [rs for rs in life.values() if 10 < rs[0]["born_s"] <= 20]
        spans = [rs[-1]["time_s"] - rs[0]["born_s"] for rs in born]
        in_view = [len(rs) for rs in born]
        judged_pairs = [sum(r["tested"] >= MIN_JUDGE for r in rs) for rs in born]
        reach = [rs for rs in born if rs[-1]["age_pairs"] >= STILL_AGE]
        pts = sum(r["tested"] for rs in born for r in rs)
        pts_never = sum(r["tested"] for rs in born if rs[-1]["age_pairs"] < STILL_AGE for r in rs)
        print(f"-- born in 10 to 20 s: {len(born)} surfaces; lifespan median {st.median(spans):.2f} s; pairs in view median {st.median(in_view)}; "
              f"judged pairs median {st.median(judged_pairs)}; reach age 5: {100 * len(reach) / len(born):.0f}%; "
              f"tested points held by those that never do: {100 * pts_never / max(1, pts):.0f}%")
