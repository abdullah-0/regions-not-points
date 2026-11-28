# Mann-Whitney rank test per recording on M1 (D-62): ORB-SLAM3 alone against ours, 10 runs each, same sitting.
# A lost or timed-out run ranks worse than every tracked run (D-60). Folders are M1's, in container time.
import csv
import math
from pathlib import Path

from scipy.stats import mannwhitneyu

RESULTS = Path.home() / "results"
M1 = [
    ("euroc_mh_01_easy", "2026-11-07_080953", "2026-11-07_084259"),
    ("viode_parking_lot_none", "2026-11-07_093656", "2026-11-07_094914"),
    ("viode_parking_lot_low", "2026-11-07_100448", "2026-11-07_101716"),
    ("viode_parking_lot_mid", "2026-11-07_103235", "2026-11-07_104500"),
    ("viode_parking_lot_high", "2026-11-07_110030", "2026-11-07_111247"),
    ("viode_city_day_none", "2026-11-07_112826", "2026-11-07_114226"),
    ("viode_city_day_low", "2026-11-08_060956", "2026-11-08_062351"),
    ("viode_city_day_mid", "2026-11-08_064200", "2026-11-08_065736"),
    ("viode_city_day_high", "2026-11-08_071542", "2026-11-08_072945"),
]


def errors(folder):
    with open(folder / "runs.csv", newline="") as rows:
        runs = list(csv.DictReader(rows))
    return [math.inf if row["lost"] == "1" or row["timed_out"] == "1" or not row["ate_rmse_m"] else float(row["ate_rmse_m"]) for row in runs]


def median(values):
    tracked = sorted(value for value in values if math.isfinite(value))
    middle = len(tracked) // 2
    return (tracked[middle - 1] + tracked[middle]) / 2 if len(tracked) % 2 == 0 else tracked[middle]


out = []
print(f"{'recording':24s} {'alone':>6s} {'ours':>6s} {'lost':>5s} {'p':>7s} {'P(ours<alone)':>14s}")
for recording, alone_folder, ours_folder in M1:
    alone = errors(RESULTS / "baseline_viode" / alone_folder)
    ours = errors(RESULTS / "region_gate_window_own_motion" / ours_folder)
    big = 1e9  # stands in for a lost run: worse than any tracked one
    a = [value if math.isfinite(value) else big for value in alone]
    o = [value if math.isfinite(value) else big for value in ours]
    test = mannwhitneyu(o, a, alternative="two-sided")
    # Share of (ours, alone) pairs where ours is lower; ties count half.
    better = (len(o) * len(a) - test.statistic) / (len(o) * len(a))
    lost = f"{sum(map(math.isinf, alone))}/{sum(map(math.isinf, ours))}"
    print(f"{recording:24s} {median(alone):6.3f} {median(ours):6.3f} {lost:>5s} {test.pvalue:7.4f} {better:14.2f}")
    out.append({"recording": recording, "alone_median_m": f"{median(alone):.3f}", "ours_median_m": f"{median(ours):.3f}",
                "alone_runs": len(alone), "ours_runs": len(ours), "lost_alone_ours": lost,
                "mann_whitney_p_two_sided": f"{test.pvalue:.4f}", "share_of_pairs_ours_lower": f"{better:.2f}"})
with open(Path(__file__).parent / "rank_test.csv", "w", newline="") as table:
    writer = csv.DictWriter(table, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
