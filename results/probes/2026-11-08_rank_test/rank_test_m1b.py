# Mann-Whitney per flight on M1b (D-62): each column against ORB-SLAM3 alone of the same sitting, 2026-11-08.
# A lost or timed-out run ranks worse than every tracked run (D-60). Folders in container time.
import csv
import math
from pathlib import Path

from scipy.stats import mannwhitneyu

R = Path.home() / "results"
FLIGHTS = {
    "viode_parking_lot_mid": ["102209", "103627", "104958", "110426", "111946"],
    "viode_parking_lot_high": ["113305", "114529", "115854", "121323", "122858"],
    "viode_city_day_mid": ["124218", "125626", "131321", "133338", "135113"],
    "viode_city_day_high": ["140629", "142030", "143540", "145156", "150931"],
}
COLUMNS = ["baseline_viode", "vehicle_gate", "point_gate_true_motion", "region_gate_window_true_motion", "oracle_gate"]


def errors(folder):
    with open(folder / "runs.csv", newline="") as rows:
        return [math.inf if r["lost"] == "1" or r["timed_out"] == "1" or not r["ate_rmse_m"] else float(r["ate_rmse_m"]) for r in csv.DictReader(rows)]


out = []
for flight, stamps in FLIGHTS.items():
    sets = {c: errors(R / c / f"2026-11-08_{s}") for c, s in zip(COLUMNS, stamps)}
    alone = [v if math.isfinite(v) else 1e9 for v in sets["baseline_viode"]]
    for column in COLUMNS[1:]:
        other = [v if math.isfinite(v) else 1e9 for v in sets[column]]
        test = mannwhitneyu(other, alone, alternative="two-sided")
        lower = (len(other) * len(alone) - test.statistic) / (len(other) * len(alone))
        print(f"{flight:24s} {column:32s} p {test.pvalue:.4f}  share lower {lower:.2f}")
        out.append({"recording": flight, "column": column, "folder": f"{column}/2026-11-08_{stamps[COLUMNS.index(column)]}",
                    "alone_folder": f"baseline_viode/2026-11-08_{stamps[0]}", "mann_whitney_p_two_sided": f"{test.pvalue:.4f}",
                    "share_of_pairs_column_lower": f"{lower:.2f}"})
with open(Path(__file__).parent / "rank_test_m1b.csv", "w", newline="") as table:
    w = csv.DictWriter(table, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
