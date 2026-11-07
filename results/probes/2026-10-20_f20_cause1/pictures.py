"""F-20 cause 1 probe: per picture, how much still world is hidden beside how much of the picture has depth.

Run in the container: python3 pictures.py data
"""

import csv
import sys
from pathlib import Path

import numpy as np

BINS = (0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.01)


def picture_table(pictures_csv):
    with open(pictures_csv, newline="") as rows:
        table = list(csv.DictReader(rows))
    columns = {column: np.array([float(row[column]) if row[column] != "" else np.nan for row in table]) for column in table[0]}
    columns["tested_share"] = columns["tested"] / np.maximum(columns["followed"], 1)
    return columns


def print_bins(name, table, measure):
    print(f"\n{name}, by {measure}:")
    print(f"  {'from':>5} {'to':>5} {'pictures':>9} {'still hidden %':>15} {'worst':>6} {'car hidden %':>13}")
    for low, high in zip(BINS[:-1], BINS[1:]):
        chosen = (table[measure] >= low) & (table[measure] < high)
        if not chosen.any():
            continue
        car = table["car_hidden_percent"][chosen]
        car_text = f"{np.nanmean(car):13.1f}" if np.isfinite(car).any() else f"{'':>13}"
        print(f"  {low:5.2f} {min(high, 1.0):5.2f} {int(chosen.sum()):9d} {table['still_hidden_percent'][chosen].mean():15.2f} "
              f"{table['still_hidden_percent'][chosen].max():6.1f} {car_text}")


def main():
    folder = Path(sys.argv[1])
    euroc = picture_table(folder / "euroc_mh_01_easy_pictures.csv")
    mid = picture_table(folder / "viode_parking_lot_mid_pictures.csv")
    for measure in ("depth_share_last", "tested_share"):
        print_bins("EuRoC 0 to 20 s", euroc, measure)
        print_bins("Parking lot mid", mid, measure)
    print("\nEuRoC 0 to 20 s, every second:")
    print(f"  {'s':>4} {'still hidden %':>15} {'depth share':>12} {'tested share':>13} {'near edge':>10}")
    for second in range(0, 21):
        chosen = (euroc["time_s"] >= second) & (euroc["time_s"] < second + 1)
        if chosen.any():
            print(f"  {second:4d} {euroc['still_hidden_percent'][chosen].mean():15.2f} {euroc['depth_share_last'][chosen].mean():12.2f} "
                  f"{euroc['tested_share'][chosen].mean():13.2f} {euroc['near_edge_share_last'][chosen].mean():10.3f}")


if __name__ == "__main__":
    main()
