"""F-20 cause 1 probe: the corners called moving, grouped, with the spread of each distance measure.

Run in the container: python3 compare.py data
"""

import csv
import sys
from pathlib import Path

import numpy as np

MEASURES = ("first_disparity_px", "last_disparity_px", "first_depth_m", "depth_around_first", "depth_around_last", "piece_pixels")
SPREAD = (5, 25, 50, 75, 95)


def corner_table(corners_csv):
    with open(corners_csv, newline="") as rows:
        table = list(csv.DictReader(rows))
    return {column: np.array([float(row[column]) for row in table]) for column in table[0]}


def print_group(name, table, chosen):
    print(f"\n{name}: {int(chosen.sum())} corners")
    print(f"  {'measure':<20}" + "".join(f"{f'p{point}':>9}" for point in SPREAD))
    for measure in MEASURES:
        values = np.percentile(table[measure][chosen], SPREAD) if chosen.any() else [np.nan] * len(SPREAD)
        print(f"  {measure:<20}" + "".join(f"{value:9.2f}" for value in values))


def main():
    folder = Path(sys.argv[1])
    euroc = corner_table(folder / "euroc_mh_01_easy_corners.csv")
    mid = corner_table(folder / "viode_parking_lot_mid_corners.csv")
    for name, table in (("EuRoC 0 to 20 s", euroc), ("Parking lot mid", mid)):
        called = table["called"] == 1
        on_car = table["on_car"] == 1
        print(f"\n=== {name}: {len(called)} tested corners, {int(called.sum())} called moving, {int((called & (table['voted'] == 1)).sum())} kept by the vote")
        print_group("called, still world", table, called & ~on_car)
        print_group("called, kept by the vote, still world", table, called & ~on_car & (table["voted"] == 1))
        if on_car.any():
            print_group("called, on a car", table, called & on_car)
        print_group("not called, still world", table, ~called & ~on_car)


if __name__ == "__main__":
    main()
