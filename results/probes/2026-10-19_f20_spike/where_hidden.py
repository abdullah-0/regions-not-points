"""F-20 spike: where in a flight our 5-picture test hides still world, beside the IMU's turn rate and shake.

Reads a pictures.csv written by src/region_score.py (unchanged) and the recording's imu0/data.csv.
Run in the container: python3 where_hidden.py <pictures.csv> <recording folder> [bucket seconds]
"""

import csv
import sys
from pathlib import Path

import numpy as np

NANOSECONDS_PER_SECOND = 1_000_000_000
HIDDEN_COLUMN = "ours_window_still_hidden_percent"
BAD_PICTURE_PERCENT = 20.0
WORST_COUNT = 10


def picture_rows(pictures_csv):
    with open(pictures_csv, newline="") as rows:
        table = [row for row in csv.DictReader(rows) if row[HIDDEN_COLUMN] != ""]
    times = np.array([float(row["time_s"]) for row in table])
    hidden = np.array([float(row[HIDDEN_COLUMN]) for row in table])
    return times, hidden


def first_image_stamp_ns(recording_folder):
    with open(recording_folder / "mav0" / "cam0" / "data.csv", newline="") as rows:
        return next(int(row[0]) for row in csv.reader(rows) if row and not row[0].startswith("#"))


def imu_readings(recording_folder, start_ns):
    table = np.loadtxt(recording_folder / "mav0" / "imu0" / "data.csv", delimiter=",", comments="#")
    times = (table[:, 0] - start_ns) / NANOSECONDS_PER_SECOND
    turn_deg_s = np.degrees(np.linalg.norm(table[:, 1:4], axis=1))
    accel_m_s2 = np.linalg.norm(table[:, 4:7], axis=1)
    return times, turn_deg_s, accel_m_s2


def bucket_table(picture_times, hidden, imu_times, turn, accel, bucket_s):
    rows = []
    for start in np.arange(0.0, picture_times.max() + bucket_s, bucket_s):
        in_pictures = (picture_times >= start) & (picture_times < start + bucket_s)
        in_imu = (imu_times >= start) & (imu_times < start + bucket_s)
        if not in_pictures.any() or not in_imu.any():
            continue
        rows.append((
            start,
            hidden[in_pictures].mean(),
            int((hidden[in_pictures] > BAD_PICTURE_PERCENT).sum()),
            int(in_pictures.sum()),
            turn[in_imu].mean(),
            accel[in_imu].std(),
        ))
    return np.array(rows)


def main():
    pictures_csv, recording_folder = Path(sys.argv[1]), Path(sys.argv[2])
    bucket_s = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    picture_times, hidden = picture_rows(pictures_csv)
    imu_times, turn, accel = imu_readings(recording_folder, first_image_stamp_ns(recording_folder))
    table = bucket_table(picture_times, hidden, imu_times, turn, accel, bucket_s)

    print(f"{pictures_csv.parent.name}: {len(hidden)} pictures, still world hidden {hidden.mean():.2f} % on average, "
          f"{int((hidden > BAD_PICTURE_PERCENT).sum())} pictures over {BAD_PICTURE_PERCENT:.0f} %")
    print(f"\n{'from s':>7} {'hidden %':>9} {'bad':>4} {'of':>4} {'turn deg/s':>11} {'shake m/s2':>11}")
    for start, mean_hidden, bad, count, mean_turn, shake in table:
        print(f"{start:7.0f} {mean_hidden:9.2f} {int(bad):4d} {int(count):4d} {mean_turn:11.1f} {shake:11.2f}")

    print(f"\nAcross {bucket_s:g} s stretches, how hidden share moves with (Pearson r):")
    print(f"  turn rate {np.corrcoef(table[:, 1], table[:, 4])[0, 1]:+.2f}   shake {np.corrcoef(table[:, 1], table[:, 5])[0, 1]:+.2f}")

    print(f"\nThe {WORST_COUNT} worst pictures:")
    for index in np.argsort(hidden)[::-1][:WORST_COUNT]:
        near = np.abs(imu_times - picture_times[index]) < 0.1
        print(f"  {picture_times[index]:7.2f} s  hidden {hidden[index]:5.1f} %  turn {turn[near].mean():6.1f} deg/s  "
              f"shake {accel[near].std():5.2f} m/s2")


if __name__ == "__main__":
    main()
