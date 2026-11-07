import csv
from dataclasses import dataclass
from pathlib import Path

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class Recording:
    name: str
    folder: Path

    @property
    def sensors_folder(self):
        return self.folder / "mav0"

    @property
    def ground_truth_file(self):
        return self.sensors_folder / "state_groundtruth_estimate0" / "data.csv"

    @property
    def imu_file(self):
        return self.sensors_folder / "imu0" / "data.csv"

    def image_file(self, camera, stamp_ns):
        return self.sensors_folder / f"cam{camera}" / "data" / f"{stamp_ns}.png"

    def label_file(self, camera, stamp_ns):
        return self.sensors_folder / f"seg{camera}" / "data" / f"{stamp_ns}.png"

    def image_timestamps_ns(self):
        with open(self.sensors_folder / "cam0" / "data.csv", newline="") as rows:
            return [int(row[0]) for row in csv.reader(rows) if row and not row[0].startswith("#")]

    @property
    def frame_count(self):
        return len(self.image_timestamps_ns())

    @property
    def duration_s(self):
        timestamps_ns = self.image_timestamps_ns()
        return (timestamps_ns[-1] - timestamps_ns[0]) / NANOSECONDS_PER_SECOND
