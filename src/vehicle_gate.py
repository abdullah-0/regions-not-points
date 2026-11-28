import csv
from dataclasses import replace

import numpy as np

from experiment import (
    VIODE_SETTINGS,
    Case,
    gated_recordings_folder,
    run_cases,
    selected_cases,
    slam_argument_parser,
    start_session,
    viode_recordings,
)
from motion_gate.gating import CHOSEN_HIDING, write_gated_recording
from motion_gate.labels import COLOUR_LIST, LABEL_LISTS, MovingLabels, packed
from recording import Recording

# Every vehicle hidden by VIODE's labels, parked ones too: the best any car detector could do (D-59, D-60).
# The same hiding as oracle_gate.py; only the list of label colours differs.
CASES = [Case(recording, VIODE_SETTINGS, "") for recording in viode_recordings()]


def vehicle_colours(place):
    vehicle_list = LABEL_LISTS / f"vehicle_ids_{place}.txt"
    if not vehicle_list.is_file():
        raise SystemExit(f"No list of vehicles for '{place}': {vehicle_list}")
    with open(vehicle_list, newline="") as rows:
        vehicle_ids = {int(row["id"]) for row in csv.DictReader(rows, skipinitialspace=True)}
    with open(COLOUR_LIST, newline="") as rows:
        return np.array(
            [packed(int(row["r"]), int(row["g"]), int(row["b"])) for row in csv.DictReader(rows) if int(row["id"]) in vehicle_ids],
            dtype=np.uint32,
        )


def gated_by_vehicle_labels(case, folder):
    gated = Recording(case.recording.name, folder / case.recording.name)
    labels = MovingLabels(case.recording, vehicle_colours(case.recording.folder.parent.name))
    write_gated_recording(case.recording, labels, CHOSEN_HIDING, gated)
    print(f"{gated.name}: every vehicle, moving and parked, hidden by the true labels")
    return replace(case, recording=gated)


if __name__ == "__main__":
    parser = slam_argument_parser()
    parser.add_argument("--keep", action="store_true")
    arguments = parser.parse_args()
    cases = selected_cases(CASES, arguments.only)
    session_folder = start_session("vehicle_gate")

    with gated_recordings_folder(session_folder, arguments.keep) as folder:
        run_cases([gated_by_vehicle_labels(case, folder) for case in cases], arguments.runs, session_folder)
