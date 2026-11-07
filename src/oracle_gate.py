from dataclasses import replace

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
from motion_gate.labels import moving_labels
from recording import Recording

CASES = [Case(recording, VIODE_SETTINGS, "") for recording in viode_recordings()]


def gated_by_true_labels(case, folder):
    gated = Recording(case.recording.name, folder / case.recording.name)
    write_gated_recording(case.recording, moving_labels(case.recording), CHOSEN_HIDING, gated)
    print(f"{gated.name}: moving cars hidden by the true labels")
    return replace(case, recording=gated)


if __name__ == "__main__":
    parser = slam_argument_parser()
    parser.add_argument("--keep", action="store_true")
    arguments = parser.parse_args()
    cases = selected_cases(CASES, arguments.only)
    session_folder = start_session("oracle_gate")

    with gated_recordings_folder(session_folder, arguments.keep) as folder:
        run_cases([gated_by_true_labels(case, folder) for case in cases], arguments.runs, session_folder)
