from experiment import (
    DATASETS,
    LOST,
    VIODE_SETTINGS,
    Case,
    run_cases,
    selected_cases,
    slam_argument_parser,
    start_session,
    viode_recording,
)
from orb_slam3 import EUROC_SETTINGS
from recording import Recording

CASES = [
    Case(Recording("euroc_mh_01_easy", DATASETS / "euroc" / "MH_01_easy"), EUROC_SETTINGS, "0.036"),
    Case(viode_recording("parking_lot", "none"), VIODE_SETTINGS, "0.148"),
    Case(viode_recording("parking_lot", "low"), VIODE_SETTINGS, "0.067"),
    Case(viode_recording("parking_lot", "mid"), VIODE_SETTINGS, LOST),
    Case(viode_recording("parking_lot", "high"), VIODE_SETTINGS, LOST),
    Case(viode_recording("city_day", "none"), VIODE_SETTINGS, "0.302"),
    Case(viode_recording("city_day", "low"), VIODE_SETTINGS, "0.419"),
    Case(viode_recording("city_day", "mid"), VIODE_SETTINGS, "0.217"),
    Case(viode_recording("city_day", "high"), VIODE_SETTINGS, LOST),
]


if __name__ == "__main__":
    arguments = slam_argument_parser().parse_args()
    cases = selected_cases(CASES, arguments.only)
    run_cases(cases, arguments.runs, start_session("baseline_viode"))
