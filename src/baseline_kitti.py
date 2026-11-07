from pathlib import Path

from experiment import DATASETS, Case, run_cases, selected_cases, slam_argument_parser, start_session
from orb_slam3 import ORB_SLAM3_FOLDER
from recording import Recording

KITTI_SETTINGS = Path(__file__).parent / "settings" / "kitti_2011_10_03_stereo.yaml"
# The older layout: the new Examples/Stereo/KITTI00-02.yaml ("Rectified") crashes ORB-SLAM3 1.0 while it prints its settings.
ORB_SLAM3_KITTI_SETTINGS = ORB_SLAM3_FOLDER / "Examples_old" / "Stereo" / "KITTI00-02.yaml"
DRIVE_01 = Recording("kitti_odometry_01", DATASETS / "kitti" / "odometry_01")
# S6 (D-47): raw 2011_10_03_drive_0047, KITTI tracking 0020. Same day, so the same settings file as drive 01.
DRIVE_0047 = Recording("kitti_drive_0047", DATASETS / "kitti" / "drive_0047")

# ORB-SLAM2 on two cameras: drive 01 from its own paper, drive 0047 from DynaSLAM II's raw table.
CASES = [
    Case(DRIVE_01, KITTI_SETTINGS, "10.4", two_cameras=True),
    Case(DRIVE_0047, KITTI_SETTINGS, "20.49", two_cameras=True),
]
# ORB-SLAM3's own file, unchanged: pictures taken as already straight. It has no IMU, so the scoring frame comes from ours.
THEIR_SETTINGS_CASES = [
    Case(DRIVE_01, ORB_SLAM3_KITTI_SETTINGS, "10.4", two_cameras=True, rig_settings_file=KITTI_SETTINGS),
]


if __name__ == "__main__":
    parser = slam_argument_parser()
    parser.add_argument("--their-settings", action="store_true", help="ORB-SLAM3's own KITTI00-02.yaml")
    arguments = parser.parse_args()
    if arguments.their_settings:
        cases, experiment_name = THEIR_SETTINGS_CASES, "baseline_kitti_their_settings"
    else:
        cases, experiment_name = CASES, "baseline_kitti"
    run_cases(selected_cases(cases, arguments.only), arguments.runs, start_session(experiment_name))
