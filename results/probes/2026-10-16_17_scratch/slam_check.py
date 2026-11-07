# Scratch check, not part of the repo: one ORB-SLAM3 run on EuRoC MH_01_easy, scored with evo, written to /tmp only.
import shutil, sys
from pathlib import Path
sys.path.insert(0, "/home/ubuntu/src")
from baseline_viode import CASES
from experiment import score_run, selected_cases
from orb_slam3 import run_stereo_inertial
case = selected_cases(CASES, ["euroc_mh_01_easy"])[0]
folder = Path("/tmp/slam_check")
shutil.rmtree(folder, ignore_errors=True)
run = run_stereo_inertial(case.recording, case.settings_file, folder)
score = score_run(run, case.recording)
print(f"ATE {score.ate_rmse_m:.3f} m, {score.tracked_fraction:.1%} of frames tracked, lost {score.lost}, timed out {run.timed_out}")
shutil.rmtree(folder)
