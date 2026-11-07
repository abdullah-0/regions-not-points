"""src/region_score.py --motion own with the fit's shift floor given (5 mm in src), its session written in this folder.
Run in the container: PYTHONPATH=~/src python3 region_score_floor.py <floor m> --only <recording...> --motion own
"""

import runpy
import sys
from pathlib import Path

import experiment
import motion_gate.camera_motion as camera_motion

REGION_SCORE = "/home/ubuntu/src/region_score.py"

if __name__ == "__main__":
    floor_m = float(sys.argv[1])
    camera_motion.FIT_SHIFT_FLOOR_M = floor_m
    experiment.RESULTS = Path(__file__).resolve().parent / f"region_score_floor{floor_m * 100:g}cm"
    sys.argv = [REGION_SCORE, *sys.argv[2:]]
    runpy.run_path(REGION_SCORE, run_name="__main__")
