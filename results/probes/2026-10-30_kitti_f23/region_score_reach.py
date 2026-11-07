"""D-44: src/region_score.py --motion own with the fallback reach given, its session written in this probe folder.

The port's own 50 px runs through the experiment itself, into results/region_score_own_motion/. Other reaches run
here, so that folder only holds what src/ does.
Run in the container: PYTHONPATH=~/src python3 region_score_reach.py <reach px> --only <recording...> --motion own
"""

import runpy
import sys
from pathlib import Path

import experiment
import motion_gate.point_test as point_test

REGION_SCORE = "/home/ubuntu/src/region_score.py"

if __name__ == "__main__":
    reach_px = float(sys.argv[1])
    point_test.FALLBACK_REACH_PX = reach_px
    experiment.RESULTS = Path(__file__).resolve().parent / f"region_score_reach{reach_px:.0f}"
    sys.argv = [REGION_SCORE, *sys.argv[2:]]
    runpy.run_path(REGION_SCORE, run_name="__main__")
