"""src/region_score.py --motion own with our own motion's second way back (way_back.py), its session in this folder.
Run in the container from this folder: PYTHONPATH=~/src python3 region_score_way_back.py [guard:<m/s>|spread:<ratio>] --only <recording...> --motion own
"""

import runpy
import sys
from pathlib import Path

import experiment
import way_back

REGION_SCORE = "/home/ubuntu/src/region_score.py"

if __name__ == "__main__":
    kind, _, value = sys.argv[1].partition(":")
    guard = kind in ("guard", "spread")
    if kind == "guard":
        way_back.patch(max_jump_m_s=float(value))
    elif kind == "spread":
        way_back.patch(depth_spread=float(value))
    else:
        way_back.patch()
    folder = f"region_score_way_back_{kind}{value}" if guard else "region_score_way_back"
    experiment.RESULTS = Path(__file__).resolve().parent / folder
    sys.argv = [REGION_SCORE, *sys.argv[1 + guard:]]
    runpy.run_path(REGION_SCORE, run_name="__main__")
