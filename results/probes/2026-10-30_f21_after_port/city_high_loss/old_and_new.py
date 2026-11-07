"""D-45 check: city high's crowded pictures that lost car hiding with our own motion, here with the true motion.

Runs ../../2026-10-23_f21_reach/reach.py with two variants: the spread before D-45 (a call reaches across its whole
piece) and the share rule now in src. Changes nothing in src/.
Run in the container from this folder: PYTHONPATH=~/src:~/results/probes/2026-10-23_kitti_s3:../../2026-10-23_f21_reach python3 old_and_new.py <recording> <seconds...>
"""

import reach

reach.VARIANTS = {"before_d45": float("inf"), "share_20": ("share", 20)}

if __name__ == "__main__":
    reach.main()
