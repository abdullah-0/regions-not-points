"""D-44: F5-T1-S3 again after the port, our method on KITTI drive 01 with its own motion, no SLAM.

Runs the 2026-10-23 probe's s3.py unchanged on src as it now is, with the fallback reach given (the port uses 50 px).
Run in the container: PYTHONPATH=~/src python3 s3_after.py <reach px> <out folder>
"""

import runpy
import sys

import motion_gate.point_test as point_test

S3 = "/home/ubuntu/results/probes/2026-10-23_kitti_s3/s3.py"

if __name__ == "__main__":
    point_test.FALLBACK_REACH_PX = float(sys.argv[1])
    sys.argv = [S3, sys.argv[2]]
    runpy.run_path(S3, run_name="__main__")
