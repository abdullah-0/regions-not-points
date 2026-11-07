"""F5-T1-S3 on KITTI drive 01 (the 2026-10-23 probe's s3.py, unchanged) with the fit's shift floor given (5 mm in src).
Run in the container: PYTHONPATH=~/src python3 s3_floor.py <floor m> <out folder>
"""

import runpy
import sys

import motion_gate.camera_motion as camera_motion

S3 = "/home/ubuntu/results/probes/2026-10-23_kitti_s3/s3.py"

if __name__ == "__main__":
    camera_motion.FIT_SHIFT_FLOOR_M = float(sys.argv[1])
    sys.argv = [S3, sys.argv[2]]
    runpy.run_path(S3, run_name="__main__")
