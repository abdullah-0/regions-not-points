# Scratch scripts of 2026-10-16 and 17

Kept so the work can be rerun. None of them is part of the repo's code. Each runs inside the `uav` container, fed on standard input: `docker exec -i -w /tmp uav bash -c 'source /opt/ros/jazzy/setup.bash && python3 -' < script.py`.

| File | What it made |
|---|---|
| `make_notebook.py` | Writes `notebooks/step_by_step.ipynb` (D-28). Runs on the host: `python3 -I make_notebook.py notebooks/step_by_step.ipynb`. |
| `redetect_probe.py` | How far a corner found again sits from the older corner being followed; set 3 px for the F-09 try. |
| `f09_same_check.py` | The F-09 try gives the oldest picture's corners the old results to the digit. |
| `late_corners_frames.py` | The frames of the page "Late Corners, Frame by Frame". |
| `own_motion_frames.py` | The frames of the page "Own Motion, Frame by Frame". |
| `slam_check.py` | One ORB-SLAM3 run on EuRoC, scored with evo, written to /tmp only: the bench check after the Jupyter rebuild (D-28). |
| `pages/late_corners.html`, `pages/own_motion.html` | The source of the two pages. Their frames are published with the pages. |

The probes of the same days that produced results sit in their own folders: `../2026-10-16_region_tests/` and `../2026-10-16_surface_vote/`.
