# F-21 candidate fixes, 2026-10-23

Abdullah, on F-21: "lets see how to fix". No change to `src/`; true camera motion; no SLAM; single pictures.

`reach.py` reuses `region_score.picture_row` with the piece decision swapped per variant, and writes sheets to `sheets/<variant>/` and a table per recording (`<recording>_reach.csv`).

Run in the container: `PYTHONPATH=~/src:~/results/probes/2026-10-23_kitti_s3 python3 reach.py <recording> <seconds...>`

| Variant | Rule inside a piece with a moving call |
|---|---|
| frozen | every pixel takes its nearest corner's call, however far |
| reach R | only from a corner within R px (10, 20, 40); farther pixels stay unhidden |
| share 20 | a piece where more than half its corners are called moving (`MOVING_SHARE`) is hidden as frozen; any other piece gets reach 20 |

The no-depth fill keeps its 20 px in every variant.

## Results

KITTI drive 01, share of the picture hidden (no labels, so all of it):

| Moment | frozen | reach 10 | reach 20 | reach 40 | share 20 | Dynam-SLAM's test |
|---|---|---|---|---|---|---|
| 10 s | 25.9 | 5.0 | 6.2 | 9.6 | 6.2 | 3.7 |
| 20 s | 37.9 | 9.1 | 10.3 | 14.3 | 10.3 | 6.7 |
| 35 s | 38.0 | 11.7 | 14.2 | 21.3 | 14.2 | 7.5 |
| 50 s | 51.5 | 16.3 | 19.1 | 28.9 | 51.5 | 8.8 |
| 100 s | 40.2 | 8.0 | 9.8 | 15.0 | 9.8 | 6.8 |

VIODE, corners ORB-SLAM3 finds on moving cars after hiding (the measure of the gain; lower is better), with still world hidden:

| Moment | frozen | reach 10 | reach 20 | reach 40 | share 20 |
|---|---|---|---|---|---|
| Parking lot mid 43.99 s | 23 (1.7 %) | 312 | 246 | 96 | 23 (1.7 %) |
| Parking lot mid 45.49 s | 41 (27.2 %) | 243 | 164 | 81 | 41 (27.2 %) |
| Parking lot mid 46.64 s | 33 (4.0 %) | 147 | 62 | 32 | 33 (4.0 %) |
| Parking lot high 17.95 s | 16 (11.3 %) | 16 (2.5 %) | 16 (3.7 %) | 16 (6.1 %) | 16 (3.7 %) |
| City high 31.37 s | 290 (21.6 %) | 969 | 922 | 804 | 290 (21.6 %) |

## Reading

- A plain reach fixes KITTI's road but throws away VIODE's gain: when a car fills the view, many of its corners are not tested, and only the spread over the whole piece hides them.
- The share rule keeps VIODE's crowded pictures exactly as frozen and fixes KITTI at 4 of 5 moments; on parking lot high at 17.95 s it also hides less still world (11.3 to 3.7 percent) at no cost in car corners.
- KITTI 50 s still fails, and for another reason: the test calls the whole right guardrail moving (558 moving against 462 still, `sheets/share_20/kitti_odometry_01_049.96s_window.jpg`), so the big piece has a moving majority. That is F-22, the next fix.
- Not yet checked: whole flights (KITTI drive, VIODE flights, EuRoC) without SLAM, and our own motion.
