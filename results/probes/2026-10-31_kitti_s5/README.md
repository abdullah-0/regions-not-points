# F5-T1-S5: why ORB-SLAM3 with our masks fails on KITTI drive 01, 2026-10-31

Abdullah: "OK lets start S5", then chose to rerun ORB-SLAM3 alone in the same sitting (F-19). No change to the method in `src/`; `region_gate.py` gained the KITTI case. No new SLAM run here: these scripts read the saved paths of the two sets and the masked pictures while they were on disk.

| ORB-SLAM3 on two cameras, drive 01, 10 runs, same sitting | ATE median (range) | Drift | Rotation (deg/100 m) | Session |
|---|---|---|---|---|
| With our masks (5-picture test, our own motion, D-44, D-45) | 478.3 m (308.2 to 533.3) | 54.2% (32.8 to 61.2) | 1.01 | `region_gate_window_own_motion/2026-10-31_080613` |
| Alone | 14.98 m (13.51 to 16.40) | 1.82% (1.77 to 1.88) | 0.24 | `baseline_kitti/2026-10-31_083250` |
| Alone, S4, 2026-10-25 | 14.78 m (13.99 to 15.87) | 1.78% | 0.25 | `baseline_kitti/2026-10-25_123050` |

None lost, none timed out, every frame tracked, one map per run, on mains power, no sleep in the window. The masks hide 12.60 percent of each picture on average and 69.6 at most, the same as S3 after D-45.

## Scripts

Run with the bench image, paths as arguments (see each file's first lines).

- `speed.py <ours f_run.txt> <alone f_run.txt> <true path csv>`: metres driven per second, truth against alone against ours.
- `breaks.py <runs folder> <true path csv>`: per run, path length and the seconds where the speed is under half the true speed.
- `seconds.py <s3 pictures.csv>`, `tenths.py <s3 pictures.csv>`: hidden share per second and per tenth of the drive, from `../2026-10-30_f21_after_port/s3_share/pictures.csv` (S3 after D-45, the same masks).
- `sheet.py <drive> <masked drive> <out> <seconds...>`: the left picture and the masked one, with OpenCV's ORB corners in green (2,000, 1.2 scale step, 8 levels, as ORB-SLAM3's settings; its own cell-by-cell spread is not copied, so a guide to where corners exist, not ORB-SLAM3's exact set). Output: `sheets/pair_<seconds>s.jpg`.

## Results

Speeds from `speed.py` at every second second (`speed.log`); hidden share is the mean per second from `seconds.py`. Corrected the same day: `speed.py` and `breaks.py` first divided the path inside each second by a whole second, though its poses span about 0.9 s, so every speed came out about 10 percent low. Truth, alone and ours were all low alike, so the comparisons and the slow seconds (`breaks.log`) did not change.

| Seconds | True speed | Alone | Ours (run 1) | Hidden per picture |
|---|---|---|---|---|
| 0 to 22 | 9 to 26 m/s | within 1.0 m/s | within 1.6 m/s | 3 to 57 percent; 34 to 57 at 15 to 17 s |
| 24 to 28 | 26 | within 0.5 | 17, 10, 9 | 31 to 44 percent |
| 30 to 90 | 17 to 26 | within 0.9 | 0.5 to 8.9 | 1 to 16 percent |
| 92 to 112 | 14 to 17 | within 0.5 | within 0.6 | 7 to 21 percent |

From 21 to 28 s, 70 of the 77 pictures have over a fifth hidden; at 15 to 17 s, all 29.

Slow seconds per run (under half the true speed): 26 to 91 s (run 1), 26 to 87, 27 to 89, 33 to 61 (run 4), 27 to 89, 27 to 88, 27 to 88, 27 to 61 (run 8), 32 to 89, 27 to 89. Path length 1,114 to 1,754 m of 2,456.

## Reading

- The speed breaks in every run, at 26 to 33 s, inside or just after 21 to 28 s, where the masks hide over a fifth of nearly every picture for eight seconds. On this stretch the car crosses a bridge: the masks cover the road, both guardrails and an oncoming car, and only far trees and buildings at the horizon keep corners (`sheets/pair_024.0s.jpg`, `pair_026.0s.jpg`). With cameras 54 cm apart, a point 100 m away changes its disparity by about 0.1 px between pictures at this speed, so far corners cannot tell the forward speed. ORB-SLAM3 itself trusts a point's stereo depth from one picture only within 18.8 m (`Stereo.ThDepth` 35 times the baseline); the ORB-SLAM2 paper calls such close points the ones that give translation, far points mainly rotation.
- At 15 to 17 s the masks hide as much, but the roadside trees on the right stay in view and the speed holds (`pair_016.5s.jpg`). Near corners matter, not the share hidden (their distance there is not measured).
- The bridge rails are rows of look-alike posts, F-22's case. Which calls cover the road there was measured the same day in `../2026-10-31_kitti_bridge/`: with the true motion the bridge hides 13.1 percent against 37.9 with our own motion, so the cover comes from our own motion, which is too sure of its speed.
- Not explained: from 30 s the masks hide little (`pair_050.0s.jpg`, `pair_066.0s.jpg`) and near corners are back, yet the speed stays wrong until 87 to 91 s, or 61 s in runs 4 and 8. At 87 to 91 s the car slows from about 19 to 15 m/s; at 61 s it does not. A guess, not measured: ORB-SLAM3 predicts each picture from its last speed, so with that speed 1.5 to 2 m per picture short it searches for near corners in the wrong place, matches only far ones, and those cannot correct it.
- Alone gives 14.98 m against 14.78 on 2026-10-25: on KITTI a 10-run set barely moves between sittings, as on EuRoC (F-19 concerns parking lot mid).

Logged as F-25.
