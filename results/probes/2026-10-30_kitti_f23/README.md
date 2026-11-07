# Probe: why our own motion runs slow on KITTI drive 01 (F-23, and F-22), 2026-10-30

Abdullah: "Fix first: fix F-21 to F-23." F-23 is the first fault in the chain, so it goes first. Scratch scripts; nothing in `src/` changes.

Run in the container from this folder: `PYTHONPATH=~/src:. python3 <script> <arguments>`

| Script | Arguments | What it does |
|---|---|---|
| `own_motion_pairs.py` | end s, out folder | `OwnMotion` through the repo's `tested_pairs`, pair by pair against the true motion: step, speed and its uncertainty, corners tested and flagged, calm, refresh, layers. Writes `pairs_to_<end>s.csv` |
| `first_refresh.py` | end s | Inside each refresh: what the fit said, the guess, the speed and its uncertainty before and after |
| `fit_inside.py` | end s | What each distance band of corners says about the forward move, the fit, and the fit fused with the IMU's turn |
| `pair_check.py` | seconds | One pair, true motion: how far each band's corners were followed from where the true motion puts them, and their disparity and depth error |
| `follow_picture.py` | seconds | The same on the picture: green where the true motion puts a near corner, red where it was followed. Writes `follow_<seconds>s.jpg` |

## Findings

1. The speed goes wrong in the second pair. Our motion starts from rest (0 m/s, sigma 5 m/s); the car does 9.6 m/s. At 0.21 s the first fit says 0.536 m (true 1.000 m) with a shift sigma of 0.9 cm. The refresh takes it: speed 0.04 to 5.66 m/s, sigma 5.0 to 0.09 m/s. After that each guess is about 0.5 m short, about a quarter of the still corners look moving, no picture is calm, no fit is tried, and the floor drifts off the road (height -2.8 to +1.2 m in 2.4 s).
2. The fit is short because the near corners are followed to the wrong place. With the true motion:

   | Pair ending | True step | Under 10 m | 10 to 20 m | 20 to 40 m | Beyond 40 m |
   |---|---|---|---|---|---|
   | 0.21 s | 1.00 m | 47 px off | 13 px | 2.4 px | 0.4 px |
   | 20 s | 2.69 m | 163 px | 19 px | 2.5 px | 0.4 px |
   | 50 s | 2.60 m | 208 px | 70 px | 18 px | 1.1 px |

   On the rails the follower lands one or more posts behind (`follow_050.00s.jpg`); on the curb it slides short along the edge (`follow_000.21s.jpg`). Both give less motion than happened. The depth is right: disparity agrees with the true motion to about 0.1 px for corners 20 m and beyond.
3. Far corners say about 0 m forward: a 1 m move changes their disparity by about 0.04 px, below the 1/16 px step and the 0.5 px noise the code assumes. They weigh little, as they should. Not a fault.

So F-22 (still rails called moving, true motion) and F-23 (our motion slow) have one cause: the follower. The start from rest only lets one bad fit set the speed.

## Next, for a decision

Options for the follower (`followed` in `src/motion_gate/point_test.py`, shared by Dynam-SLAM's test and ours, so a change to the frozen method):
- seed it with each corner's landing spot from its depth and the motion (OpenCV's initial-flow mode),
- more pyramid levels,
- leave out corners it cannot reach at the predicted motion.

Each is tried here first on the same pairs, then on VIODE's crowded pictures to see that nothing there moves.

## Option 1 tried (Abdullah: "ok go with 1")

`seeded.py` gives the follower each corner's landing spot from its depth and the pair's motion (OpenCV's initial-flow mode); the search back starts at the corner. `SEEDED_LEVELS` sets the pyramid levels (the repo uses 3). Pictures: `seeded_plain_*` (the repo's follower), `seeded_seeded3_*`, `seeded_seeded1_*`, `seeded_seeded0_*` (seeded with 3, 1, 0 levels). `laser_check.py` checks our stereo depth of the corners against KITTI's Velodyne scans.

- With 3 levels, seeding helps little: the coarse level (the picture shrunk 8 times) pulls the search back to a wrong post. Seeded and plain then meet on the same spot, which first looked like a depth fault.
- The laser rules depth out: our stereo depth of corners 10 to 20 m away agrees with it to 0.2 to 0.7 m. At 50 s the laser also shows the plain follower's landing spot at the same distance as its start (median -0.22 m over 117 corners, true move 2.6 m): it took the next post along.
- Seeded with no shrunk levels (`SEEDED_LEVELS=0`), true motion: near corners land within about 2 px, and still corners called moving per pair fall from 137, 314, 262, 582 to 57, 82, 47, 57 at 0.21, 20, 35, 50 s. On the rails at 50 s the corners sit on their true spots (`seeded_seeded0_050.00s.jpg`); the red calls left are mostly on the car ahead, which moves. 1 level: 139, 133, 82, 139. So F-22 is fixed with the true motion.
- With our own motion (`seeded.py own 20`, tables in `seeded_own/`), not yet: the first refresh takes 6.8 m/s (true 9.7) and its uncertainty falls to 0.19 m/s; later fits are refused, the speed sags to 3 m/s by 2 s, the floor drifts off, and over 20 s the median step error is 2.9 m (0 levels) or 3.0 m (1 level). The seed is only as good as the speed, and the fit claims about 1 cm when it is 30 cm off, so one early fit locks a wrong speed. F-23 has this second cause.

## Second fix, option 1 tried (Abdullah: "test with 1")

`refollow.py`: per pair, seed the follower from the guess (no shrunk levels), fit, and if the fit moved the step by more than 1 cm, seed again from the fit and follow the same pair again, up to 4 rounds. The last corners are tested against the guess and handed to our own motion as before. Tables in `refollow_own/`.

- The start is fixed: after the first refresh the speed is 9.58 m/s against a true 9.56 (before: 6.8 with seeding alone, 5.7 with neither).
- It does not hold. The speed sags (9.6 at 0.6 s, 8.2 at 1.35 s, 5.2 at 2.4 s, true about 9.5), the step points about 13 degrees off (0.97 m long against 0.99, yet 23 cm off at 0.62 s), later fits are refused, and the floor drifts off. 171 of 192 pairs use all 4 rounds, so the fit does not settle once the guess is off.
- Cause, `start_gravity.py`: our own motion takes gravity from the first second of accelerometer readings, as if standing still. Drive 01 starts on a curving ramp: 25 deg/s at 9.65 m/s, a sideways push of 4.3 m/s². The gravity taken is 10.87 m/s² with 4.1 sideways, so the up it believes leans about 23 degrees, while it starts sure of gravity to 0.5 m/s². This also explains the floor found 2.8 m below the camera (KITTI's camera is about 1.65 m above the road).

So F-23 has three causes on KITTI, all from starting in motion: the follower (fixed by seeding), the first speed (fixed by following again), and the first gravity (open).

## Third fix, option 1 tried (Abdullah: "GO with option 1")

`start_in_motion.py`: after our own motion's first refresh that is taken, gravity is set again from the readings so far as turn rate x speed - what the accelerometer felt, its uncertainty goes back to the start value, and the floor and ceiling are searched again. With the seeded follower and following again. Tables in `start_in_motion_own/`; the motion as in `src/` over the same drive in `frozen_own/`.

| Whole drive 01, 1,100 pairs | Our motion as in `src/` | With the three fixes |
|---|---|---|
| Step error, median | 360 cm | 4.0 cm |
| Step error, worst 5 percent | 1,445 cm | 9.1 cm |
| Speed off, median | 9.3 m/s | 0.30 m/s |
| Pictures calm | 4 percent | 97 percent |
| Refreshes taken | 5 percent | 80 percent |

The worst pair with the fixes (102 cm) is the first, before any fit. Following: 1 round in 311 pairs, 2 in 719, 3 in 61, 4 in 9. The whole drive took 2 min 11 s against 1 min 35 s. Still weak: the floor is trusted in 1 percent of pairs and its height drifts; the motion holds without it.

`own_picture.py`: the test at 50 s with our motion as in `src/` (`own_frozen_050.00s.jpg`: says 1.52 m, true 2.60; 660 of 1,277 corners called moving, both rails and the road dashes) and with the fixes (`own_fixed_050.00s.jpg`: 2.61 m; 50 of 1,122). Risk seen in the second picture: the car ahead, rightly red before, keeps almost no corners. The seeded follower looks where a still point would land, so a corner on a moving car can be lost and never tested. `viode_check.py` measures that on VIODE's answer key (output in `viode_check.txt`), with a third follower, `hybrid`: seeded, and the repo's follower for the corners the seeded one loses.

### Moving cars: the seeded follower loses them; a fallback within reach keeps them

`viode_check.py` (true motion, VIODE's answer key; `viode_check.txt`):

| | Moving-car points caught | Recall | Still flagged per 100 |
|---|---|---|---|
| Parking lot mid, plain | 99,438 | 0.838 | 2.1 |
| Parking lot mid, seeded | 49,381 | 0.712 | 1.5 |
| Parking lot mid, hybrid | 98,920 | 0.823 | 1.9 |
| City high, plain | 72,981 | 0.842 | 0.8 |
| City high, seeded | 39,354 | 0.691 | 0.5 |
| City high, hybrid | 72,451 | 0.794 | 0.7 |

Seeded alone halves the car points caught: it looks where a still point would land, so a corner on a car is lost. The hybrid (the repo's follower for every lost corner) keeps them, but on KITTI (`hybrid_kitti.py pairs`) it brings back rail calls: still corners called moving at 0.21, 20, 35, 50 s are 119, 282, 100, 330 (plain 137, 314, 262, 582; seeded 57, 82, 47, 57). The leak is the nearest rail corners: a still point there jumps over 100 px, the seeded search loses it, and the repo's follower lands on a look-alike.

`reach_hybrid.py`: the repo's follower only for lost corners whose still landing spot is within 30 px (`FALLBACK_REACH_PX`); farther, the corner is dropped. KITTI, true motion: 113, 169, 48, 64 (50 px: 118, 169, 54, 72). The calls above seeded's at 0.21 and 20 s sit on cars that move (20 s: the dark car in the next lane and the silver car passing on the right, `seeded_reach50_020.00s.jpg`); rails, dashes and verges stay still (`seeded_reach30_000.21s.jpg`, `seeded_reach30_050.00s.jpg`).

Reach checked both ways (`reach_hybrid.py`; VIODE output in `reach_hybrid_viode.txt` for 30 px and `reach50_viode_parking_lot_mid.txt` for 50 px):

| Follower | KITTI, true motion: still corners called moving at 0.21 / 20 / 35 / 50 s | Parking lot mid: car points caught (under 5 m) | Still flagged per 100 |
|---|---|---|---|
| plain (repo) | 137 / 314 / 262 / 582 | 99,438 (about 90,170) | 2.1 |
| seeded | 57 / 82 / 47 / 57 | 49,381 | 1.5 |
| fallback within 30 px | 113 / 169 / 48 / 64 | 88,838 (79,992) | 1.9 |
| fallback within 50 px | 118 / 169 / 54 / 72 | 97,186 (88,276) | 1.9 |
| fallback within 80 px | 118 / 171 / 64 / 233 | not run | |

The loss at 30 px is in cars nearer than 5 m beside the drone, where a still point would move over 30 px; the rail leak on KITTI starts between 50 and 80 px. 50 px keeps 98 percent of parking lot mid's caught car points and nearly all of KITTI's rail fix. City high at 30 px: 69,066 caught against 72,981 plain; not run at 50 px.

Our own motion over the whole drive with all three fixes and the 30 px fallback for the corners handed to the test (`reach_hybrid_own/`): step error median 4.0 cm, worst 5 percent 13.7 cm; speed off median 0.29 m/s; calm 91 percent, refreshed 71 percent. Not run at 50 px.

## The port (D-44, Abdullah's "Go")

Ported to `src/`: `motion_gate/point_test.py` (`landing_px`; `followed` with a seed, the seeded search with no shrunk levels, the old follower for lost corners within `FALLBACK_REACH_PX` = 50; `point_motions(..., refit)` follows again up to 4 rounds), `motion_gate/camera_motion.py` (`refit = None` on every motion), `ours/own_motion.py` (`refit` = the fit; gravity set again after the first refresh taken), `ours/window_test.py` (each of the 5 pictures' steps seeded), and the callers in `region_score.py`, `region_gate.py`, `chained_own_motion`. The notebook's following cell mirrors it; every code cell of the notebook runs.

`verify_port.py`: with the reach at 30 px the port gives the probe's table (`reach_hybrid_own/`) on all 1,100 pairs, every column equal. At the port's 50 px (`port_reach50/`): step error median 4.6 cm, worst 5 percent 25.3 cm (30 px: 4.0 and 13.7). The difference is one stretch, 23.5 to 33.5 s: our motion runs about 7 percent fast from 18.5 s in both, the 30 px run recovers with calm refreshes, the 50 px run does not, because the wider fallback admits look-alike matches of fast still corners, they are called moving, and the share goes over the 10 percent calm limit (calm 78 against 91 percent of pairs). `viode_own.py` checks VIODE's own motion at both reaches (`viode_own.txt`).

`viode_own.py` (VIODE, our own motion after the port, pair by pair against the true motion):

| | Frozen, 2026-10-17 | Port, 50 px | Port, 30 px |
|---|---|---|---|
| Parking lot mid: median / worst 5% / max | 0.39 / 1.28 / 8.98 cm | 0.39 / 1.13 / 2.13 cm | same |
| Parking lot high: median / worst 5% / max | worst 5% 1.11 cm (floor probe) | 0.38 / 0.99 / 1.40 cm | same |
| City high: median / worst 5% / max | 2.90 / 23.78 / 32.65 cm | 2.81 / 24.56 / 33.58 cm | 2.76 / 23.25 / 31.95 cm |

The parking lot holds and its worst pairs improve; city high stays as rough as before (F-18). `s3_after.py` reruns the S3 probe of 2026-10-23 unchanged on the port at 50 and 30 px (`s3_after_reach50/`, `s3_after_reach30/`).

### S3 again after the port (`s3_after.py`, whole drive 01, our own motion, no SLAM)

| Hidden share of each picture (no labels: moving cars count as still) | 2026-10-23, before | Port, 50 px | Port, 30 px |
|---|---|---|---|
| Dynam-SLAM's test: average / worst | 12.2% / 23.1% | 3.3% / 8.8% | 2.9% / 6.7% |
| Ours, 1 pair: average / worst | 56.2% / 91.3% | 10.6% / 39.0% | 8.1% / 38.6% |
| Ours, 5 pictures: average / worst | 62.3% / 95.7% | 25.4% / 69.6% | 20.5% / 65.1% |
| Ours, 5 pictures: pictures over 20% | 1,078 of 1,097 | 654 | 497 |

At 35 s (`s3_after_reach50/pictures/kitti_odometry_01_035.04s_window.jpg`, 16.2% hidden, was 57.4%): the 5-picture test still calls about 93 corners moving, mostly on the left guardrail (followed step by step over 5 pictures, a step can still land on a look-alike post), and F-21 spreads those few calls into a wide wedge over the verge. Next on KITTI: F-21, and the rail calls of the 5-picture test.

`region_score_reach.py` runs `src/region_score.py --motion own` at another reach into this folder; the port's 50 px runs through the experiment itself (`results/region_score_own_motion/`).

### Masks after the port (`region_score --motion own`, VIODE and EuRoC, no SLAM)

50 px: `results/region_score_own_motion/2026-10-30_110745/` (`region_score_reach50.log`). 30 px: `region_score_reach30/` (`region_score_reach30.log`); city high was not run at 30 px. Frozen: the sessions of 2026-10-17 and 2026-10-19 in `results/region_score_own_motion/`.

| 5-picture test, our own motion | Frozen | Port, 50 px | Port, 30 px |
|---|---|---|---|
| Parking lot mid: car corners left (crowded) / still corners kept / still hidden | 22.4% / 204 / 6.3% | 22.4% / 199 / 6.2% | 23.0% / 200 / 6.2% |
| City high: the same | 22.7% / 404 / 15.5% | 23.6% / 407 / 15.8% | not run |
| EuRoC (nothing moves): still hidden average / worst / pictures over 20% | 5.5% / 68.8% / 286 | 4.9% / 40.3% / 165 | 5.3% / 85.9% / 192 |

The 1-pair test on EuRoC: 1.8% / 30.0% / 49 frozen, 1.6% / 28.3% / 14 at 50 px, 1.6% / 31.2% / 14 at 30 px. On city high the 1-pair test leaves more car corners after the port (23.6% against 17.4%); the 5-picture test, the lead, does not move.

The reach: 30 px is better on KITTI (motion worst 5 percent 13.7 against 25.3 cm; 5-picture hidden share 20.5 against 25.4 percent). 50 px is better on EuRoC, the guard (165 against 192 pictures over a fifth hidden, worst 40 against 86 percent), and catches more car points on VIODE (97,186 against 88,838 on parking lot mid), though the masks barely differ (22.4 against 23.0 percent of car corners left). Abdullah kept 50 px ("ok lets go with 50").

### What the reach means, on real pictures (`reach_picture.py`, true motion)

For one pair: where each corner would land if still, what the seeded search loses, which lost corners get the old search at 30 and at 50 px, and the test's call; checked equal to `src`'s `followed` at both reaches. A scan of parking lot mid every half second (`count`) found the 30 to 50 px band empty except when a car passes close (43 to 45 s, 51 s).
- `reach_kitti_odometry_01_035.00s.jpg` and `_close.jpg`: empty highway. 6 lost rail corners between 30 and 50 px; the old search says each barely moved (a look-alike), so the test calls all 6 moving: 54 calls at 50 px against 48 at 30, all on still things.
- `reach_viode_parking_lot_mid_044.00s.jpg` and `_close.jpg`: a car fills the view, moving with the drone. 319 lost car corners between 30 and 50 px; the old search says they barely moved, which is true, and the test calls them moving: 585 car corners caught at 50 px against 267 at 30.
