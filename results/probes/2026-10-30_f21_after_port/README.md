# F-21 after the D-44 port: the share rule again, 2026-10-30

Abdullah kept the fallback reach at 50 px ("ok lets go with 50"), then F-21 is next. The probe of 2026-10-23 (`../2026-10-23_f21_reach/`, README there) is run again unchanged on the ported `src/`, from this folder so its outputs stay apart: true camera motion, no SLAM, the same ten moments. `run.log` has the printed tables; `<recording>_reach.csv` and `sheets/<variant>/` as before.

Run in the container from this folder: `PYTHONPATH=~/src:~/results/probes/2026-10-23_kitti_s3 python3 ../2026-10-23_f21_reach/reach.py <recording> <seconds...>`

## Results

KITTI drive 01, share of the picture hidden by the 5-picture test (no labels, so all of it still), 2026-10-23 before the port / now:

| Moment | frozen | reach 20 | share 20 |
|---|---|---|---|
| 10 s, under a bridge | 25.9 / 35.6 | 6.2 / 12.1 | 6.2 / 12.1 |
| 20 s, two cars overtaking | 37.9 / 26.2 | 10.3 / 9.7 | 10.3 / 9.7 |
| 35 s, empty highway | 38.0 / 31.8 | 14.2 / 12.3 | 14.2 / 12.3 |
| 50 s, a car ahead | 51.5 / 31.8 | 19.1 / 14.7 | 51.5 / 14.7 |
| 100 s, a curve | 40.2 / 38.5 | 9.8 / 16.4 | 9.8 / 16.9 |

VIODE, corners left on moving cars after hiding (lower is better) and still world hidden, now:

| Moment | frozen | reach 20 | share 20 |
|---|---|---|---|
| Parking lot mid 43.99 s | 21 (1.7%) | 251 (0.8%) | 21 (1.7%) |
| Parking lot mid 45.49 s | 46 (27.1%) | 142 (4.2%) | 46 (27.1%) |
| Parking lot mid 46.64 s | 34 (4.1%) | 63 (3.8%) | 34 (4.1%) |
| Parking lot high 17.95 s | 16 (14.0%) | 16 (5.1%) | 16 (5.1%) |
| City high 31.37 s | 127 (15.8%) | 756 (1.3%) | 127 (15.8%) |

Before the port city high 31.37 s left 290 car corners (frozen and share 20); now 127.

## Reading

- The share rule now fixes all five KITTI moments, 50 s included (51.5 to 14.7): the right guardrail no longer gives the big road piece a moving majority.
- VIODE's crowded pictures stay exactly as frozen under the share rule, as on 2026-10-23; parking lot high hides less still world (14.0 to 5.1 percent) at no cost in car corners.
- What KITTI still hides is round patches around the test's own moving calls on bushes, road dashes and guardrails (`sheets/share_20/kitti_odometry_01_009.95s_window.jpg`, `..._100.03s_window.jpg`), not spread over a piece. That is F-22's remainder: the 5-picture follower can still land on a look-alike.
- 10 s and 100 s hide more than before the port (6.2 to 12.1, 9.8 to 16.9 with the share rule). Not measured why.
- Not yet checked: whole flights (KITTI drive, VIODE flights, EuRoC), our own motion, SLAM. The share rule changes the frozen method, so a decision comes first.

## After D-45 (Abdullah: "ok")

- `port_check/`: the code (the script's `frozen` variant, now the share rule) equals `share_20` at KITTI 50 s and city high 31.37 s.
- `s3_share/` (`s3_after.py 50 s3_share`, `s3_share.log`): KITTI drive 01, own motion, ours with 5 pictures 12.6 percent hidden on average (25.4 after D-44), 124 pictures over a fifth (654).
- `region_score_share.log`, session `results/region_score_own_motion/2026-10-30_172153/`, against `2026-10-30_110745` (D-44), 5-picture test, own motion:

| | Car corners left, crowded | Still corners kept | Still hidden average | Pictures over 20% |
|---|---|---|---|---|
| Parking lot mid | 22.4 / 22.4% | 199 / 203 | 6.2 / 3.2% | 106 / 52 |
| City high | 23.6 / 32.4% | 407 / 378 | 15.8 / 10.6% | 436 / 242 |
| EuRoC | | | 4.9 / 3.4% | 165 / 59 |

- `city_high_loss/` (`old_and_new.py`, true motion): city high's loss sits in 4 of 34 crowded pictures (31.02, 31.07, 31.12, 54.91 s); with the true motion the share rule loses the truck at 31.02, 31.07 and 54.91 s too, so the rule is the cause, not our motion. The truck and the building behind it are one depth piece, under half of it called moving (F-24).
