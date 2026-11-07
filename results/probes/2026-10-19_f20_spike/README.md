# F-20 spike, 2026-10-19

Why still world gets hidden on EuRoC (F-20) and, more mildly, on city by day high (F-18).
Abdullah's terms: no code changes in `src/`; any exploration code lives here.

1. `src/region_score.py --motion own`, unchanged, on EuRoC and city by day high: every picture scored, no SLAM.
2. The worst pictures as stage sheets (`--at`), from the same script.
3. Extra analysis scripts, if any, in this folder.

Findings go to F-20 in `failures/failures.toml` and to the F4-T3 handoff.

## Findings (2026-10-19)

- `where_hidden.py` on the own-motion scores (`results/region_score_own_motion/2026-10-19_152121` city high, `_152139` EuRoC) and on the true-motion scores of 2026-10-16 (rows cut into `true_motion_*` here).
- City high: the extra hiding is our own motion. It follows a vehicle filling the view (26.83 s: 310 moving, 5 still, against 12 and 303 with the true motion) and does not recover after the crowd (62 s: 39 against 0.8 percent). Sheets: `results/region_score/2026-10-19_153606`, `results/region_score_own_motion/2026-10-19_153621`.
- EuRoC: the true motion hides the same, so it is the test on real pictures. First 20 s on the ground: cameras too close for stereo depth (10.3 s: 773 of 1,200 corners without depth). In flight: corners on thin railings at depth edges (78.2 s). Hiding follows turn rate (r = +0.52) more than shake. Sheets: `results/region_score/2026-10-19_155146`.
- Recorded in F-18 and F-20 of `failures/failures.toml`.
