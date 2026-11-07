# F-20 cause 1 probe, 2026-10-20

Cause 1 of F-20: on EuRoC's first 20 s the drone sits on the ground with the cameras closer to a net and a plank than stereo depth can reach (0.75 m on EuRoC with the 64 px search, 0.29 m on VIODE). Wrong distances make still corners look moving.

Abdullah, 2026-10-20: "fix F-20 starting with cause 1". The fix changes the frozen method, so a decision is logged before `src/` changes. This probe comes first and changes nothing in `src/`.

1. `near_depth.py`: mirrors `src/region_score.py --motion own`. One row per tested corner of the 5-picture test (its distance in both pictures, how much depth lies around it, the size of its depth piece, called, voted, on a car) and one row per picture. Output in `data/`.
2. `compare.py`: corners called moving on EuRoC 0 to 20 s (all still world) beside those on parking lot mid, on cars (right) and off cars (wrong).

3. `pictures.py`: hidden share per picture beside how much of it has depth.
4. `variants.py`: the region step rerun two ways beside the frozen method. v1: a corner with a clamped disparity is not tested. v2: clamped pixels count as no depth in our method (the test and the depth pieces); our own motion unchanged.
5. `sheets.py`: stage sheets, frozen and v2, at 10.30, 16.50 and 19.55 s, in `sheets/`.
6. `residual.py`: where the 5-picture motion puts far corners (beyond 2 m) against where they were followed, our own motion and the true motion.

## Findings (2026-10-20)

- The probe reproduces `region_score_own_motion/2026-10-19_152139` picture for picture on EuRoC 0 to 20 s.
- A distance cut does not work: false calls on EuRoC sit at about 1.15 m, right calls on parking lot mid's cars at about 1.3 m. Nor does the share of a picture with depth: parking lot mid has as little (sky).
- The clamp: a surface nearer than the search reaches gets a disparity of exactly 63 px. 23 percent of EuRoC's false calls in 0 to 20 s sit on it; on parking lot mid, 0 of 801,060 corners do.

  | EuRoC 0 to 20 s, 375 pictures | Still world hidden, average | Worst | Pictures over 20 % |
  |---|---|---|---|
  | frozen | 19.07 % | 45.8 | 178 |
  | v1 | 15.48 % | 42.4 | 108 |
  | v2 | 14.66 % | 42.5 | 92 |

  Parking lot mid, 1,188 pictures: the same with all three (still world 6.35 percent, cars 71.09 percent).
- Best case at 16.50 s: the planks under the camera are clamped and hidden whole; v2 takes it from 26.4 to 5.6 percent.
- What v2 leaves: at 19.55 s (42.5 percent) the far hall has good depth, yet 177 of 214 far corners are called moving. Our own motion turns right (within 0.02 deg of the true motion) but its shift drifts during the shaking before take-off: far corners land 3 to 8 px off at 14.2, 18.5 and 19.55 s (0.9 px at 30 s). With the true motion they land within 0.2 px, yet the true motion still hides 11 to 31 percent each second of 0 to 19 s.
- Recorded in F-20 of `failures/failures.toml`.

## Sweep, 2026-10-21 (D-37)

7. `masks_all.py`: frozen against v2 over each whole recording, our own motion, counting the pictures whose masks differ. A flight with identical masks needs no new ORB-SLAM3 runs. Output in `sweep/`. The files as frozen are in `code_before_fix/`.

| Recording | Pictures | Masks differ | Still world hidden, frozen to v2 | Pictures over 20 %, frozen to v2 |
|---|---|---|---|---|
| EuRoC MH_01_easy | 3,634 | 582 | 5.54 to 5.00 % | 286 to 190 |
| Parking lot mid | 1,188 | 1 | 6.35 % both | 115 both |
| The other seven VIODE flights | 1,188 or 1,324 each | 0 | unchanged | unchanged |

On VIODE only parking lot mid has clamped pixels (2 pictures). `src/` was not changed after the sweep, and ORB-SLAM3 was not run on EuRoC with v2 (state on 2026-10-22).
