# F-22 after D-44 and D-45: why the 5-picture test still calls still corners moving, 2026-10-30

Abdullah: "GO" (after keeping D-45). No change to `src/`; true camera motion; no SLAM; KITTI drive 01 at 10, 35 and 100 s, where nothing moves, so every moving call is false.

`rail_calls.py` follows the corners through the 5 pictures as `src/ours/window_test.py` does (asserted equal, step by step and in the test's result) and records whether the old search within 50 px was used at some step. For each corner called moving, KITTI's laser gives its depth at the start, and the true motion then says where a still point lands in the last picture; the call is sorted by how far off the followed spot is. `SEED_FROM=start` seeds every step from the corner's depth in the first picture instead of the depth read where it now is. Output: `rail_calls.log`, `rail_calls_<step|start>_<seconds>.jpg`.

Run in the container from this folder: `SEED_FROM=step|start PYTHONPATH=~/src:../2026-10-30_kitti_f23 python3 rail_calls.py <seconds...>`

## Results

| KITTI, true motion, 5-picture test | 10 s | 35 s | 100 s |
|---|---|---|---|
| Called moving, of tested: seed from each step (src) | 172 of 933 | 103 of 846 | 193 of 851 |
| With laser depth: followed wrong, old search used / seeded only | 0 / 32 | 5 / 20 | 8 / 60 |
| Off where a still point lands, median (seeded only) | 15.8 px | 34.1 px | 17.2 px |
| Control: corners called still, off median | 3.4 px | 3.6 px | 3.4 px |
| Called moving, of tested: seed from the first depth | 126 of 873 | 50 of 789 | 130 of 746 |

## Reading

- The false calls lie along the guardrails and on lane markings (`rail_calls_step_035.00s.jpg`). Where the laser reaches, every one was followed to the wrong spot, sliding along the rail or the line by tens of pixels; corners called still are off by about 3.5 px, which is the measure's own noise (the laser is sparse, 2 px neighbourhoods, 0.5 s of driving).
- Mostly the seeded search alone, not the old search within 50 px.
- Most calls have no laser depth (thin rails, things above the laser's view), so the sorting covers 32, 25 and 68 of them.
- Seeding every step from the first depth removes a third to a half of the false calls: the depth read at a thin rail's current spot puts the seed off along the rail, and along an edge the search settles wherever it starts. It also follows fewer corners through all 5 pictures (961 to 901, 1,336 to 1,291, 1,325 to 1,166).
- Not checked: moving cars. A car corner's seed from its first depth drifts away from the car as it moves, so this may lose cars on VIODE. Next, if Abdullah agrees: VIODE's crowded moments with the answer key.

## Moving cars: VIODE (Abdullah: "go")

`viode_seed.py` runs both ways on VIODE's crowded moments, true motion, with the answer key, and through `region_score.picture_row` for the corners ORB-SLAM3 would find on cars after hiding (`viode_seed.log`, `<recording>_seed.csv`, `sheets/<way>/`).

| Moment | Car corners tested and called moving: each step / first depth | Car corners left after hiding (no hiding) | Still hidden |
|---|---|---|---|
| Parking lot mid 43.99 s | 564 of 585 / 113 of 131 | 21 / 25 (836) | 1.7 / 1.7% |
| Parking lot mid 45.49 s | 401 of 421 / 156 of 178 | 46 / 406 (469) | 27.1 / 3.7% |
| Parking lot mid 46.64 s | 450 of 465 / 208 of 223 | 34 / 40 (487) | 4.1 / 2.0% |
| Parking lot mid 50.99 s | 422 of 422 / 102 of 102 | 45 / 336 (380) | 13.1 / 3.4% |
| Parking lot high 17.95 s | 130 of 130 / 128 of 129 | 16 / 19 (142) | 5.1 / 5.0% |
| City high 31.07 s | 97 of 98 / 7 of 9 | 728 / 738 (774) | 2.0 / 0.9% |
| City high 31.37 s | 294 of 294 / 131 of 143 | 127 / 473 (1010) | 15.8 / 11.7% |
| City high 54.91 s | 77 of 83 / 23 of 36 | 533 / 598 (615) | 14.8 / 13.4% |

Seeding from the first depth loses the cars: most car corners are no longer followed through the 5 pictures, and at 45.49 s, 50.99 s and 31.37 s ORB-SLAM3 would see 300 to 360 more car corners. The likely reason, not measured: the fallback's reach is judged from the seed, and a seed from the first depth sits where the car would be had it stood still, which drifts away from the car each step, past 50 px. Not usable as it is. A possible mix, not tried: seed from the first depth, but judge the old search's reach from the step, as now.

## The mix (Abdullah: "Try one mix ok")

Seeded from the first depth; the old search's reach judged from the step's seed, as in src. `SEED_FROM=mix` in `rail_calls.py` (`rail_calls_mix.log`, `rail_calls_mix_<seconds>.jpg`), way `mix` in `viode_seed.py` (`viode_seed.log` and the CSVs now hold all three ways).

| | Now (each step) | First depth | Mix |
|---|---|---|---|
| KITTI false calls at 10, 35, 100 s | 172, 103, 193 (468) | 126, 50, 130 (306) | 130, 70, 136 (336) |
| VIODE car corners left after hiding, 8 crowded moments, sum | 1,550 | 2,635 | 1,635 |

Per VIODE moment (car corners left, now / mix): parking lot mid 43.99 s 21 / 20, 45.49 s 46 / 44, 46.64 s 34 / 40, 50.99 s 45 / 64; parking lot high 17.95 s 16 / 19; city high 31.07 s 728 / 687, 31.37 s 127 / 232, 54.91 s 533 / 529. Still world hidden about the same.

The mix keeps most of the cars (5 percent more car corners left over the 8 moments, most of it city high 31.37 s) and removes 28 percent of KITTI's false calls (first depth alone: 35 percent). Not checked: whole recordings, our own motion, EuRoC.

Abdullah, 2026-10-31: "move on right now we will revisist if needed". Nothing ported; the mix is the candidate if F-22 comes back.
