# F-20 1a in the repo, 2026-10-23 (D-37)

Fix 1a is now in `src/ours/`: `without_clamp` in `regions.py` turns a disparity at the end of the search (63 px) into no depth. The depth pieces (`region_decision`) and the 5-picture test (`window_motions`, its first and last picture) use it. Our own motion, Dynam-SLAM's test, and the stereo matcher are unchanged. The 1-pair version of our method shares the depth pieces, so it changes too; it is not in the paper's table.

`verify_port.py` runs the repo code beside the probe's v2 (the frozen copies in `2026-10-20_f20_cause1/code_before_fix/`, fed frames with the clamp removed), in one loop with one own motion, and compares the masks pixel for pixel. It also compares the still world hidden per picture with the v2 column of the sweep of 2026-10-21.

Run in the container: `PYTHONPATH=~/src:~/results/probes/2026-10-20_f20_cause1 python3 verify_port.py <recording> .`

| Recording | Pictures | Masks differ from v2 | Still share differs from the sweep | Still world hidden |
|---|---|---|---|---|
| EuRoC MH_01_easy | 3,634 | 0 | 0 | 5.00 %, 190 pictures over 20 % |
| Parking lot mid | 1,188 | 0 | 0 | 6.35 %, 115 pictures over 20 % |

The other seven VIODE flights have no clamped pixels (sweep of 2026-10-21), so their masks are the frozen ones.
