# Probe: surfaces for our own camera motion (2026-10-16 to 17)

Scratch probes for step A of D-29, idea 2 (count and track surfaces). Not part of the repo's method. The reading of every result is in the workspace's `docs/tasks/motion_gate_tasks.md`, under F4-T2, from "Step A of D-29, idea 2" to "Split mixed pieces, 2026-10-17". Set aside by D-31 (the floor and ceiling), whose probes are in `../2026-10-17_floor_layer/`.

## Scripts

Run inside the `uav` container, fed on stdin, for example:
`docker exec -i -w /tmp uav bash -c 'source /opt/ros/jazzy/setup.bash && python3 - viode_parking_lot_mid history history_split' < surface_memory.py`

| Script | What it does | Writes |
|---|---|---|
| `surface_vote.py`, `surface_vote_2b.py`, `surface_vote_2c.py`, `surface_vote_2c_fair.py` | Offline votes among surfaces for the drone's motion, no motion carried between pairs | `pairs*.csv`, `summary*.csv` |
| `surface_memory.py` | Closed loop: our own motion picture pair by picture pair with tracked surfaces. Variants: `current`, `history`, `not_moving`, `history_marked`, `history_vote`, `history_split`. With a flight name first, the whole flight | `memory_pairs_*`, `memory_summary_*`, `memory_leaks_*`, `memory_census_*` (every surface in view in every pair) |

Run on the host with `python3 -I <script> .`:

| Script | Reads | Answers |
|---|---|---|
| `census_read.py` | `memory_census_*_current_history.csv` | Why no surface is known still from 10 to 20 s (F-11): one floor-and-car piece marked moving for good at 8 s |
| `split_read.py` | `memory_*_history_split_history.csv` | History against `history_split`, and the check that the History rerun equals the first run row for row |

## Results in one line each

- Counting surfaces picks the same motion as counting points; far surfaces agree with every motion.
- History (refresh only from surfaces with a still history) holds on parking lot mid, fails on high (F-11, F-12).
- `history_split` fixes F-11 but lets F-12 drive the lock-on on mid.
