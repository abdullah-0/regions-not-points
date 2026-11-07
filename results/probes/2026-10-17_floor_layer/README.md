# Probe: the floor and ceiling as the root of trust (2026-10-17, D-31)

Scratch probes for D-31: the floor, found with the gravity the IMU feels and remembered, as the base layer that separates objects and, with the ceiling, as the root of trust for our own camera motion. The frozen result (D-32) is ported to the repo as `src/ours/layers.py` and `src/ours/own_motion.py`. The reading of every result is in the workspace's `docs/tasks/motion_gate_tasks.md`, under F4-T2, from "D-31 step (a)" to "Our own motion frozen", and the handoff at the top of F4-T3.

## Scripts

Run inside the `uav` container, fed on stdin:
`docker exec -i -w /tmp uav bash -c 'source /opt/ros/jazzy/setup.bash && python3 - <arguments>' < <script>`

| Script | Arguments | What it does | Writes |
|---|---|---|---|
| `floor_layer.py` | `[flight] [found or remembered] [times in s]` | Step (a): floor, ceiling, and the objects on the floor on real pictures, true camera pose | `floor_layer_*.jpg` (six-panel sheets), `floor_layer_summary*.csv` |
| `floor_motion.py` | `[flight] [end s] variants...` | Steps (b) and (c): our own motion refreshed from layer corners. Variants: `floor_still`, `floor_all`, `trust` (fix B), `trust_near` (fixes A and B), `current` (old refresh), `layered` (the frozen rule: `trust_near` where the layers give a fit, else the old refresh). With an end time, writes to `short_checks/` | `floor_motion_pairs_*`, `floor_motion_summary_*`, `floor_motion_car_on_layer_*` |
| `failure_pictures.py` | none | Four-panel pictures of F-14, F-15, F-16 (layer corners, their height uncertainty, what fix A keeps) | `F-1*_*.jpg`, copied to `failures/pictures/` |
| `verify_port.py` | flights | Runs `src/ours/own_motion.py` through the repo's `tested_pairs` and compares every pair with the probe's `layered` table | `verify_port_<flight>.txt` |

## Results in one line each

- Step (a): at 8 s the floor layer cuts the car out of the floor piece (the car's object 95 percent car, was 9); a floor searched in each picture becomes a false floor on a car at 44 s, a remembered one does not.
- Step (b), parking lot mid: refreshed from floor and ceiling corners, the motion holds through the crowd (crowded pairs 0.88 cm against 3.23 with History).
- Step (c), parking lot high: fails (F-14 car parts pass as floor, F-13 lock-out); fixes B and A make it hold (worst 5 percent of pairs 1.10 cm).
- City: no ceiling and no sharp floor, so the layers give no fit (F-16); the frozen rule falls back to the old refresh, which is rough there (F-18, city high 23.8 cm worst 5 percent).
- The port matches the probe on every pair of parking lot mid and city high.
