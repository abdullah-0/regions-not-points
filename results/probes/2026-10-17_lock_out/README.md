# Probe: fix B only on a lock-out (2026-10-17, F-15, D-34)

Scratch probe for the F-15 fix. In the frozen own motion (D-32), fix B widened the speed uncertainty and took a layer fit whenever it disagreed with the prediction. On all four parking lot flights it only ever did that to one rough fit right after good refreshes, never in a lock-out (frozen table `../2026-10-17_floor_layer/floor_motion_pairs_*_current_layered.csv`, column `widened`). On parking lot mid at 46.39 and 46.44 s it took fits 7.1 and 9.7 cm off, and our motion jumped to 9 cm off. The fix in `src/ours/own_motion.py`: fix B acts only after `LOCK_OUT_PAIRS` (10) refused fits in a row.

The reading of the result is in the workspace's `docs/tasks/motion_gate_tasks.md`, in the F4-T3 handoff.

## Scripts

Run inside the `uav` container, fed on stdin:
`docker exec -i -w /tmp uav bash -c 'source /opt/ros/jazzy/setup.bash && python3 - <flights>' < motion_check.py`

| Script | Arguments | What it does | Writes |
|---|---|---|---|
| `motion_check.py` | flights | Runs `src/ours/own_motion.py` through the repo's `tested_pairs` and compares every pair's error with the frozen version | `pairs_<flight>.csv`, `check_<flight>.txt` |

## Result in one line each

- Parking lot mid: worst pair 2.09 cm (frozen 8.98), pairs over 2 cm 2 (29), no widening (4), longest run of refused fits 1.
- Parking lot high: worst pair 1.41 cm (6.14), pairs over 2 cm 0 (18), no widening (5), longest run 2; 17 to 30 s unchanged, so the F-13 lock-out does not return.
- Left open on mid: 46.6 to 47.5 s, rough ceiling fits that pass the check pull our motion to 2.0 cm off.
