# Masked VIODE bags, 2026-11-03 (D-54, M8)

Copies of VIODE's parking lot bags with our masks over both cameras' pictures, written by `src/masked_bag.py`, laid out as `datasets/viode/bags` so `session.sh rival --bags results/masked_bags/2026-11-03 ...` plays them.

| Bag | Masks (`region_gate.py --test window --motion own --keep --runs 0`) | Hidden, mean |
|---|---|---|
| `parking_lot/2_mid.bag` | `results/region_gate_window_own_motion/2026-11-03_144327/runs/_recordings/viode_parking_lot_mid` | 9.37 percent |
| `parking_lot/3_high.bag` | `results/region_gate_window_own_motion/2026-11-03_152518/runs/_recordings/viode_parking_lot_high` | 11.24 percent |

The same masks as the "ours" ORB-SLAM3 sessions of 2026-11-02 and 2026-11-03. Checked in `results/probes/2026-11-03_masked_bag/`.
