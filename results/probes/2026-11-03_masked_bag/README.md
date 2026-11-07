# M8 step 1 (D-54): the masked bag, 2026-11-03

`src/masked_bag.py` copies a VIODE bag and puts a masked recording's pictures in place of `/cam0/image_raw` and `/cam1/image_raw`, so DynaVINS, which reads only bags, sees our masks. `check.py` checks one such bag against the bag it copies and the masked recording (no change to `src/`).

Masks: `session.sh run region_gate.py --test window --motion own --keep --runs 0 --only viode_parking_lot_mid`, kept in `results/region_gate_window_own_motion/2026-11-03_144327/runs/_recordings/`.

Run in the container from this folder: `PYTHONPATH=~/src python3 check.py BAG_FILE MASKED_RECORDING_FOLDER MASKED_BAG_FILE out`.

The masked bags are in `results/masked_bags/2026-11-03/parking_lot/`. Parking lot high passes the same check (1,688 of 2,384 pictures changed; `out_high/sheet.jpg`: the blue car at 15 s, the green car at 44 s).

Result on parking lot mid:

- All 28,616 messages in the same order and at the same bag time in both bags.
- All 26,232 non-picture messages (IMU, true path, the label pictures) byte for byte the same.
- All 2,384 camera pictures keep every field but the pixels; 1,358 have changed pixels, the rest had nothing hidden.
- 10 of 10 sample pictures (both cameras at 2, 15, 30, 44 and 57 s) equal the masked recording, pixel for pixel.
- `out/sheet.jpg`: the left picture at 15, 44 and 57 s, original beside the masked bag's. The green car at 44 s is blurred; the small blurred patches at 15 and 57 s are our method's own false hides, already in the masks. Colours are not swapped (the bag holds `rgb8`, our recordings BGR).
