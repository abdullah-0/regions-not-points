# S6: the tracking release's 3D boxes on drive 0047's raw pictures, 2026-10-31

Abdullah chose raw 2011_10_03_drive_0047 (KITTI tracking 0020) for S6 (D-47). Before any answer key is built on its boxes, this checks that they land on the vehicles in the raw left pictures. No change to `src/`.

`boxes.py` reads the boxes from `datasets/kitti/tracking/training/label_02/0020.txt` and the GPS/IMU path from the raw synced drive. With no arguments it compares the raw GPS records with the tracking release's and prints each second's own speed and box counts. With picture numbers it draws every box on the left grey picture through `P_rect_00`, orange if moving in that picture, blue if still, grey if seen in one picture only. Moving (D-47, Abdullah's choice): faster than 1 m/s in the world over the second around the picture (5 pictures before, 5 after, the pictures' own time stamps). Output: `sheets/boxes_<picture>.jpg`.

Run in the container from this folder: `PYTHONPATH=~/src python3 boxes.py` (survey), `PYTHONPATH=~/src python3 boxes.py 30 220 482 820` (sheets).

## Results

- The raw drive is tracking 0020: all 837 GPS records equal, largest difference 0.
- The boxes land on the vehicles in all five sheets (3, 8, 22, 48 and 82 s), near and far, so the tracking labels need no conversion to the raw pictures (the calibration files are equal, D-47).
- The drive is a motorway in a traffic jam, not a city street. For the first 16 s the car moves at 9 to 21 km/h inside a stream of 11 to 14 moving vehicles a picture, with almost nothing still in the boxes. From 17 to 63 s it runs at 20 to 53 km/h beside a left lane that stands in the jam. From 64 to 78 s it is at about 50 km/h with 3 vehicles ahead. It ends on an exit ramp, stopped at a traffic light from 81 s.
- First drawn with a whole-track rule (moving if it ever travels over 2 m): it mislabels moments, as the car ahead standing at the light with us at 82 s was orange since it drove earlier. Abdullah chose a per-picture rule (D-47); the sheets now in `sheets/` use it.
- Per picture, 1 m/s: of 6,845 boxes over all pictures, 5,303 moving, 1,540 still, 2 seen in one picture only. Still boxes read 0.20 m/s median (95th percentile 0.90), the cars at the light 0.1 m/s, so the measure's own noise is well below the cut.
- The cut is touchy where the jam creeps: 889 boxes (13 percent) read 0.6 to 1.5 m/s. The left lane is still at 22 s (0.4 to 0.7 m/s) and moving at 48 s (1.2 to 1.4 m/s). Suggested to Abdullah: report the score at 1 m/s and show it beside 0.5 and 2 m/s; the rule itself is unchanged.
