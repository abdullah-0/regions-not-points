# KITTI drive 01 after D-38, 2026-10-23

D-38: `src/kitti.py` moves drive 01's IMU stamps 50 ms earlier (`IMU_LATE_MS`). Drive 01 was converted again into `datasets/kitti/odometry_01/`; against the conversion of 2026-10-22 only `mav0/imu0/data.csv` differs, each stamp exactly 50 ms earlier.

The two checks of `2026-10-22_kitti_s2/` were run again, unchanged, on the new conversion. Logs here.

Run in the container, from `2026-10-22_kitti_s2/`: `PYTHONPATH=~/src python3 check_imu.py`, then `check_clock.py`.

| Check | 2026-10-22, as stamped | 2026-10-23, after D-38 |
|---|---|---|
| Turn between picture pairs, IMU against the true path | best at +50 ms, median 0.0213° (0.0421 at 0) | best at 0 ms, median 0.0213°, worst 0.18° |
| Camera's turn from the pictures alone, against the IMU | best at +50 to +60 ms, median 0.0790° | best at 0 ms, median 0.0790° |
| The unit's own orientation output against its gyro | best at +50 ms, median 0.0209° | best at 0 ms, median 0.0209° |
| Move over 5 pictures, IMU as stored | median 1.01 cm | median 0.70 cm, 95 % 8.26 cm |
| Gravity fitted | 9.809 m/s² | 9.809 m/s² |

The picture check against the true path is unchanged (the poses keep their stamps): flat from -20 to +20 ms. The S2 stop point passes: the IMU now lines up with the true path and the pictures as stored.
