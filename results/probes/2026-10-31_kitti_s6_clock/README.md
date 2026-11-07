# S6: drive 0047's IMU clock, 2026-10-31

D-38: each KITTI drive's IMU offset is measured before it is set. These are the two checks of `2026-10-22_kitti_s2/`, copied with only the recording (`datasets/kitti/drive_0047/`, converted with no offset) and the IMU folder changed. `check_imu.py` also splits its 5-picture check by 30 s windows up to the drive's own length (drive 01's fixed four windows ran past this 87 s drive). No change to `src/` here.

Run in the container from this folder: `PYTHONPATH=~/src python3 check_imu.py`, then `check_clock.py` (40 s). Logs: `check_imu.log`, `check_clock.log`.

| Check | Best IMU clock shift | At 0 ms / at best |
|---|---|---|
| Turn between picture pairs, IMU against the true path | +45 to +50 ms | median 0.0211 / 0.0120 deg |
| Camera's turn from the pictures alone (832 pairs, 354 corners median), against the IMU | +50 ms | median 0.0853 / 0.0798 deg |
| The unit's own orientation output against its gyro | +50 ms | median 0.0197 / 0.0102 deg |
| Pictures against the true path, path clock slid | flat, -40 to +50 ms | 0.081 to 0.084 deg |
| Move over 5 pictures, IMU from the true speed | no change, 0 or +50 ms | median 5.19 / 5.17 cm; gravity 9.808 m/s² |

As on drive 01: the IMU readings run 50 ms late and the true path does not, though both come from the same unit (its orientation output is on time, its rates are late). Set to 50 ms in `IMU_LATE_MS` (logged under D-38). Converted again into a scratch folder: only `imu0/data.csv` changes, every stamp exactly 50 ms earlier, readings equal.

The 5-picture move error is 5 cm here against 0.7 to 1 cm on drive 01: drive 01's true path is KITTI's odometry poses, this one the GPS/IMU record nearest each picture (up to 5 ms off it, 1.7 cm slip median).
