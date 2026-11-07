# F-25: why our own motion is too sure of its speed on KITTI drive 01, 2026-10-31

Abdullah: "Probe our own motion's speed." Pair by pair, true path beside it, no SLAM. No change to `src/`.

## Scripts

Run in the container from this folder with `PYTHONPATH=~/src` (and `:../2026-10-30_kitti_f23` for `depth_moves.py`); the summaries with any Python 3.

- `speed_fits.py <end s> <out csv>`: steps our own motion through the pairs as `src` does and records the fit it is offered, whether it took it, and the innovation score. Beside it, four fits from the pictures alone, each with a wide prior so our guess flags nothing: B seeded from our guess (`src`'s follower), C seeded from the true motion, D no seed (the old follower, 3 levels), E as D without the clamped depths. Output `fits_to_6s.csv`, `fits_to_35s.csv`; it reproduces the D-44 port check's steps (1.467 m at 5.70 s in both). `summary.py` gives each way's length against the true step per stretch: `summary_to_35s.log`.
- `depth_moves.py <seconds...>`: for corners followed with the true motion, how far each comes toward the camera by our stereo, by KITTI's laser, and by the true path, and the disparity offset that would explain stereo against laser: `depth_moves.log`.
- `floor_variant.py <floor m> <end s> <bridge s> <out csv>`: sets the fit's shift floor (`FIT_SHIFT_FLOOR_M`, 5 mm in `src`) in this process only and makes our masks as `region_gate.py --test window --motion own` does, from the start to 29 s; records our own motion per pair and the hidden share per picture from 21 s. `floor_summary.py`: `floor_summary.log`. With 5 mm it gives S5's masks: 77 pictures, largest difference 0.05 points.

## Results

How much longer than the true step each comes out, median per pair (`summary_to_35s.log`):

| Seconds | Our guess | Fit offered (`src`) | B seed ours | C seed true | Fits taken |
|---|---|---|---|---|---|
| 0 to 4 | +8.6% | +7.3% | +7.8% | +7.7% | 26 of 36 |
| 4 to 8 | +4.6% | +4.2% | +4.2% | +4.1% | 34 of 39 |
| 8 to 12 | +3.4% | -1.0% | -0.9% | -0.9% | 9 of 38 |
| 12 to 16 | +4.0% | -4.6% | -5.1% | -5.0% | 0 of 39 |
| 16 to 35 | +5.6 to +9.1% | -0.7 to -2.0% | -1.0 to -8.9% | -0.9 to -8.2% | 4 of 183 |

D (no seed) agrees with B and C to 8 s (+10.1, +4.1 percent) and fails at speed from 16 s (-33 to -85 percent: the old follower takes the next post, F-22). E equals D: the clamped depths change nothing.

Fit floor variants, 0 to 29 s (`floor_summary.log`):

| Floor | Speed error, 0 to 8 s | 8 to 21 s | 21 to 29 s | Claimed sigma on the bridge | Fits taken on the bridge | Bridge hidden | Pictures over a fifth |
|---|---|---|---|---|---|---|---|
| 5 mm (`src`) | +0.76 to +0.92 m/s | +0.73 to +1.57 | +1.63 | 0.42 m/s | 3 of 77 | 37.9% | 70 |
| 2 cm | +0.85 to +0.87 | -1.24 to -0.05 | -0.25 | 0.09 | 71 of 77 | 8.4% | 1 |
| 5 cm | +0.87 to +0.91 | -1.07 to +0.13 | -0.30 | 0.14 | 73 of 77 | 8.4% | 2 |

The true motion hid 13.1 percent there (`../2026-10-31_kitti_bridge/`).

## Reading

- **The fits are not following the guess.** Seeded from our guess or from the true motion, the pictures give the same length (B and C within 0.5 points, 0.7 at 16 to 20 s and 1.2 at 28 to 32 s). So the seeded follower of D-44 is not the cause.
- **In the first 8 seconds the pictures themselves say the car moves 4 to 10 percent farther than it does.** Every way agrees, the unseeded one included. Our stereo depth there reads farther than the laser by about 1 to 2 px of disparity (`depth_moves.log`, 3 to 34 corners per band, the laser's own moves scattered); from 12 s the sign turns, slightly nearer. Cause not found: the rig's focal length and baseline match the settings, which ORB-SLAM3 reads too, and ORB-SLAM3 gets the drive's length right.
- **Our own motion believes those fits and grows too sure.** Each fit claims an uncertainty near the 5 mm floor per pair, so after a few refreshes it claims its speed to 0.05 to 0.06 m/s while it is 0.8 to 0.9 m/s fast. From 8 s the fits are about right or short (-1 to -2 percent mostly, -5 at 12 to 16 s, -8 to -9 at 16 to 20 s), but they now disagree with it by more than its claimed uncertainty allows, and it refuses them: 9 of 38 taken at 8 to 12 s, then 4 of 222 to 35 s. That is the overconfidence seen in the bridge probe.
- **An honest floor fixes the bridge.** With 2 cm or 5 cm per pair, it takes nearly every fit, its speed on the bridge is 0.25 to 0.30 m/s slow, and the bridge hides 8.4 percent, below the true motion's 13.1 (a motion fitted to the same depths agrees with them better than the true one does). It does not fix the first seconds (still 0.9 m/s fast) and it follows the short fits at 12 to 21 s (about 1 m/s slow), since those come from the pictures.
- Not checked: VIODE and EuRoC with a larger floor (it could lose moving cars or change EuRoC's harm), ORB-SLAM3 with the new masks, and why the first seconds' depths read far.

## Why the first seconds read long (Abdullah: "I want to do both 1 and 2")

Scripts, each with any Python 3 in the bench image or in the container as its first lines say: `oxts_speed.py` (`oxts_speed.log`), `turn_link.py` (`turn_link.log`), `left_right.py` (`left_right.log`), `free_depth_fits.py` (`free_depth_fits.csv`, `free_depth_fits.log`), `row_gap_pitch.py` (`row_gap_pitch.log`).

| Suspect | Test | Verdict |
|---|---|---|
| KITTI's true path | The GPS/IMU unit's own forward speed against the true path's, per second; its GPS mode and accuracy | Ruled out: they agree within 0.6 percent every second; in the first 11 s the GPS is in its best mode (posmode 6), 1 to 2 cm |
| Our code alone | ORB-SLAM3 alone (separate stereo, no IMU), path over true path per stretch, 10 runs, both sets | Not ours alone: 1.040 at 0 to 4 s, 1.051 at 4 to 8 s, 0.993, 0.973 at 12 to 20 s, 0.984; the same pattern as our fits |
| The seeded follower (D-44) | Fits seeded from our guess against seeded from the truth | Ruled out (above) |
| Our stereo matcher (rows only) | The same fits with depth from a free 2D left-to-right match | Ruled out: +6.8 against +7.7 percent at 0 to 4 s, within about a point elsewhere |
| Left and right taken at different instants, during the start's curve | Error against the turn rate (up to 26 deg/s at 0 to 2 s); the row gap against the pitch rate | Ruled out: the error peaks at 4 s as the curve ends and flips sign at 10 s in the same turn; the row gap implies timing gaps from -127 to +67 ms |

Found on the way: the left and right pictures' rows are 0 to 0.6 px apart, and the gap changes along the drive (+0.10 px at 1 s, -0.25 at 8 s, -0.62 at 50 s); at 1 to 3 s our matcher reads near corners 0.4 to 0.9 px of disparity short of the free match. Neither explains the fits, since the free match gives the same.

**Reading:** the pictures themselves, however they are matched, say the car moves 4 to 9 percent farther than it does at 2 to 6 s and 3 to 9 percent less at 12 to 20 s, and ORB-SLAM3 sees it too (smaller at 12 to 20 s, 2 to 3 percent less). The cause is not found. With an honest fit floor our own motion follows these picture errors rather than locking in the first ones, so what remains is shared by every picture-based method on this drive.

## A 2 cm floor on all recordings (part 1)

`region_score_floor.py 0.02` runs `src/region_score.py --motion own` with the floor at 2 cm in its own process, into `region_score_floor2cm/`; `s3_floor.py 0.02` runs S3's whole-drive script on KITTI, into `s3_floor2cm/` (`floor2cm_masks.log`). Set against the D-45 runs of 2026-10-30 (`floor2cm_compare.log`, `floor2cm_kitti_tenths.log`):

| Our 5-picture test, our own motion, 5 mm (now) -> 2 cm | Car corners left in crowded pictures | Still world hidden | Pictures over a fifth hidden |
|---|---|---|---|
| Parking lot mid | 22.4 -> 27.0% | 3.2 -> 3.3% | 52 -> 51 |
| City high | 32.4 -> 31.1% | 10.6 -> 3.4% | 242 -> 39 |
| EuRoC | | 3.4 -> 5.6% | 59 -> 191 |
| KITTI drive 01, whole | | 12.6 -> 35.1% | 124 -> 531 |

KITTI by stretch: up to 57 s the 2 cm floor hides less (11.7 to 34.4 s: 27 to 28 percent down to 6 to 10), from 57 s far more (50 to 73 percent, 89 to 110 pictures over a fifth per tenth of the drive).

`floor_0.02_to_75s.csv` (`floor_variant.py 0.02 75 999`, `floor_0.02_to_75s.log`): at 50 to 56 s neither floor refreshes, since 10 to 14 percent of the corners look moving (at 50 s a car drives just ahead in the next lane, `../2026-10-31_kitti_s5/sheets/pair_050.0s.jpg`; whether it is the cause is not measured). On the IMU alone the 2 cm motion drifts twice as fast (error per pair 10.2 cm at 56 s against 5.1); at 57 s the 5 mm motion finds calm pictures again and recovers, the 2 cm motion never does, and its error per pair grows to 112 cm by 74 s while its speed is only 0.1 to 1.4 m/s off, so the direction goes wrong, not the speed.

**Reading:** a larger floor stops the lock-out at the start and fixes the bridge and city high, but costs parking lot mid 4.6 points of car corners, makes EuRoC worse (cause not looked at), and on KITTI trades the early failure for a later one. The weakness under both: our own motion corrects itself only from a calm picture (or a trusted floor, which KITTI's road never gives), so once it is off by enough that still corners look moving, nothing brings it back. The floor sets only when that happens. Not a fix as it is.
